"""Data layer for the personal finance agent.

This file is responsible for turning a raw CSV into a clean dataframe that the
rest of the system can trust. In an agent architecture, this is the
"structured knowledge" layer: the LLM should not parse CSV rows directly, it
should ask tools that query this cleaned dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import re

import pandas as pd


CATEGORY_KEYWORDS = {
    "groceries": ["whole foods", "trader joe", "kroger", "market", "grocery", "aldi", "costco"],
    "dining": ["restaurant", "cafe", "coffee", "starbucks", "doordash", "uber eats", "chipotle"],
    "transportation": ["uber", "lyft", "shell", "exxon", "chevron", "gas", "metro", "parking"],
    "housing": ["rent", "mortgage", "landlord", "hoa"],
    "utilities": ["electric", "water", "internet", "verizon", "comcast", "at&t", "utility"],
    "entertainment": ["netflix", "spotify", "movie", "theater", "hulu", "disney"],
    "healthcare": ["pharmacy", "hospital", "clinic", "dentist", "cvs", "walgreens"],
    "shopping": ["amazon", "target", "walmart", "apple", "best buy", "store"],
    "travel": ["airbnb", "hotel", "airlines", "delta", "united", "flight"],
    "income": ["payroll", "salary", "bonus", "deposit", "refund"],
    "subscriptions": ["subscription", "saas", "icloud", "notion", "dropbox"],
}


NORMALIZED_CATEGORY_MAP = {
    "food": "dining",
    "restaurants": "dining",
    "restaurant": "dining",
    "grocery": "groceries",
    "bills": "utilities",
    "rent": "housing",
    "transport": "transportation",
    "gas": "transportation",
    "fun": "entertainment",
    "medical": "healthcare",
}


@dataclass
class FinanceDataManager:
    """Owns the transaction dataframe and all dataset normalization logic.

    Why this exists:
    - The agent needs a reliable source of truth for finance calculations.
    - Raw CSV files are often messy or inconsistent.
    - Centralizing cleanup here keeps the tools simple and deterministic.
    """

    csv_path: Path

    def __post_init__(self) -> None:
        """Load the CSV immediately after the dataclass is created."""
        self.csv_path = Path(self.csv_path)
        self._dataframe = self._load_and_clean()

    @property
    def dataframe(self) -> pd.DataFrame:
        """Return a copy so callers do not mutate the internal source of truth."""
        return self._dataframe.copy()

    def dataset_summary(self) -> str:
        """Produce a compact natural-language summary for the LLM.

        The agent prompt includes this string so the model knows the date range
        and available categories before choosing tool inputs.
        """
        frame = self._dataframe
        if frame.empty:
            return "The dataset is empty."

        min_date = frame["date"].min().strftime("%Y-%m-%d")
        max_date = frame["date"].max().strftime("%Y-%m-%d")
        transaction_count = len(frame)
        spending_count = int((frame["spend_amount"] > 0).sum())
        categories = ", ".join(sorted(frame["category"].dropna().unique()))
        return (
            f"Transaction date range: {min_date} to {max_date}. "
            f"Total transactions: {transaction_count}. "
            f"Spending transactions: {spending_count}. "
            f"Known categories: {categories}."
        )

    def latest_transaction_date(self) -> pd.Timestamp:
        """Return the most recent transaction date in the dataset."""
        return self._dataframe["date"].max()

    def _load_and_clean(self) -> pd.DataFrame:
        """Read the CSV and standardize it into a predictable schema.

        Main transformations:
        - normalize column names
        - coerce dates and amounts into usable types
        - fill missing category values
        - derive `month` for trend analysis
        - derive `spend_amount` so spending logic is easy to query
        """
        frame = pd.read_csv(self.csv_path)
        expected_columns = {"date", "description", "amount"}
        missing = expected_columns.difference(frame.columns.str.lower())
        if missing:
            raise ValueError(
                "CSV is missing required columns: "
                f"{', '.join(sorted(missing))}. Expected at least date, description, amount."
            )

        frame.columns = [column.strip().lower() for column in frame.columns]
        if "category" not in frame.columns:
            frame["category"] = ""

        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
        frame["description"] = frame["description"].fillna("").astype(str).str.strip()
        frame["category"] = frame["category"].fillna("").astype(str).str.strip()

        frame = frame.dropna(subset=["date", "amount"]).copy()
        # Merchant normalization gives downstream analytics a stable label for
        # grouping similar transactions across months.
        frame["merchant"] = frame["description"].apply(self._normalize_merchant)
        # Category cleanup is applied row-by-row because we may infer a category
        # from the transaction description when the CSV category is missing.
        frame["category"] = frame.apply(self._normalize_category_row, axis=1)
        frame["month"] = frame["date"].dt.to_period("M").astype(str)
        # Negative numbers represent money leaving the account. We store the
        # absolute value separately so tool logic can work with positive totals.
        frame["spend_amount"] = frame["amount"].apply(lambda value: abs(value) if value < 0 else 0.0)
        frame = frame.sort_values("date").reset_index(drop=True)
        return frame

    def _normalize_category_row(self, row: pd.Series) -> str:
        """Map inconsistent categories into a smaller normalized vocabulary.

        If the CSV did not provide a useful category, this method falls back to
        keyword-based classification using the transaction description.
        """
        raw_category = str(row.get("category", "")).strip().lower()
        description = str(row.get("description", "")).strip().lower()

        if raw_category:
            normalized = NORMALIZED_CATEGORY_MAP.get(raw_category, raw_category)
            return normalized

        for category, keywords in CATEGORY_KEYWORDS.items():
            if any(keyword in description for keyword in keywords):
                return category

        if row.get("amount", 0) > 0:
            return "income"
        return "uncategorized"

    def _normalize_merchant(self, description: str) -> str:
        """Convert raw merchant text into a simpler grouping key.

        This is intentionally rule-based and transparent. It strips punctuation,
        collapses whitespace, and removes standalone numbers so recurring
        detection can group similar merchants more reliably.
        """
        cleaned = re.sub(r"[^a-zA-Z0-9\s]+", " ", description.lower())
        cleaned = re.sub(r"\b\d+\b", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned or "unknown merchant"

    def spending_frame(
        self,
        category: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return only spending transactions, optionally filtered.

        This is the main query helper used by the tool layer. The agent itself
        never touches the dataframe directly; it works through tools that call
        into this method.
        """
        frame = self._dataframe[self._dataframe["spend_amount"] > 0].copy()
        if category:
            normalized_category = NORMALIZED_CATEGORY_MAP.get(category.strip().lower(), category.strip().lower())
            frame = frame[frame["category"] == normalized_category]
        if start_date:
            frame = frame[frame["date"] >= pd.to_datetime(start_date)]
        if end_date:
            frame = frame[frame["date"] <= pd.to_datetime(end_date)]
        return frame.copy()
