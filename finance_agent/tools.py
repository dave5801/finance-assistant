"""Tool layer for the personal finance agent.

Each public method in `FinanceTools` is both:
- a normal Python function that performs a deterministic analysis
- a LangChain tool the LLM can call during agent execution

This separation is important conceptually. The LLM handles reasoning and
language, while the tools handle factual computation over the dataset.
"""

from __future__ import annotations

import json
from typing import Optional

import pandas as pd
from langchain_core.tools import StructuredTool

from finance_agent.data import FinanceDataManager
from finance_agent.memory import LocalMemoryStore


class FinanceTools:
    """Expose finance analysis functions in a form an agent can use."""

    def __init__(self, data_manager: FinanceDataManager, memory_store: Optional[LocalMemoryStore] = None) -> None:
        """Receive the cleaned dataset provider and optional persistent memory."""
        self.data_manager = data_manager
        self.memory_store = memory_store

    def get_total_spending(
        self,
        category: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> str:
        """Return spending total for an optional category and time window.

        This is the core lookup tool for questions like:
        - "How much did I spend last month?"
        - "How much did I spend on dining in March?"
        """
        frame = self.data_manager.spending_frame(
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        total = round(frame["spend_amount"].sum(), 2)
        payload = {
            "category": category or "all",
            "start_date": start_date,
            "end_date": end_date,
            "transaction_count": int(len(frame)),
            "total_spending": total,
        }
        return json.dumps(payload, indent=2)

    def get_spending_by_category(self) -> str:
        """Aggregate all spending by normalized category."""
        frame = self.data_manager.spending_frame()
        if frame.empty:
            return json.dumps({"categories": []}, indent=2)

        summary = (
            frame.groupby("category", as_index=False)["spend_amount"]
            .sum()
            .sort_values("spend_amount", ascending=False)
        )
        payload = summary.rename(columns={"spend_amount": "total_spending"}).round(2).to_dict(orient="records")
        return json.dumps({"categories": payload}, indent=2)

    def get_monthly_trend(self) -> str:
        """Summarize spending totals by month plus month-over-month change.

        This gives the agent a compact view for trend and overspending analysis.
        """
        frame = self.data_manager.spending_frame()
        if frame.empty:
            return json.dumps({"monthly_trend": []}, indent=2)

        monthly = frame.groupby("month", as_index=False)["spend_amount"].sum().sort_values("month")
        monthly["month_over_month_change"] = monthly["spend_amount"].diff().fillna(0.0).round(2)
        monthly["spend_amount"] = monthly["spend_amount"].round(2)
        payload = monthly.rename(columns={"spend_amount": "total_spending"}).to_dict(orient="records")
        return json.dumps({"monthly_trend": payload}, indent=2)

    def detect_anomalies(self) -> str:
        """Flag unusually large transactions using a simple z-score rule.

        This is intentionally simple and explainable. For learning purposes, it
        shows how an agent can combine classic statistics with LLM reasoning.
        """
        frame = self.data_manager.spending_frame()
        if frame.empty:
            return json.dumps({"anomalies": []}, indent=2)

        mean = frame["spend_amount"].mean()
        std = frame["spend_amount"].std(ddof=0)
        if pd.isna(std) or std == 0:
            anomalies = pd.DataFrame(columns=frame.columns)
        else:
            z_scores = (frame["spend_amount"] - mean) / std
            anomalies = frame.loc[z_scores.abs() >= 2].copy()

        payload = anomalies[["date", "description", "category", "spend_amount"]].copy()
        if not payload.empty:
            payload["date"] = payload["date"].dt.strftime("%Y-%m-%d")
            payload["spend_amount"] = payload["spend_amount"].round(2)
        return json.dumps({"anomalies": payload.to_dict(orient="records")}, indent=2)

    def get_top_expenses(self, n: int = 5) -> str:
        """Return the largest individual expenses, not category totals."""
        frame = self.data_manager.spending_frame().nlargest(n, "spend_amount").copy()
        if frame.empty:
            return json.dumps({"top_expenses": []}, indent=2)

        frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
        frame["spend_amount"] = frame["spend_amount"].round(2)
        payload = frame[["date", "description", "category", "spend_amount"]].to_dict(orient="records")
        return json.dumps({"top_expenses": payload}, indent=2)

    def get_budget_status(self, category: Optional[str] = None, month: Optional[str] = None) -> str:
        """Compare actual spending against saved monthly budgets.

        If no month is provided, the latest month in the dataset is used. If no
        category is provided, all saved budgets are evaluated.
        """
        if self.memory_store is None:
            return json.dumps({"budget_status": [], "message": "No memory store is attached."}, indent=2)

        budgets = self.memory_store.get_budgets()
        if not budgets:
            return json.dumps({"budget_status": [], "message": "No budgets have been saved yet."}, indent=2)

        target_month = (month or self.data_manager.latest_transaction_date().strftime("%Y-%m")).strip()
        spending_frame = self.data_manager.spending_frame()
        spending_frame = spending_frame[spending_frame["month"] == target_month].copy()

        if category:
            requested_categories = [category.strip().lower()]
        else:
            requested_categories = sorted(budgets.keys())

        status_rows = []
        for requested_category in requested_categories:
            if requested_category not in budgets:
                status_rows.append(
                    {
                        "category": requested_category,
                        "month": target_month,
                        "budget": None,
                        "spent": 0.0,
                        "remaining": None,
                        "status": "no_budget",
                    }
                )
                continue

            category_spend = round(
                spending_frame.loc[spending_frame["category"] == requested_category, "spend_amount"].sum(),
                2,
            )
            budget_amount = round(float(budgets[requested_category]), 2)
            remaining = round(budget_amount - category_spend, 2)
            if category_spend > budget_amount:
                status = "over_budget"
            elif category_spend >= budget_amount * 0.9:
                status = "near_budget"
            else:
                status = "within_budget"

            status_rows.append(
                {
                    "category": requested_category,
                    "month": target_month,
                    "budget": budget_amount,
                    "spent": category_spend,
                    "remaining": remaining,
                    "status": status,
                }
            )

        return json.dumps({"budget_status": status_rows}, indent=2)

    def detect_recurring_transactions(self, min_occurrences: int = 2) -> str:
        """Identify merchants that recur with a reasonably stable cadence.

        The detector groups transactions by normalized merchant and direction
        (income vs expense), then looks for repeated dates with similar
        intervals. This keeps the output deterministic and inspectable.
        """
        frame = self.data_manager.dataframe.copy()
        if frame.empty:
            return json.dumps({"recurring_transactions": []}, indent=2)

        frame["direction"] = frame["amount"].apply(lambda value: "income" if value > 0 else "expense")
        recurring_rows = []

        grouped = frame.groupby(["merchant", "direction"], as_index=False)
        for (_, _), group in grouped:
            ordered = group.sort_values("date").copy()
            occurrences = len(ordered)
            if occurrences < min_occurrences:
                continue

            date_deltas = ordered["date"].diff().dropna().dt.days
            if date_deltas.empty:
                continue

            median_interval = float(date_deltas.median())
            if not 5 <= median_interval <= 40:
                continue

            interval_spread = float(date_deltas.max() - date_deltas.min())
            if interval_spread > 10:
                continue

            amount_series = ordered["amount"].abs()
            mean_amount = float(amount_series.mean())
            if mean_amount == 0:
                continue

            amount_deviation_ratio = float((amount_series.max() - amount_series.min()) / mean_amount)
            if amount_deviation_ratio > 0.25:
                continue

            cadence = self._classify_cadence(median_interval)
            recurring_rows.append(
                {
                    "merchant": ordered["merchant"].iloc[0],
                    "description_examples": ordered["description"].head(2).tolist(),
                    "category": ordered["category"].mode().iloc[0] if not ordered["category"].mode().empty else "",
                    "direction": ordered["direction"].iloc[0],
                    "occurrences": int(occurrences),
                    "average_amount": round(mean_amount, 2),
                    "average_interval_days": round(median_interval, 1),
                    "cadence": cadence,
                    "last_seen": ordered["date"].max().strftime("%Y-%m-%d"),
                }
            )

        recurring_rows = sorted(
            recurring_rows,
            key=lambda item: (item["direction"], -item["occurrences"], -item["average_amount"], item["merchant"]),
        )
        return json.dumps({"recurring_transactions": recurring_rows}, indent=2)

    @staticmethod
    def _classify_cadence(interval_days: float) -> str:
        """Map an average interval into a human-readable cadence label."""
        if 6 <= interval_days <= 8:
            return "weekly"
        if 13 <= interval_days <= 16:
            return "biweekly"
        if 25 <= interval_days <= 35:
            return "monthly"
        return "recurring"

    def as_langchain_tools(self) -> list[StructuredTool]:
        """Wrap Python methods as LangChain tools with names and descriptions.

        The descriptions matter because the LLM reads them when deciding which
        tool to call for a user question.
        """
        return [
            StructuredTool.from_function(
                func=self.get_total_spending,
                name="get_total_spending",
                description=(
                    "Calculate total spending for an optional category and optional date range. "
                    "Use this for any spending total question."
                ),
            ),
            StructuredTool.from_function(
                func=self.get_spending_by_category,
                name="get_spending_by_category",
                description=(
                    "Return total spending grouped by category. "
                    "Use this to identify the biggest or smallest spending categories."
                ),
            ),
            StructuredTool.from_function(
                func=self.get_monthly_trend,
                name="get_monthly_trend",
                description=(
                    "Return monthly total spending and month-over-month change. "
                    "Use this for trend, overspending, or comparison questions."
                ),
            ),
            StructuredTool.from_function(
                func=self.detect_anomalies,
                name="detect_anomalies",
                description=(
                    "Detect unusually large expenses using a z-score threshold. "
                    "Use this for unusual or anomalous spending questions."
                ),
            ),
            StructuredTool.from_function(
                func=self.get_top_expenses,
                name="get_top_expenses",
                description=(
                    "Return the top N largest expenses. "
                    "Use this for biggest transactions or large-expense questions."
                ),
            ),
            StructuredTool.from_function(
                func=self.get_budget_status,
                name="get_budget_status",
                description=(
                    "Compare actual spending against saved monthly budgets for one or all categories. "
                    "Use this for budget, overspending, or category limit questions."
                ),
            ),
            StructuredTool.from_function(
                func=self.detect_recurring_transactions,
                name="detect_recurring_transactions",
                description=(
                    "Detect merchants or income sources that recur on a regular cadence. "
                    "Use this for subscriptions, fixed costs, payroll, or recurring charge questions."
                ),
            ),
        ]
