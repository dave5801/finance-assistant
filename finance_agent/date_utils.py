"""Date parsing helpers for finance questions.

This module converts common natural-language time phrases into exact date
ranges before the LLM starts tool selection. That makes the agent more
reliable because tool calls can use deterministic `start_date` and `end_date`
values instead of relying on model-only inference.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional


MONTH_NAME_TO_NUMBER = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


@dataclass(frozen=True)
class ResolvedDateRange:
    """Represents one resolved date range found in a user question."""

    start_date: str
    end_date: str
    matched_text: str
    explanation: str


def resolve_date_range(question: str, anchor_date: date) -> Optional[ResolvedDateRange]:
    """Resolve common natural-language time phrases into exact dates.

    The `anchor_date` should usually be the latest transaction date in the
    dataset so phrases like "last month" are interpreted relative to the data
    the user is asking about.
    """

    lowered = question.lower()

    explicit_range = _match_explicit_range(lowered)
    if explicit_range:
        return explicit_range

    if "today" in lowered:
        return ResolvedDateRange(
            start_date=anchor_date.isoformat(),
            end_date=anchor_date.isoformat(),
            matched_text="today",
            explanation="Interpreted 'today' using the latest date in the dataset.",
        )

    if "yesterday" in lowered:
        resolved = anchor_date - timedelta(days=1)
        return ResolvedDateRange(
            start_date=resolved.isoformat(),
            end_date=resolved.isoformat(),
            matched_text="yesterday",
            explanation="Interpreted 'yesterday' relative to the latest date in the dataset.",
        )

    if "last month" in lowered:
        year, month = _shift_month(anchor_date.year, anchor_date.month, -1)
        start_date, end_date = _month_range(year, month)
        return ResolvedDateRange(
            start_date=start_date,
            end_date=end_date,
            matched_text="last month",
            explanation="Interpreted 'last month' relative to the latest date in the dataset.",
        )

    if "this month" in lowered:
        start_date, end_date = _month_range(anchor_date.year, anchor_date.month)
        return ResolvedDateRange(
            start_date=start_date,
            end_date=end_date,
            matched_text="this month",
            explanation="Interpreted 'this month' using the month of the latest dataset date.",
        )

    if "last week" in lowered:
        start, end = _week_range(anchor_date - timedelta(days=7))
        return ResolvedDateRange(
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            matched_text="last week",
            explanation="Interpreted 'last week' as the previous Monday-Sunday window relative to the latest dataset date.",
        )

    if "this week" in lowered:
        start, end = _week_range(anchor_date)
        return ResolvedDateRange(
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            matched_text="this week",
            explanation="Interpreted 'this week' as the Monday-Sunday window containing the latest dataset date.",
        )

    month_reference = _match_named_month(lowered, anchor_date.year)
    if month_reference:
        return month_reference

    iso_month = _match_iso_month(lowered)
    if iso_month:
        return iso_month

    return None


def _match_explicit_range(question: str) -> Optional[ResolvedDateRange]:
    """Match explicit date ranges like `from 2026-03-01 to 2026-03-31`."""

    patterns = [
        r"(?:from|between)\s+(?P<start>\d{4}-\d{2}-\d{2})\s+(?:to|and)\s+(?P<end>\d{4}-\d{2}-\d{2})",
        r"(?P<start>\d{4}-\d{2}-\d{2})\s+(?:to|-)\s+(?P<end>\d{4}-\d{2}-\d{2})",
    ]
    for pattern in patterns:
        match = re.search(pattern, question)
        if not match:
            continue
        start = datetime.strptime(match.group("start"), "%Y-%m-%d").date()
        end = datetime.strptime(match.group("end"), "%Y-%m-%d").date()
        if start > end:
            start, end = end, start
        return ResolvedDateRange(
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            matched_text=match.group(0),
            explanation="Used the explicit date range written in the question.",
        )
    return None


def _match_named_month(question: str, default_year: int) -> Optional[ResolvedDateRange]:
    """Match month names like `march`, `march 2026`, or `in march`."""

    month_names = "|".join(MONTH_NAME_TO_NUMBER.keys())
    pattern = rf"\b(?:in|during|for)?\s*(?P<month>{month_names})(?:\s+(?P<year>\d{{4}}))?\b"
    match = re.search(pattern, question)
    if not match:
        return None

    month_name = match.group("month")
    month_number = MONTH_NAME_TO_NUMBER[month_name]
    year = int(match.group("year")) if match.group("year") else default_year
    start_date, end_date = _month_range(year, month_number)
    year_note = f" {year}" if match.group("year") else f" {default_year}"
    return ResolvedDateRange(
        start_date=start_date,
        end_date=end_date,
        matched_text=match.group(0).strip(),
        explanation=f"Interpreted '{month_name}{year_note}' as the full calendar month.",
    )


def _match_iso_month(question: str) -> Optional[ResolvedDateRange]:
    """Match calendar month shorthand like `2026-03`."""

    match = re.search(r"\b(?P<year>\d{4})-(?P<month>\d{2})\b", question)
    if not match:
        return None

    year = int(match.group("year"))
    month = int(match.group("month"))
    start_date, end_date = _month_range(year, month)
    return ResolvedDateRange(
        start_date=start_date,
        end_date=end_date,
        matched_text=match.group(0),
        explanation="Interpreted the YYYY-MM token as a full calendar month.",
    )


def _month_range(year: int, month: int) -> tuple[str, str]:
    """Return the first and last day for a given month."""

    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1).isoformat(), date(year, month, last_day).isoformat()


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    """Shift a year-month pair forward or backward by a number of months."""

    absolute_month = (year * 12 + (month - 1)) + delta
    shifted_year, shifted_month = divmod(absolute_month, 12)
    return shifted_year, shifted_month + 1


def _week_range(anchor_date: date) -> tuple[date, date]:
    """Return the Monday-Sunday range for the week containing `anchor_date`."""

    start = anchor_date - timedelta(days=anchor_date.weekday())
    end = start + timedelta(days=6)
    return start, end
