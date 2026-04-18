"""Unit tests for natural-language date resolution.

These tests focus on the deterministic date parser rather than the LLM. That is
the right testing boundary because model outputs are variable, while date
resolution logic should be stable and exact.
"""

from __future__ import annotations

import unittest
from datetime import date

from finance_agent.date_utils import resolve_date_range


class ResolveDateRangeTests(unittest.TestCase):
    """Verify the parser resolves common finance time phrases correctly."""

    def setUp(self) -> None:
        self.anchor_date = date(2026, 3, 28)

    def test_last_month_uses_previous_calendar_month(self) -> None:
        resolved = resolve_date_range("How much did I spend last month?", self.anchor_date)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.start_date, "2026-02-01")
        self.assertEqual(resolved.end_date, "2026-02-28")

    def test_this_month_uses_anchor_month(self) -> None:
        resolved = resolve_date_range("Show spending this month", self.anchor_date)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.start_date, "2026-03-01")
        self.assertEqual(resolved.end_date, "2026-03-31")

    def test_named_month_without_year_defaults_to_anchor_year(self) -> None:
        resolved = resolve_date_range("What did I spend in March?", self.anchor_date)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.start_date, "2026-03-01")
        self.assertEqual(resolved.end_date, "2026-03-31")

    def test_named_month_with_year_preserves_year(self) -> None:
        resolved = resolve_date_range("Show dining in February 2025", self.anchor_date)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.start_date, "2025-02-01")
        self.assertEqual(resolved.end_date, "2025-02-28")

    def test_explicit_range_is_used_directly(self) -> None:
        resolved = resolve_date_range("from 2026-03-01 to 2026-03-15", self.anchor_date)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.start_date, "2026-03-01")
        self.assertEqual(resolved.end_date, "2026-03-15")

    def test_last_week_returns_previous_monday_to_sunday(self) -> None:
        resolved = resolve_date_range("Am I overspending compared to last week?", self.anchor_date)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.start_date, "2026-03-16")
        self.assertEqual(resolved.end_date, "2026-03-22")


if __name__ == "__main__":
    unittest.main()
