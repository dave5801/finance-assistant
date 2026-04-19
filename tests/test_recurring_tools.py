"""Unit tests for recurring transaction detection.

Recurring detection should remain deterministic because it powers both user
insights and downstream recommendations.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from finance_agent.data import FinanceDataManager
from finance_agent.memory import LocalMemoryStore
from finance_agent.tools import FinanceTools


class RecurringToolTests(unittest.TestCase):
    """Verify recurring merchants are detected from the sample dataset."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        memory_path = Path(self.temp_dir.name) / "memory.json"
        csv_path = Path(__file__).resolve().parents[1] / "data" / "sample_transactions.csv"
        self.memory_store = LocalMemoryStore(memory_path)
        self.data_manager = FinanceDataManager(csv_path=csv_path)
        self.tools = FinanceTools(self.data_manager, memory_store=self.memory_store)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_detect_recurring_transactions_finds_monthly_rent(self) -> None:
        payload = json.loads(self.tools.detect_recurring_transactions())
        recurring = payload["recurring_transactions"]
        rent = next(item for item in recurring if item["merchant"] == "rent" and item["direction"] == "expense")

        self.assertEqual(rent["occurrences"], 3)
        self.assertEqual(rent["cadence"], "monthly")
        self.assertEqual(rent["average_amount"], 1450.0)
        self.assertEqual(rent["category"], "housing")

    def test_detect_recurring_transactions_finds_monthly_payroll(self) -> None:
        payload = json.loads(self.tools.detect_recurring_transactions())
        recurring = payload["recurring_transactions"]
        payroll = next(item for item in recurring if item["merchant"] == "payroll" and item["direction"] == "income")

        self.assertEqual(payroll["occurrences"], 3)
        self.assertEqual(payroll["cadence"], "monthly")
        self.assertEqual(payroll["average_amount"], 3200.0)


if __name__ == "__main__":
    unittest.main()
