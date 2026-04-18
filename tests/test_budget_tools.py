"""Unit tests for budget tracking behavior.

These tests verify that budget comparisons stay deterministic and grounded in
the transaction data rather than depending on the LLM layer.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from finance_agent.data import FinanceDataManager
from finance_agent.memory import LocalMemoryStore
from finance_agent.tools import FinanceTools


class BudgetToolTests(unittest.TestCase):
    """Verify monthly budget calculations against the sample dataset."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        memory_path = Path(self.temp_dir.name) / "memory.json"
        csv_path = Path(__file__).resolve().parents[1] / "data" / "sample_transactions.csv"
        self.memory_store = LocalMemoryStore(memory_path)
        self.data_manager = FinanceDataManager(csv_path=csv_path)
        self.tools = FinanceTools(self.data_manager, memory_store=self.memory_store)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_budget_status_marks_category_over_budget(self) -> None:
        self.memory_store.set_budget("travel", 300)
        payload = json.loads(self.tools.get_budget_status(month="2026-03"))
        status = payload["budget_status"][0]

        self.assertEqual(status["category"], "travel")
        self.assertEqual(status["month"], "2026-03")
        self.assertEqual(status["budget"], 300.0)
        self.assertEqual(status["spent"], 380.0)
        self.assertEqual(status["remaining"], -80.0)
        self.assertEqual(status["status"], "over_budget")

    def test_budget_status_marks_category_within_budget(self) -> None:
        self.memory_store.set_budget("dining", 100)
        payload = json.loads(self.tools.get_budget_status(month="2026-03"))
        status = payload["budget_status"][0]

        self.assertEqual(status["category"], "dining")
        self.assertEqual(status["status"], "within_budget")
        self.assertEqual(status["spent"], 64.55)
        self.assertEqual(status["remaining"], 35.45)


if __name__ == "__main__":
    unittest.main()
