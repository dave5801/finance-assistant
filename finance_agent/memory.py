"""Memory layer for the personal finance agent.

This file implements a deliberately simple memory system:
- long-ish term memory: saved user goals
- short-term memory: recent conversation history
- user configuration memory: category budgets

The memory is stored in JSON so the project stays transparent and easy to study.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class LocalMemoryStore:
    """Persist lightweight agent memory on disk.

    This is not vector memory or semantic retrieval. It is basic but useful for
    understanding the role memory plays in agent systems.
    """

    def __init__(self, memory_path: Path, history_limit: int = 8) -> None:
        """Create the JSON memory file if it does not already exist."""
        self.memory_path = Path(memory_path)
        self.history_limit = history_limit
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.memory_path.exists():
            self._save({"goals": [], "history": [], "budgets": {}})

    def _load(self) -> dict[str, Any]:
        """Read the full memory payload from disk."""
        data = json.loads(self.memory_path.read_text(encoding="utf-8"))
        data.setdefault("goals", [])
        data.setdefault("history", [])
        data.setdefault("budgets", {})
        return data

    def _save(self, payload: dict[str, Any]) -> None:
        """Write the full memory payload back to disk."""
        self.memory_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def add_goal(self, goal: str) -> None:
        """Store a user goal such as a savings target."""
        data = self._load()
        goals = data.get("goals", [])
        goals.append(goal.strip())
        data["goals"] = goals[-10:]
        self._save(data)

    def get_goals(self) -> list[str]:
        """Return saved goals for use in the CLI or the agent prompt."""
        return list(self._load().get("goals", []))

    def set_budget(self, category: str, amount: float) -> None:
        """Set or overwrite a monthly budget for a normalized category."""
        data = self._load()
        budgets = data.get("budgets", {})
        budgets[category.strip().lower()] = round(float(amount), 2)
        data["budgets"] = budgets
        self._save(data)

    def get_budgets(self) -> dict[str, float]:
        """Return the saved monthly budgets by category."""
        budgets = self._load().get("budgets", {})
        return {str(category): float(amount) for category, amount in budgets.items()}

    def delete_budget(self, category: str) -> bool:
        """Remove a saved budget for a category if one exists."""
        data = self._load()
        budgets = data.get("budgets", {})
        normalized_category = category.strip().lower()
        if normalized_category not in budgets:
            return False
        budgets.pop(normalized_category, None)
        data["budgets"] = budgets
        self._save(data)
        return True

    def add_history(self, role: str, content: str) -> None:
        """Append one conversation turn and keep only the most recent items."""
        data = self._load()
        history = data.get("history", [])
        history.append({"role": role, "content": content.strip()})
        data["history"] = history[-self.history_limit :]
        self._save(data)

    def get_history(self) -> list[dict[str, str]]:
        """Return the short conversation history window."""
        return list(self._load().get("history", []))

    def prompt_context(self) -> str:
        """Render memory into plain text for the LLM prompt.

        This is a simple but important agent pattern: convert structured memory
        into contextual prompt text before each model call.
        """
        goals = self.get_goals()
        history = self.get_history()
        budgets = self.get_budgets()

        goal_lines = "\n".join(f"- {goal}" for goal in goals) if goals else "- No saved goals yet."
        budget_lines = (
            "\n".join(f"- {category}: ${amount:,.2f} per month" for category, amount in sorted(budgets.items()))
            if budgets
            else "- No category budgets saved yet."
        )
        history_lines = (
            "\n".join(f"{item['role']}: {item['content']}" for item in history)
            if history
            else "No recent conversation history."
        )
        return (
            "User goals:\n"
            f"{goal_lines}\n\n"
            "User budgets:\n"
            f"{budget_lines}\n\n"
            "Recent conversation history:\n"
            f"{history_lines}"
        )
