"""Command-line interface for the personal finance assistant.

This file keeps the user experience intentionally simple:
- start the program
- load the dataset and agent
- read questions from the terminal
- print answers back to the user

For learning purposes, this is useful because it shows the smallest possible
shell around an AI agent.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from finance_agent.agent import PersonalFinanceAgent
from finance_agent.memory import LocalMemoryStore


def build_parser() -> argparse.ArgumentParser:
    """Define CLI arguments for the dataset path, Ollama model, and memory file."""
    parser = argparse.ArgumentParser(description="Local personal finance assistant AI agent.")
    parser.add_argument("--csv", required=True, help="Path to the transactions CSV file.")
    parser.add_argument("--model", default="llama3.1", help="Ollama model name to use.")
    parser.add_argument(
        "--memory-file",
        default=".finance_memory/memory.json",
        help="Path to the local memory JSON file.",
    )
    return parser


def print_welcome() -> None:
    """Show a short help message when the CLI starts."""
    print("Personal Finance Assistant")
    print("Type finance questions in plain English.")
    print("Commands: /goal <text>, /goals, /budget <category> <amount>, /budgets, /recurring, /history, exit")


def main() -> None:
    """Boot the CLI and handle the main interaction loop."""
    args = build_parser().parse_args()
    memory_store = LocalMemoryStore(Path(args.memory_file))
    agent = PersonalFinanceAgent(csv_path=args.csv, model_name=args.model, memory_store=memory_store)

    print_welcome()
    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Assistant: Goodbye.")
            break

        if user_input.startswith("/goal "):
            # Goals are stored outside the LLM so they persist predictably.
            goal = user_input[len("/goal ") :].strip()
            memory_store.add_goal(goal)
            print(f"Assistant: Saved goal -> {goal}")
            continue

        if user_input == "/goals":
            goals = memory_store.get_goals()
            if goals:
                print("Assistant: Saved goals:")
                for goal in goals:
                    print(f"- {goal}")
            else:
                print("Assistant: No saved goals yet.")
            continue

        if user_input == "/history":
            history = memory_store.get_history()
            if history:
                print("Assistant: Recent conversation history:")
                for item in history:
                    print(f"- {item['role']}: {item['content']}")
            else:
                print("Assistant: No recent conversation history.")
            continue

        if user_input.startswith("/budget "):
            parts = user_input.split(maxsplit=2)
            if len(parts) < 3:
                print("Assistant: Usage -> /budget <category> <amount>")
                continue
            category = parts[1].strip().lower()
            try:
                amount = float(parts[2].strip())
            except ValueError:
                print("Assistant: Budget amount must be numeric.")
                continue
            memory_store.set_budget(category, amount)
            print(f"Assistant: Saved monthly budget -> {category}: ${amount:,.2f}")
            continue

        if user_input == "/budgets":
            budgets = memory_store.get_budgets()
            if budgets:
                print("Assistant: Saved monthly budgets:")
                for category, amount in sorted(budgets.items()):
                    print(f"- {category}: ${amount:,.2f}")
            else:
                print("Assistant: No budgets saved yet.")
            continue

        if user_input == "/recurring":
            print("Assistant: Recurring transactions:")
            print(agent.finance_tools.detect_recurring_transactions())
            continue

        # Normal user questions are delegated to the finance agent.
        answer = agent.ask(user_input)
        print(f"Assistant: {answer}")


if __name__ == "__main__":
    main()
