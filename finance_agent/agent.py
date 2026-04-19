"""Agent orchestration layer.

This file is where the project becomes an AI agent rather than a normal script.
It wires together:

- an LLM (`ChatOllama`) for reasoning
- tools (`FinanceTools`) for grounded computation
- memory (`LocalMemoryStore`) for continuity across turns

Conceptually:
- the model decides what to do
- the tools do the reliable work
- the memory keeps useful context alive
"""

from __future__ import annotations

from textwrap import dedent

from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from finance_agent.data import FinanceDataManager
from finance_agent.date_utils import resolve_date_range
from finance_agent.memory import LocalMemoryStore
from finance_agent.tools import FinanceTools


SYSTEM_PROMPT = dedent(
    """
    You are a personal finance assistant AI that analyzes a user's transaction dataset.

    Rules:
    - Always use tools for numeric, category, trend, anomaly, or expense-list questions.
    - Do not invent transaction totals.
    - Give concise answers with a direct result first, then short reasoning, then practical recommendations if useful.
    - If the user asks for overspending advice, inspect category totals, monthly trend, anomalies, budget status, and recurring transactions before answering.
    - Use the memory context and dataset context included in the user message.
    - If resolved date guidance is included in the user message, use those exact dates when calling tools.
    - If a timeframe like "last month" appears and no resolved date guidance is provided, infer the relevant dates from the dataset context and explain the assumption if needed.
    """
).strip()


class PersonalFinanceAgent:
    """High-level facade for asking finance questions through the agent."""

    def __init__(
        self,
        csv_path: str,
        model_name: str,
        memory_store: LocalMemoryStore,
    ) -> None:
        """Initialize all major agent components.

        This constructor is the clearest place to see the agent architecture:
        1. load structured data
        2. create tools over that data
        3. initialize the local LLM
        4. create the tool-calling agent
        """
        self.memory_store = memory_store
        self.data_manager = FinanceDataManager(csv_path=csv_path)
        self.finance_tools = FinanceTools(self.data_manager, memory_store=self.memory_store)
        self.tools = self.finance_tools.as_langchain_tools()
        self.llm = ChatOllama(model=model_name, temperature=0)
        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
            debug=False,
        )

    def ask(self, question: str) -> str:
        """Run one end-to-end agent turn for a user's question.

        The method builds a user message that includes:
        - memory context
        - dataset context
        - the raw user question

        LangChain then lets the model decide whether to call tools before
        producing the final answer.
        """
        resolved_dates = resolve_date_range(
            question=question,
            anchor_date=self.data_manager.latest_transaction_date().date(),
        )
        resolved_dates_text = self._render_resolved_dates(resolved_dates)
        user_prompt = dedent(
            f"""
            Memory context:
            {self.memory_store.prompt_context()}

            Dataset context:
            {self.data_manager.dataset_summary()}

            Resolved date guidance:
            {resolved_dates_text}

            User question:
            {question}
            """
        )
        # `invoke` runs the agent loop. If the model requests tools, LangChain
        # executes them and feeds the results back into the conversation.
        result = self.agent.invoke({"messages": [{"role": "user", "content": user_prompt}]})
        answer = self._extract_answer(result)
        self.memory_store.add_history("user", question)
        self.memory_store.add_history("assistant", answer)
        return answer

    @staticmethod
    def _render_resolved_dates(resolved_dates: object) -> str:
        """Convert parsed date hints into prompt text the LLM can follow."""
        if resolved_dates is None:
            return "No explicit date phrase was resolved before the model call."
        return dedent(
            f"""
            Matched phrase: {resolved_dates.matched_text}
            Start date: {resolved_dates.start_date}
            End date: {resolved_dates.end_date}
            Explanation: {resolved_dates.explanation}
            """
        ).strip()

    @staticmethod
    def _extract_answer(result: dict) -> str:
        """Pull the final human-readable response out of LangChain's message list."""
        messages = result.get("messages", [])
        for message in reversed(messages):
            content = getattr(message, "content", "")
            if not content:
                continue
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                text_parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                if text_parts:
                    return "\n".join(part for part in text_parts if part).strip()
        return "I could not generate a response."
