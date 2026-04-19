"""Streamlit UI for the personal finance assistant.

This file adds a local web interface on top of the existing agent backend.
The goal is to make the project easier to explore visually while keeping the
same core architecture:

- `finance_agent.data` still owns structured data loading
- `finance_agent.tools` still owns deterministic finance analysis
- `finance_agent.agent` still owns LLM + tool orchestration

The UI is intentionally thin. It gathers user input, initializes the backend,
and renders charts and chat responses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from finance_agent.agent import PersonalFinanceAgent
from finance_agent.memory import LocalMemoryStore


DEFAULT_CSV_PATH = "data/sample_transactions.csv"
DEFAULT_MODEL = "llama3.1"
UPLOAD_DIR = Path(".uploaded_data")


def configure_page() -> None:
    """Set top-level Streamlit page metadata."""
    st.set_page_config(
        page_title="Personal Finance Assistant",
        page_icon="💸",
        layout="wide",
    )


def ensure_session_defaults() -> None:
    """Initialize Streamlit session keys used across reruns."""
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("active_csv_path", DEFAULT_CSV_PATH)
    st.session_state.setdefault("active_model", DEFAULT_MODEL)
    st.session_state.setdefault("active_memory_path", ".finance_memory/ui_memory.json")


def save_uploaded_csv(uploaded_file) -> str:
    """Persist an uploaded CSV so the backend can read it from disk.

    The backend currently expects a file path, so the UI stores uploads locally
    in a small app-managed folder.
    """
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / uploaded_file.name
    destination.write_bytes(uploaded_file.getvalue())
    return str(destination)


@st.cache_resource(show_spinner=False)
def build_agent(csv_path: str, model_name: str, memory_path: str) -> PersonalFinanceAgent:
    """Create and cache the backend agent for the selected dataset and model."""
    memory_store = LocalMemoryStore(Path(memory_path))
    return PersonalFinanceAgent(csv_path=csv_path, model_name=model_name, memory_store=memory_store)


def render_sidebar() -> tuple[str, str, str]:
    """Render configuration controls and return active backend settings."""
    with st.sidebar:
        st.title("Finance Assistant")
        st.caption("Local AI agent powered by pandas, LangChain, Ollama, and Streamlit.")

        model_name = st.text_input("Ollama model", value=st.session_state["active_model"])
        csv_path = st.text_input("CSV path", value=st.session_state["active_csv_path"])
        uploaded_file = st.file_uploader("Or upload a CSV", type=["csv"])

        if uploaded_file is not None:
            csv_path = save_uploaded_csv(uploaded_file)
            st.session_state["active_csv_path"] = csv_path
            st.success(f"Using uploaded file: {uploaded_file.name}")

        memory_path = st.text_input(
            "Memory file",
            value=st.session_state["active_memory_path"],
            help="Stores goals and recent chat history for the UI.",
        )

        st.session_state["active_model"] = model_name
        st.session_state["active_csv_path"] = csv_path
        st.session_state["active_memory_path"] = memory_path

        st.markdown("### Example Questions")
        st.markdown("- How much did I spend on dining last month?")
        st.markdown("- What is my biggest expense category?")
        st.markdown("- Do I have any unusual expenses?")
        st.markdown("- Am I overspending?")

    return csv_path, model_name, memory_path


def render_overview(agent: PersonalFinanceAgent) -> None:
    """Show high-level dataset metrics and charts."""
    frame = agent.data_manager.dataframe
    spending_frame = agent.data_manager.spending_frame()

    total_spending = float(spending_frame["spend_amount"].sum()) if not spending_frame.empty else 0.0
    total_income = float(frame.loc[frame["amount"] > 0, "amount"].sum()) if not frame.empty else 0.0
    transaction_count = int(len(frame))
    category_count = int(spending_frame["category"].nunique()) if not spending_frame.empty else 0

    metric_columns = st.columns(4)
    metric_columns[0].metric("Transactions", transaction_count)
    metric_columns[1].metric("Total spending", f"${total_spending:,.2f}")
    metric_columns[2].metric("Total income", f"${total_income:,.2f}")
    metric_columns[3].metric("Spending categories", category_count)

    chart_col_1, chart_col_2 = st.columns(2)

    with chart_col_1:
        st.subheader("Spending by category")
        if spending_frame.empty:
            st.info("No spending rows available for charting.")
        else:
            by_category = (
                spending_frame.groupby("category", as_index=False)["spend_amount"]
                .sum()
                .sort_values("spend_amount", ascending=False)
                .set_index("category")
            )
            st.bar_chart(by_category)

    with chart_col_2:
        st.subheader("Monthly spending trend")
        if spending_frame.empty:
            st.info("No spending rows available for trend analysis.")
        else:
            monthly = (
                spending_frame.groupby("month", as_index=False)["spend_amount"]
                .sum()
                .sort_values("month")
                .set_index("month")
            )
            st.line_chart(monthly)


def render_goal_panel(agent: PersonalFinanceAgent) -> None:
    """Render the learning panel for goals, budgets, and memory."""
    st.subheader("Goals, budgets, and memory")

    with st.form("goal_form", clear_on_submit=True):
        goal_text = st.text_input("Add a savings or budgeting goal")
        submitted = st.form_submit_button("Save goal")
        if submitted and goal_text.strip():
            agent.memory_store.add_goal(goal_text.strip())
            st.success("Goal saved.")

    goals = agent.memory_store.get_goals()
    if goals:
        st.markdown("**Saved goals**")
        for goal in goals:
            st.write(f"- {goal}")
    else:
        st.caption("No saved goals yet.")

    st.markdown("**Monthly budgets**")
    with st.form("budget_form", clear_on_submit=True):
        budget_category = st.text_input("Category", placeholder="dining")
        budget_amount = st.number_input("Budget amount", min_value=0.0, step=25.0, format="%.2f")
        budget_submitted = st.form_submit_button("Save budget")
        if budget_submitted and budget_category.strip():
            agent.memory_store.set_budget(budget_category.strip().lower(), budget_amount)
            st.success("Budget saved.")

    budgets = agent.memory_store.get_budgets()
    if budgets:
        budget_frame = pd.DataFrame(
            [{"category": category, "budget": amount} for category, amount in sorted(budgets.items())]
        )
        st.dataframe(budget_frame, use_container_width=True, hide_index=True)
    else:
        st.caption("No monthly budgets saved yet.")

    history = agent.memory_store.get_history()
    if history:
        with st.expander("Recent conversation memory"):
            for item in history:
                st.write(f"**{item['role']}**: {item['content']}")


def render_tables(agent: PersonalFinanceAgent) -> None:
    """Render anomaly, top-expense, budget, and recurring tables using the tool layer."""
    tools = agent.finance_tools
    anomalies = json.loads(tools.detect_anomalies()).get("anomalies", [])
    top_expenses = json.loads(tools.get_top_expenses(5)).get("top_expenses", [])
    budget_status = json.loads(tools.get_budget_status()).get("budget_status", [])
    recurring = json.loads(tools.detect_recurring_transactions()).get("recurring_transactions", [])

    table_col_1, table_col_2 = st.columns(2)

    with table_col_1:
        st.subheader("Anomalies")
        if anomalies:
            st.dataframe(pd.DataFrame(anomalies), use_container_width=True)
        else:
            st.caption("No anomalies detected with the current z-score rule.")

    with table_col_2:
        st.subheader("Top expenses")
        if top_expenses:
            st.dataframe(pd.DataFrame(top_expenses), use_container_width=True)
        else:
            st.caption("No expense data available.")

    lower_col_1, lower_col_2 = st.columns(2)

    with lower_col_1:
        st.subheader("Budget status")
        if budget_status:
            st.dataframe(pd.DataFrame(budget_status), use_container_width=True)
        else:
            st.caption("No budget data available yet.")

    with lower_col_2:
        st.subheader("Recurring transactions")
        if recurring:
            st.dataframe(pd.DataFrame(recurring), use_container_width=True)
        else:
            st.caption("No recurring transactions detected.")


def render_chat(agent: PersonalFinanceAgent) -> None:
    """Render the conversational interface that sends questions to the agent."""
    st.subheader("Ask the agent")

    for message in st.session_state["chat_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask a finance question")
    if not prompt:
        return

    st.session_state["chat_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing your finances..."):
            try:
                answer = agent.ask(prompt)
            except Exception as exc:  # noqa: BLE001
                answer = (
                    "The agent could not complete the request. "
                    f"Check that Ollama is running and the model is available.\n\nError: `{exc}`"
                )
            st.markdown(answer)

    st.session_state["chat_messages"].append({"role": "assistant", "content": answer})


def render_raw_data(agent: PersonalFinanceAgent) -> None:
    """Show the cleaned dataframe so users can inspect what the agent sees."""
    with st.expander("View cleaned transaction data"):
        st.dataframe(agent.data_manager.dataframe, use_container_width=True)


def main() -> None:
    """Boot the Streamlit app and render the full interface."""
    configure_page()
    ensure_session_defaults()

    csv_path, model_name, memory_path = render_sidebar()

    st.title("Personal Finance Assistant")
    st.caption("A local AI finance agent with charts, memory, and tool-backed chat.")

    try:
        agent = build_agent(csv_path=csv_path, model_name=model_name, memory_path=memory_path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not initialize the agent: {exc}")
        st.stop()

    overview_tab, insights_tab, chat_tab = st.tabs(["Overview", "Insights", "Chat"])

    with overview_tab:
        render_overview(agent)
        render_raw_data(agent)

    with insights_tab:
        render_goal_panel(agent)
        render_tables(agent)

    with chat_tab:
        render_chat(agent)


if __name__ == "__main__":
    main()
