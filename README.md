# Personal Finance Assistant AI Agent

This project runs a local personal finance assistant that:

- loads a CSV of transactions with `pandas`
- exposes finance analysis functions as LangChain tools
- uses `Ollama` as the local LLM runtime
- keeps lightweight local memory for goals and recent conversation history
- answers questions from a terminal CLI or a local web UI

The implementation uses only free and open-source tools and runs fully locally.

## Project Structure

```text
finance/
├── app.py
├── finance_agent/
│   ├── __init__.py
│   ├── agent.py
│   ├── data.py
│   ├── date_utils.py
│   ├── memory.py
│   └── tools.py
├── data/
│   └── sample_transactions.csv
├── main.py
├── tests/
│   ├── test_budget_tools.py
│   └── test_date_utils.py
│   └── test_recurring_tools.py
├── requirements.txt
└── README.md
```

## 1. Create And Activate A Virtual Environment

### macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

All Python dependencies are isolated inside the virtual environment. No global Python packages are required.

## 3. Install And Run Ollama

1. Install Ollama from [https://ollama.com/download](https://ollama.com/download)
2. Start the Ollama app or service
3. Pull a local model, for example:

```bash
ollama pull llama3.1
```

You can also use another local model supported by Ollama, such as `mistral`.

## 4. Run The Agent

With the virtual environment activated:

```bash
python main.py --csv data/sample_transactions.csv --model llama3.1
```

## 5. Run The Web UI

With the virtual environment activated:

```bash
streamlit run app.py
```

The web UI includes:

- a CSV path field and CSV upload option
- spending charts
- anomaly and top-expense tables
- monthly budget management and budget status
- recurring transaction detection
- goal management
- a chat interface backed by the same LangChain + Ollama agent

The app now resolves common date phrases like `last month`, `this week`,
`March 2026`, or `from 2026-03-01 to 2026-03-31` into exact tool-friendly date
ranges before the model responds.

## Run Tests

```bash
python -m unittest discover -s tests
```

If your CSV already includes categories, the assistant will normalize them. If categories are missing or inconsistent, the assistant will infer them with rule-based categorization.

## CLI Commands

- Ask a finance question directly:

```text
How much did I spend on food last month?
```

- Save a user goal:

```text
/goal Save $500 this month
```

- Show saved goals:

```text
/goals
```

- Save a monthly category budget:

```text
/budget dining 250
```

- Show saved budgets:

```text
/budgets
```

- Show recurring transactions:

```text
/recurring
```

- Show recent conversation memory:

```text
/history
```

- Exit:

```text
exit
```

## Example Questions

- `How much did I spend on dining last month?`
- `What is my biggest expense category?`
- `Show my monthly spending trend.`
- `Do I have any unusual expenses?`
- `Am I overspending?`
- `What are my top 5 expenses?`

## Input CSV Format

The assistant expects columns like:

- `date`
- `description`
- `amount`
- `category` (optional or inconsistent)

Example:

```csv
date,description,amount,category
2026-01-03,Whole Foods,-84.21,Groceries
2026-01-05,Netflix,-15.49,subscriptions
2026-01-07,Payroll,3200,Income
```

Negative amounts are treated as spending. Positive amounts are treated as income.

## How The Agent Works

### Data Layer

- loads the CSV with `pandas`
- standardizes dates, amounts, and categories
- derives month labels and spending-only views

### Tools Layer

The agent can call these tools:

- `get_total_spending(category, start_date, end_date)`
- `get_spending_by_category()`
- `get_monthly_trend()`
- `detect_anomalies()`
- `get_top_expenses(n)`
- `get_budget_status(category, month)`
- `detect_recurring_transactions(min_occurrences)`

### Agent Layer

- uses a LangChain tool-calling agent
- runs against a local Ollama model
- is instructed to use tools for numeric and dataset-based answers instead of guessing

### Memory

- stores user goals in a local JSON file
- stores monthly category budgets in the same local JSON file
- stores short conversation history between turns
- injects recent context into the system prompt

## Notes

- `faiss-cpu` is included as an optional dependency for future memory expansion, but the current implementation uses simple local JSON memory to keep setup easy.
- The agent is designed to be functional and understandable rather than heavily optimized.

## Troubleshooting

If the agent cannot connect to Ollama:

- make sure the Ollama app or service is running
- confirm the model exists with `ollama list`
- verify the model name passed to `--model`

If your CSV has different column names, rename them to match the expected schema or update `finance_agent/data.py`.
