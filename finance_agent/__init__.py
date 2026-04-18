"""Core package for the personal finance assistant.

This package is split into four conceptual layers:

- `data.py`: load and normalize transaction data
- `tools.py`: wrap analysis functions as agent-callable tools
- `memory.py`: store lightweight persistent memory
- `agent.py`: connect the LLM, tools, and memory into one agent
"""
