---
name: python-style
description: House style for Python code in this project. Use when writing or editing Python files.
---

# Python style

- Python 3.11+, type hints on public functions.
- Keep modules small: one router per resource in `app/routers/`.
- Use `sqlite3` through a tiny repository layer; no ORM.
- Tests with `pytest`, one test file per router, using a temporary database.
- Format with `ruff format`; no unused imports.
