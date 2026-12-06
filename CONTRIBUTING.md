# Contributing Guide

Thank you for contributing to **Mini Semantic Search**.

## Development Setup

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

## Running Tests

Tests are organized using strict `pytest` markers defined in `pyproject.toml`:

- **Unit tests (`@pytest.mark.unit`):** Fast, in-memory tests with no disk, ChromaDB, or network dependencies.
  ```bash
  python -m pytest -m unit -v
  ```
- **Integration tests (`@pytest.mark.integration`):** End-to-end tests exercising ChromaDB persistence and FastAPI `TestClient`.
  ```bash
  python -m pytest -m integration -v
  ```
- **Full suite:**
  ```bash
  python -m pytest -v
  ```

## Code Quality Standards

- Keep modules single-purpose with explicit type annotations and concise docstrings.
- Never commit `.env`, `venv/`, `data/chroma_db/`, `data/test_chroma_db/`, or `*.sqlite3` files.
- Any temporary ChromaDB directories created in tests must release handles (`store.client._system.stop()` + `gc.collect()`) and handle Windows read-only file cleanup.
- Verify both `python -m pytest -v` and `python -m src.eval` pass before opening a pull request.
