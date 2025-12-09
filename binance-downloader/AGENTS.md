# Repository Guidelines

## Project Structure & Module Organization
- `binance_dl.py`: single-entry CLI for fetching klines and funding rates; keep new endpoints in dedicated helper functions and wire them through argparse.
- `data/`: default location for downloaded CSV/Parquet outputs; avoid committing large artifacts.
- `requirements.txt`: locked runtime deps (requests, pandas, tqdm, python-dateutil); update when adding modules.
- `README.md`: user-facing usage examples—refresh when flags or defaults change.

## Build, Test, and Development Commands
- Create venv & install deps: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
- CLI help: `python binance_dl.py -h` plus subcommands (`klines`, `funding`) for argument details.
- Run downloader (example): `python binance_dl.py klines --market spot --symbol BTCUSDT --interval 1m --start 2024-01-01 --end 2024-01-02 --out data/BTCUSDT.csv`.
- Convert to Parquet by passing `--format parquet` or using a `.parquet` output path.

## Coding Style & Naming Conventions
- Python 3.10+: follow PEP 8 with 4-space indents and `snake_case` for variables/functions; constants in `UPPER_SNAKE_CASE`.
- Keep CLI flags short and lowercase with hyphens only when adding new arguments (argparse uses `--flag-name`).
- Prefer pure helpers and explicit retries/backoff; reuse `requests.Session` where possible.
- Add docstrings and inline comments only where behavior is non-obvious (pagination, rate-limit handling).

## Testing Guidelines
- No test suite yet; prefer `pytest` for new coverage. Place tests alongside code (e.g., `test_binance_dl.py`) and use fixtures to stub HTTP responses.
- Verify time parsing edge cases (`--start/--end` as ISO or ms), pagination boundaries, and CSV/Parquet output paths.
- Smoke-test commands that hit Binance’s public API sparingly to avoid rate limits; cache or mock responses for repeat runs.

## Commit & Pull Request Guidelines
- Repository lacks recorded history; use concise, imperative commit subjects (e.g., "Add coin-futures funding support").
- For PRs, include: purpose, key changes, sample commands run, and any impacts on rate-limit/backoff logic or output schema. Link issues when available and attach short logs for failures.
