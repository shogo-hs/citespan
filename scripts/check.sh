#!/usr/bin/env bash
# lint / format / 型 / テストを一括で回す。pre-commit と CI も同じものを呼ぶ。
# integration（実際の Qdrant に繋ぐもの）は外している。回すときは
# `docker compose up -d` してから `uv run pytest -q -m integration`。
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== ruff check ==";  uv run ruff check .
echo "== ruff format ==";  uv run ruff format --check .
echo "== mypy ==";         uv run mypy src
echo "== pytest ==";       uv run pytest -q -m "not integration"
