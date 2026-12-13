.PHONY: format lint typecheck test check studio

format:
	uv run ruff format .

lint:
	uv run ruff check . && uv run ruff format --check .

typecheck:
	uv run ty check src tests evals scripts main.py

test:
	uv run pytest

check: lint typecheck test

studio:
	uv run langgraph dev --no-browser
