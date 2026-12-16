PYTHON_RUN = uv run python
MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
             --disallow-untyped-defs --check-untyped-defs

.PHONY: install run debug clean lint lint-strict

# install dependencies into .venv (from pyproject.toml / uv.lock)
install:
	uv sync

# or time uv run python -m src
run:
	$(PYTHON_RUN) -m src

# run the program under the Python debugger (pdb)
debug:
	$(PYTHON_RUN) -m pdb -m src

# remove caches and temporary files
clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

# code style + type checks, flags from the subject
lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

# optional, stricter type checks
lint-strict:
	uv run flake8 .
	uv run mypy . --strict