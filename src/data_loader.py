"""Load JSON inputs and save generated function calls."""

import json
import os
import sys
from typing import Any
from src.models import ValidParameters, PromtsInput


def load_functions(path: str) -> list[ValidParameters]:
    """Load and validate function definitions from a JSON file.

    Args:
        path: Path to the function definitions JSON file.

    Returns:
        Validated function definitions.
    """
    with open(path) as f:
        data = json.load(f)
    callings = []
    for d in data:
        callings.append(ValidParameters.model_validate(d))
    return callings


def load_prompts(fnc: str) -> list[PromtsInput]:
    """Load and validate prompts from a JSON file.

    Args:
        fnc: Path to the prompts JSON file.

    Returns:
        Validated prompts.
    """
    with open(fnc) as f:
        data1 = json.load(f)
    defenition = []
    for d in data1:
        defenition.append(PromtsInput.model_validate(d))
    return defenition


def save_results(results: list[dict[str, Any]], path: str) -> None:
    """Write all answers to a JSON file, create the folder if needed.

    Args:
        results: Function calls to write.
        path: Destination JSON file path.

    Raises:
        SystemExit: If the output directory or file cannot be written.
    """
    try:
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
    except OSError as e:
        sys.exit(f"Error: cannot write output file {path}: {e}")
