"""Load prompts, generate function calls, and save the results."""

import json
import sys
import argparse
from typing import Any
from pydantic import ValidationError
from src.data_loader import load_functions, load_prompts, save_results
from llm_sdk import Small_LLM_Model
from src.models import ValidParameters, PromtsInput
from src.decoder import Decoder


def path_checker(
    fnc_path: str, prompt_path: str
) -> tuple[list[ValidParameters], list[PromtsInput]]:
    """Check that the input files exist and are valid.

    Args:
        fnc_path: Path to the function definitions JSON file.
        prompt_path: Path to the prompts JSON file.

    Returns:
        The validated function definitions and prompts.

    Raises:
        SystemExit: If a file is missing, unreadable, invalid JSON,
            or invalid data.
    """
    file_error = ""
    try:
        file_error = fnc_path
        fnc_defenitions = load_functions(fnc_path)
        file_error = prompt_path
        promts = load_prompts(prompt_path)
    except FileNotFoundError as e:
        sys.exit(f"Error: file not found: {e.filename}")
    except PermissionError as e:
        sys.exit(f"Error: permission denied: {e.filename}")
    except IsADirectoryError as e:
        sys.exit(f"Error: expected a file, got a directory: {e.filename}")
    except UnicodeDecodeError:
        sys.exit(f"Error: file is not valid UTF-8 text: {file_error}")
    except OSError as e:
        sys.exit(f"Error: cannot read file {file_error}: {e}")
    except json.JSONDecodeError as e:
        sys.exit(
            f"Error: invalid JSON (In {file_error} line {e.lineno}, "
            f"column {e.colno})"
        )
    except ValidationError as e:
        sys.exit(f"Error: wrong structure in file: {file_error} {e}")

    if not fnc_defenitions:
        sys.exit(f"Error: no function definitions found in {fnc_path}")

    return fnc_defenitions, promts


def run(
    fnc_defenitions: list[ValidParameters],
    promts: list[PromtsInput],
) -> list[dict[str, Any]]:
    """Generate a function call for every prompt, return list of answers.

    Args:
        fnc_defenitions: Available function definitions.
        promts: Prompts to convert into function calls.

    Returns:
        Generated function calls and their parameter values.
    """
    new_model = Small_LLM_Model()
    decoder = Decoder(model=new_model)
    results: list[dict[str, Any]] = []

    for question in promts:
        full_prompt = decoder.create_prompt(fnc_defenitions, question.prompt)
        tensor = new_model.encode(full_prompt)
        two_level_list = tensor.tolist()
        token_list = two_level_list[0]
        names_fnc = decoder.choose_name(token_list, fnc_defenitions)

        for fnc in fnc_defenitions:
            if fnc.name == names_fnc:
                parameters: dict[str, Any] = {}
                for p_name, p_info in fnc.parameters.items():
                    json_text = (
                        ' {"name": "' + names_fnc + '", "parameters": {"'
                        + p_name + '": '
                    )
                    # string value starts with a quote: we write it ourselves
                    if p_info.get("type") not in ("number",
                                                  "integer", "boolean"):
                        json_text += '"'
                    value_tensor = new_model.encode(full_prompt + json_text)
                    value_tokens = value_tensor.tolist()[0]
                    if p_info.get("type") == "number":
                        parameters[p_name] = decoder.number(value_tokens)
                    elif p_info.get("type") == "integer":
                        parameters[p_name] = int(decoder.number(value_tokens))
                    elif p_info.get("type") == "string":
                        parameters[p_name] = decoder.string(value_tokens)
                    elif p_info.get("type") == "boolean":
                        parameters[p_name] = decoder.boolean(value_tokens)
                    else:
                        # unknown type: let the model write it as a string
                        parameters[p_name] = decoder.string(value_tokens)
                answer = {
                    "prompt": question.prompt,
                    "name": names_fnc,
                    "parameters": parameters,
                }
                results.append(answer)

    return results



if __name__ == "__main__":
    manual_arg = argparse.ArgumentParser()
    manual_arg.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
    )
    manual_arg.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
    )
    manual_arg.add_argument(
        "--output",
        default="data/output/function_calls.json",
    )
    args = manual_arg.parse_args()

    fnc_defenitions, promts = path_checker(
        args.functions_definition, args.input
    )
    results = run(fnc_defenitions, promts)

    save_results(results, args.output)
    print(f"=== Results saved to {args.output} ===")
