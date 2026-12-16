"""Data models for function definitions and prompts."""

from pydantic import BaseModel


class ValidParameters(BaseModel):
    """One function from functions_definition.json, for example:

    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {
      "a": {
        "type": "number"
      },
      "b": {
        "type": "number"
      }
    },
    "returns":
      "type": "number"
      """
    name: str
    description: str
    parameters: dict[str, dict[str, str]]
    returns: dict[str, str]


class PromtsInput(BaseModel):
    """One question (prompt) from function_calling_tests.json."""
    prompt: str
