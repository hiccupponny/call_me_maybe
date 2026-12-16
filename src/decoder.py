"""Decode model tokens into function-call values."""

from llm_sdk import Small_LLM_Model
import json
from src.models import ValidParameters
from pydantic import BaseModel, ConfigDict
from functools import cached_property


class Decoder(BaseModel):
    """Decode model output using a language model and its vocabulary."""

    # special name pydantic reads as settings:
    # allow non-pydantic types (like Small_LLM_Model) as field types
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: Small_LLM_Model

    # cached_property: vocab is built once on first access, then reused
    # (building it reads ~150k tokens, too slow to repeat on every step)
    @cached_property
    def vocab(self) -> dict[int, str]:
        """Return the model vocabulary with token IDs as keys."""
        vocab_path = self.model.get_path_to_vocab_file()
        with open(vocab_path) as f:
            data = json.load(f)
        new_vocab: dict[int, str] = {}
        for text, nb in data.items():
            text = text.replace("Ġ", " ")
            text = text.replace("Ċ", "\n")
            new_vocab[nb] = text
        return new_vocab

    def string(self, token_list: list[int]) -> str:
        """Decode a string value, appending generated tokens to token_list.

        Args:
            token_list: Encoded prompt tokens, extended while decoding.

        Returns:
            The decoded string value.
        """
        max_steps = 50
        result = ""
        # any token that starts with a quote closes the string: '"', '",', '"}'
        stop_ids: list[int] = []
        for token_id, token_text in self.vocab.items():
            if token_text.startswith('"'):
                stop_ids.append(token_id)

        for step in range(max_steps):
            # 1. which tokens can be inside a string
            allowed: list[int] = []
            for token_id, token_text in self.vocab.items():
                # a quote inside the string is ok only escaped: \"
                without_escaped = token_text.replace('\\"', "")
                if "\n" not in token_text and '"' not in without_escaped:
                    allowed.append(token_id)
            allowed += stop_ids

            # model gives scores for all tokens
            scores = self.model.get_logits_from_input_ids(token_list)
            # mask
            masked = [float("-inf")] * len(scores)
            for token_id in allowed:
                masked[token_id] = scores[token_id]
            # best allowed token
            best_token = masked.index(max(masked))
            # stop: the model closes the string
            if best_token in stop_ids:
                break
            token_list.append(best_token)
            result += self.vocab[best_token]

        # model writes JSON-escaped text (\\ \" \n): turn it into a real string
        try:
            value: str = json.loads('"' + result + '"')
        except json.JSONDecodeError:
            value = result
        # model often starts the value with a space after '": "'
        value = value.lstrip(" ")
        # odd number of quotes ending with one = extra closing quote
        if value.endswith('"') and value.count('"') % 2 == 1:
            value = value[:-1]
        return value

    def boolean(self, token_list: list[int]) -> bool:
        """Decode a boolean value, appending generated tokens to token_list.

        Args:
            token_list: Encoded prompt tokens, extended while decoding.

        Returns:
            Whether the decoded value is true.
        """
        words = ["true", "false"]
        max_steps = 5       # "false" is 5 chars: never more steps than that
        result = ""
        for step in range(max_steps):
            # which tokens can continue "true" or "false"
            allowed: list[int] = []
            for token_id, token_text in self.vocab.items():
                candidate = (result + token_text).lstrip(" ")
                if candidate == "":
                    continue
                for word in words:
                    if word.startswith(candidate):
                        allowed.append(token_id)
                        break

            # model gives scores for all tokens
            scores = self.model.get_logits_from_input_ids(token_list)
            # mask
            masked = [float("-inf")] * len(scores)
            for token_id in allowed:
                masked[token_id] = scores[token_id]
            # best allowed token
            best_token = masked.index(max(masked))
            token_list.append(best_token)
            result = (result + self.vocab[best_token]).lstrip(" ")

            # stop when the word is complete
            if result in words:
                break
        return result == "true"

    def number(self, token_list: list[int]) -> float:
        """Decode a number, appending generated tokens to token_list.

        Args:
            token_list: Encoded prompt tokens, extended while decoding.

        Returns:
            The decoded number, or 0.0 if it is invalid.
        """
        numbers = "0123456789.-"
        max_steps = 20
        result = ""
        # tokens that end a number: ',' or '}'
        stop_ids: list[int] = []
        for token_id, token_text in self.vocab.items():
            if token_text == "," or token_text == "}":
                stop_ids.append(token_id)
        for step in range(max_steps):
            allowed: list[int] = []
            for token_id, token_text in self.vocab.items():
                candidate = (result + token_text).lstrip(" ")
                is_nb = True
                for char in candidate:
                    if char not in numbers:
                        is_nb = False
                if candidate and is_nb:
                    allowed.append(token_id)
            if result.strip(" ") != "":
                allowed += stop_ids
            # ok now we have all tokens for numbers witch we expect from LLM
            scores = self.model.get_logits_from_input_ids(token_list)
            masked = [float("-inf")] * len(scores)
            for token_id in allowed:
                masked[token_id] = scores[token_id]
            # best allowed token
            best_token = masked.index(max(masked))
            if best_token in stop_ids:
                break
            token_list.append(best_token)
            result += self.vocab[best_token]
        try:
            return float(result)
        except ValueError:
            return 0.0

    def choose_name(
        self,
        token_list: list[int],
        fnc_defenitions: list[ValidParameters],
    ) -> str:
        """Choose a function name by decoding only matching name tokens.

        Args:
            token_list: Encoded prompt tokens, extended while decoding.
            fnc_defenitions: Function definitions containing candidate names.
        Returns:
            The selected function name.
        """
        names: list[str] = []
        for fnc in fnc_defenitions:
            names.append(fnc.name)

        name_so_far = ""
        # safety limit: each token adds at least 1 char,
        # so a name can't take more steps than its length
        max_steps = len(max(names, key=len))
        for step in range(max_steps):
            # 1. which tokens can continue one of the names
            allowed: list[int] = []
            for token_id, text in self.vocab.items():
                candidate = name_so_far + text
                for name in names:
                    if name.startswith(candidate):
                        allowed.append(token_id)
                        break

            # model gives scores for all tokens
            scores = self.model.get_logits_from_input_ids(token_list)

            # Same vocab but - everything -inf, copy scores only for allowed
            masked = [float("-inf")] * len(scores)
            for token_id in allowed:
                masked[token_id] = scores[token_id]

            # best allowed token
            best_token = masked.index(max(masked))
            token_list.append(best_token)
            name_so_far += self.vocab[best_token]

            # stop when the name is complete
            if name_so_far in names:
                break
        return name_so_far

    def create_prompt(
        self,
        fnc_defenitions: list[ValidParameters],
        question: str,
    ) -> str:
        """Build the prompt FOR LLM: list of functions + question.

        Args:
            fnc_defenitions: Function definitions available for selection.
            question: The request to convert into a function call.

        Returns:
            A prompt containing the functions and request.
        """
        # system message: instruction + list of functions
        result = ("<|im_start|>system\n"
                  "Convert the request into a function call. "
                  "Copy argument values exactly as written in "
                  "the request.\n\n")
        result += "Available functions:\n"
        # go through functions one by one
        for fnc in fnc_defenitions:
            # empty list for params of the current function
            params = []
            # go through params of the current function: name and info
            for p_name, p_info in fnc.parameters.items():
                # add a string like "a: number"
                params.append(f"{p_name}: {p_info.get('type', 'unknown')}")
            # join params with comma: "a: number, b: number"
            params_line = ", ".join(params)
            # add function line: name(params): description
            result += f"{fnc.name}({params_line}): {fnc.description}\n"
        result += "<|im_end|>\n"
        # user message: the question
        result += f"<|im_start|>user\n{question}<|im_end|>\n"
        # assistant answers right away, empty <think> = no reasoning text
        result += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return result
