"""Classify customer messages using language models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, get_args

import dspy

_MAX_TOKENS = 128

_Classification = Literal[
    "account_management",
    "card_orders_and_delivery",
    "card_setup_and_use",
    "card_payments",
    "cash_withdrawals",
    "money_transfers",
    "account_funding",
    "currency_exchange",
    "security_and_fraud",
]


# A DSPy signature is a declarative specification of a task
# that we want a language model to perform.
# The class docstring is the instruction describing the task.
# - this is the initial instruction for the language model.
# dspy.InputField() is the information supplied to the language model.
# dspy.OutputField() is the information expected from the language model.
# DSPy constructs the actual messages sent to the LLM from our signature,
# type annotations, and configured adapter.
# https://dspy.ai/current/getting-started/expanding-signatures/
class _ClassifyMessage(dspy.Signature):
    """Classify the customer's banking enquiry into exactly one category."""

    message: str = dspy.InputField()
    classification: _Classification = dspy.OutputField()


class _OllamaLM(dspy.LM):
    @property
    def supports_response_schema(self) -> bool:
        """Indicate that local Ollama supports structured outputs."""
        return True


def create_granite_smallest_classifier(
    descriptions_path: Path | None = None,
) -> dspy.Predict:
    """Build a banking enquiry classifier using local Granite."""
    return _create_local_llm_classifier(
        ollama_model_identifier="granite4.1:3b",
        description_path=descriptions_path,
    )


def create_granite_small_classifier(
    descriptions_path: Path | None = None,
) -> dspy.Predict:
    """Build a banking enquiry classifier using local Granite."""
    return _create_local_llm_classifier(
        ollama_model_identifier="granite4.1:8b",
        description_path=descriptions_path,
    )


def create_gemma_medium_classifier(
    descriptions_path: Path | None = None,
) -> dspy.Predict:
    """Build a banking enquiry classifier using local Granite."""
    classifier = _create_local_llm_classifier(
        ollama_model_identifier="gemma4:12b",
        description_path=descriptions_path,
    )

    classifier.update_config(reasoning_effort="none")

    return classifier


def create_gpt_4o_classifier(
    descriptions_path: Path | None = None,
) -> dspy.Predict:
    """Build a banking enquiry classifier using OpenAI GPT-4o."""
    language_model = dspy.LM(
        model="openai/gpt-4o",
        temperature=0.0,
        max_tokens=_MAX_TOKENS,
        cache=False,
    )

    signature: type[dspy.Signature] = _ClassifyMessage

    if descriptions_path is not None:
        descriptions = _load_classification_descriptions(
            descriptions_path,
        )
        signature = signature.append_instructions(descriptions)

    classifier = dspy.Predict(signature)
    classifier.set_lm(language_model)

    return classifier


def _create_local_llm_classifier(
    ollama_model_identifier: str,
    description_path: Path | None = None,
) -> dspy.Predict:
    api_provider_interface = "openai"
    model_definition = f"{api_provider_interface}/{ollama_model_identifier}"

    language_model = _OllamaLM(
        model=model_definition,
        api_base="http://127.0.0.1:11434/v1",
        api_key="ollama",
        temperature=0.0,
        max_tokens=_MAX_TOKENS,
        cache=False,
    )

    signature: type[dspy.Signature] = _ClassifyMessage

    if description_path is not None:
        descriptions = _load_classification_descriptions(description_path)
        signature = signature.append_instructions(descriptions)

    classifier = dspy.Predict(signature)
    classifier.set_lm(language_model)

    return classifier


def _load_classification_descriptions(
    path: Path,
) -> str:
    with path.open(encoding="utf-8") as file:
        configuration = json.load(file)

    classifications = configuration["classifications"]
    labels = get_args(_Classification)

    if set(classifications) != set(labels):
        raise ValueError(
            "The JSON classifications do not match the DSPy classifications."
        )

    lines = ["Classification descriptions:"]

    for label in labels:
        description = classifications[label]["description"].strip()

        if not description:
            raise ValueError(f"Missing description for {label}.")

        lines.append(f"- {label}: {description}")

    return "\n".join(lines)
