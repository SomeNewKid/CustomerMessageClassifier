"""Command-line interface for Customer Message Classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import dspy

from ._classifiers._language_model import (
    create_gemma_medium_classifier,
    create_granite_small_classifier,
    create_granite_smallest_classifier,
)
from ._classifiers._logistic_regression import LogisticRegressionClassifier
from ._helpers import print_elapsed_time, print_failure, print_message, print_success
from ._machine_learning import train

_DATASET_DIRECTORY = Path("datasets")
_MODEL_DIRECTORY = Path("models")
_MODEL_FILENAME = "logistic_regression.joblib"
_MAPPING_FILENAME = "banking77.json"
_WARM_UP_MESSAGE = "I have not received my new bank card."


def main(argv: list[str] | None = None) -> int:
    """Validate and preview a customer message."""
    parser = argparse.ArgumentParser(
        prog="python -m customer_message_classifier",
        description="Customer Message Classifier currently previews input only.",
    )
    parser.add_argument("message", help="Customer message to preview")
    args = parser.parse_args(argv)
    message = args.message.strip()
    if not message:
        parser.error("The customer message cannot be blank.")

    dspy.configure(adapter=dspy.JSONAdapter())

    print_message(f'Customer message: "{message}"')

    local_regression_classifier = get_local_regression_classifier()

    with print_elapsed_time():
        print_message("Local regression classifier")
        try:
            prediction = local_regression_classifier(message=message)
            classification = prediction.classification
            if isinstance(classification, str) and classification.strip():
                print_success(classification)
            else:
                print_failure("Unexpected classification type.")
        except Exception as error:
            print_failure(f"Error: {error}")

    granite_smallest_classifier = get_granite_smallest_classifier()

    print()

    with print_elapsed_time():
        print_message("Granite 4.1 3B classifier")
        try:
            prediction = granite_smallest_classifier(message=message)
            classification = prediction.classification
            if isinstance(classification, str) and classification.strip():
                print_success(classification)
            else:
                print_failure("Unexpected classification type.")
        except Exception as error:
            print_failure(f"Error: {error}")
        finally:
            dspy.inspect_history(n=1)

    return 0


def get_local_regression_classifier() -> LogisticRegressionClassifier:
    """Get the local regression model."""
    regression_model_path = _ensure_local_regression_model()
    classifier = LogisticRegressionClassifier(regression_model_path)
    _ = classifier(message=_WARM_UP_MESSAGE)  # warm up before starting timer
    return classifier


def get_granite_smallest_classifier(include_descriptions: bool = False) -> dspy.Predict:
    """Get the Ollama Granite 4.1 3B model."""
    descriptions_path = None
    if include_descriptions:
        descriptions_path = _DATASET_DIRECTORY / _MAPPING_FILENAME

    classifier = create_granite_smallest_classifier(descriptions_path)
    _ = classifier(message=_WARM_UP_MESSAGE)  # warm up before starting timer
    return classifier


def get_granite_small_classifier(include_descriptions: bool = False) -> dspy.Predict:
    """Get the Ollama Granite 4.1 8B model."""
    descriptions_path = None
    if include_descriptions:
        descriptions_path = _DATASET_DIRECTORY / _MAPPING_FILENAME

    classifier = create_granite_small_classifier(descriptions_path)
    _ = classifier(message=_WARM_UP_MESSAGE)  # warm up before starting timer
    return classifier


def get_gemma_medium_classifier(include_descriptions: bool = False) -> dspy.Predict:
    """Get the Ollama Gemma 4 12B model."""
    descriptions_path = None
    if include_descriptions:
        descriptions_path = _DATASET_DIRECTORY / _MAPPING_FILENAME

    classifier = create_gemma_medium_classifier(descriptions_path)
    _ = classifier(message=_WARM_UP_MESSAGE)  # warm up before starting timer
    return classifier


def _ensure_local_regression_model() -> Path:
    model_path = _MODEL_DIRECTORY / _MODEL_FILENAME
    if model_path.exists():
        if model_path.is_file():
            return model_path
        raise RuntimeError("Local regression model must be a file.")

    train(
        _DATASET_DIRECTORY,
        _MODEL_DIRECTORY,
        model_path,
    )

    if model_path.exists():
        if model_path.is_file():
            return model_path

    raise RuntimeError("Could not create local regression model file.")
