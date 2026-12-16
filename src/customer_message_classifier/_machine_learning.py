"""Train and evaluate a customer message classifier."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

_VALIDATION_SIZE = 0.2
_RANDOM_SEED = 42


@dataclass(frozen=True)
class _Example:
    message: str
    original_intent: str
    classification: str


def train(
    dataset_directory: Path,
    model_directory: Path,
    model_path: Path,
) -> None:
    """Train, validate, and save the classifier."""
    intent_mapping = _load_intent_mapping(dataset_directory)
    examples = _load_examples(dataset_directory, intent_mapping)

    training, validation = _split_examples(examples)

    print(f"Training examples:   {len(training):,}")
    print(f"Validation examples: {len(validation):,}")
    print()

    # the actual machine learning training operation
    classifier = _train_classifier(training)

    _evaluate_classifier(classifier, validation)
    _save_classifier(model_directory, model_path, classifier)


def load_training_examples(
    dataset_directory: Path,
) -> list[_Example]:
    """Load the training partition of the customer message dataset."""
    mapping = _load_intent_mapping(dataset_directory)
    examples = _load_examples(dataset_directory, mapping)

    training, _ = _split_examples(examples)

    return training


def load_validation_sample(
    dataset_directory: Path,
    per_class: int = 1,
    seed: int = 42,
) -> list[_Example]:
    """Select the same number of validation messages from each class."""
    if per_class < 1:
        raise ValueError("per_class must be positive.")

    mapping = _load_intent_mapping(dataset_directory)
    examples = _load_examples(dataset_directory, mapping)

    _, validation = _split_examples(examples)

    rng = Random(seed)
    rng.shuffle(validation)

    labels = sorted(set(mapping.values()))

    sample: list[_Example] = []

    for label in labels:
        matches = [row for row in validation if row.classification == label]

        if len(matches) < per_class:
            raise ValueError(f"Too few validation examples for {label}.")

        sample.extend(matches[:per_class])

    return sample


# Load JSON configuration into a dictionary, such as:
# {
#     "age_limit": "account_management",
#     "country_support": "account_management",
#     "card_arrival": "card_orders_and_delivery",
#     "activate_my_card": "card_setup_and_use",
#     "lost_or_stolen_card": "security_and_fraud",
#     # Remaining intents...
# }
def _load_intent_mapping(
    dataset_directory: Path,
) -> dict[str, str]:
    path = dataset_directory / "banking77.json"

    with path.open("r", encoding="utf-8") as file:
        configuration = json.load(file)

    classifications = configuration["classifications"]

    mapping: dict[str, str] = {}

    for classification, details in classifications.items():
        for intent in details["intents"]:
            if intent in mapping:
                raise ValueError(f"Duplicate intent: {intent}")

            mapping[intent] = classification

    return mapping


def _load_examples(
    dataset_directory: Path,
    intent_mapping: dict[str, str],
) -> list[_Example]:
    path = dataset_directory / "train.csv"

    examples: list[_Example] = []
    seen_messages = _load_testing_messages(dataset_directory)

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            message = row["text"].strip()
            key = message.casefold()

            if key in seen_messages:
                continue

            seen_messages.add(key)

            intent = row["category"]
            classification = intent_mapping[intent]

            example = _Example(
                message=message,
                original_intent=intent,
                classification=classification,
            )

            examples.append(example)

    return examples


def _load_testing_messages(
    dataset_directory: Path,
) -> set[str]:
    path = dataset_directory / "test.csv"

    messages: set[str] = set()

    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            message = row["text"].strip()
            messages.add(message.casefold())

    return messages


# The split will produce the same set of training and validation examples
# each time the function is called, due to the constant seed.
# This is why the call to:
#     training, validation = _split_examples(examples)
# can be used in each of the `train` and `load_training_examples`
# and `load_validation_sample` functions,
# being sure that the split is the same each time this function is called.
def _split_examples(
    examples: list[_Example],
) -> tuple[list[_Example], list[_Example]]:
    intents = [example.original_intent for example in examples]

    training, validation = train_test_split(
        examples,
        test_size=_VALIDATION_SIZE,
        random_state=_RANDOM_SEED,
        stratify=intents,
    )

    if not isinstance(training, list):
        raise ValueError("Training was not a list.")

    if any([not isinstance(item, _Example) for item in training]):
        raise ValueError("Training item was not an example.")

    if not isinstance(validation, list):
        raise ValueError("Validation was not a list.")

    if any([not isinstance(item, _Example) for item in validation]):
        raise ValueError("Validation item was not an example.")

    return training, validation


def _train_classifier(
    examples: list[_Example],
) -> Pipeline:
    messages = [example.message for example in examples]
    classifications = [example.classification for example in examples]

    vectorizer = TfidfVectorizer()
    model = LogisticRegression(max_iter=1_000)

    classifier = Pipeline(
        [
            ("tfidf", vectorizer),
            ("classifier", model),
        ]
    )

    classifier.fit(messages, classifications)

    return classifier


# Report will show:
# | Metric           | Meaning                                                    |
# |------------------|------------------------------------------------------------|
# | Accuracy         | What proportion of all messages were classified correctly? |
# | Precision        | When the model predicts a particular classification,       |
# |                  | how often is it correct?                                   |
# | Recall           | What proportion of messages belonging to a classification  |
# |                  | did the model identify?                                    |
# | F1 score         | The harmonic mean of precision and recall.                 |
# | Support          | How many actual examples belong to each classification?    |
# | Macro average    | The arithmetic mean of the per-class metrics,              |
# |                  | giving each classification equal importance.               |
# | Weighted average | The mean of the per-class metrics, weighted by             |
# |                  | the number of examples in each classification.             |
def _evaluate_classifier(
    classifier: Pipeline,
    examples: list[_Example],
) -> None:
    messages = [example.message for example in examples]
    expecteds = [example.classification for example in examples]

    predicteds = classifier.predict(messages)

    accuracy = accuracy_score(expecteds, predicteds)

    report = classification_report(
        expecteds,
        predicteds,
        digits=3,
    )

    print(f"Validation accuracy: {accuracy:.2%}")
    print()
    print(report)

    matrix = confusion_matrix(
        expecteds,
        predicteds,
        labels=classifier.classes_,
    )

    print(matrix)


def _save_classifier(
    model_directory: Path,
    model_path: Path,
    classifier: Pipeline,
) -> None:
    model_directory.mkdir(parents=True, exist_ok=True)

    joblib.dump(classifier, model_path)

    print(f"Model saved to {model_path}")
