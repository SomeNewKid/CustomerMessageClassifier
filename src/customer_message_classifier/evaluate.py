"""Evaluate customer message classifiers using DSPy."""

import json
import logging
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any, TextIO

import dspy
from dspy.teleprompt.gepa import InstructionProposer
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

from . import _machine_learning
from ._classifiers._language_model import (
    _create_local_llm_classifier,
    create_gpt_4o_classifier,
)
from ._helpers import print_elapsed_time
from ._machine_learning import load_training_examples, load_validation_sample
from .cli import (
    _DATASET_DIRECTORY,
    _MAPPING_FILENAME,
    _WARM_UP_MESSAGE,
    get_gemma_medium_classifier,
    get_granite_small_classifier,
    get_granite_smallest_classifier,
    get_local_regression_classifier,
)

_EVALUATE_LOCAL_REGRESSION = False
_EVALUATE_GRANITE_BASELINE = False
_EVALUATE_GRANITE_SMALLEST = False
_EVALUATE_GRANITE_SMALL = False
_EVALUATE_GEMMA_MEDIUM = False
_EVALUATE_GPT_4O = False

_EVALUATE_GRANITE_SMALLEST_FEW_SHOT = False
_EVALUATE_GRANITE_SMALLEST_LABELED_FEW_SHOT = False
_EVALUATE_GRANITE_SMALLEST_LABELED_REVERSED_FEW_SHOT = False
_EVALUATE_GRANITE_SMALLEST_COPRO = False
_EVALUATE_GRANITE_SMALLEST_COPRO_BROAD = False
_EVALUATE_GRANITE_SMALLEST_GEPA = False
_EVALUATE_GRANITE_SMALLEST_GEPA_EXTENDED = False
_EVALUATE_GRANITE_SMALLEST_GPT_ASTRA_SHORT = False
_EVALUATE_GRANITE_SMALLEST_GPT_ASTRA_MEDIUM = False
_EVALUATE_GEMMA_MEDIUM_ASTRA_SHORT = False
_EVALUATE_GPT_4O_ASTRA_SHORT = False

_EVALUATE_QWEN3_4B_INSTRUCT = False
_EVALUATE_MINISTRAL_3_3B = False
_EVALUATE_PHI4_MINI_3_8B = False
_EVALUATE_GEMMA3_4B = False
_EVALUATE_LLAMA3_2_3B = False
_EVALUATE_QWEN2_5_3B = False

_EVALUATE_GLICLASS_SMALL = False
_EVALUATE_MINILM_NLI = False
_EVALUATE_DEBERTA_XSMALL = False
_EVALUATE_MINILM_EMBEDDING = False
_EVALUATE_BGE_SMALL_EMBEDDING = True
_EVALUATE_MODERNBERT_BASE = False

_EVALUATE_GLICLASS_SMALL_DESCRIPTIONS = False
_EVALUATE_MINILM_NLI_DESCRIPTIONS = False
_EVALUATE_DEBERTA_XSMALL_DESCRIPTIONS = False

_EVALUATE_BGE_9_CENTROIDS = True
_EVALUATE_BGE_77_CENTROIDS = True
_EVALUATE_BGE_KNN = True
_EVALUATE_BGE_WEIGHTED_KNN = True
_EVALUATE_BGE_LINEAR_SVM = True
_EVALUATE_VOTING_ENSEMBLE = True

_DEMONSTRATION_COUNT = 9
_DEMONSTRATION_SEED = 42

_EXAMPLES_PER_CLASS = 20
_RANDOM_SEED = 42

_COPRO_BREADTH = 4  # Number of candidate prompts evaluated per iteration
_COPRO_DEPTH = 4  # Number of optimization iterations
_COPRO_EXAMPLES_PER_CLASS = 3
_COPRO_BROAD_DEPTH = 2
_COPRO_BROAD_EXAMPLES_PER_CLASS = 11
_COPRO_RANDOM_SEED = 42
_COPRO_TEMPERATURE = 1.0

_GEPA_SELECTION_PER_CLASS = 3
_GEPA_MAX_METRIC_CALLS = 400
_GEPA_MINIBATCH_SIZE = 5

_GPT_4O_INPUT_PRICE = 2.50
_GPT_4O_CACHED_INPUT_PRICE = 1.25
_GPT_4O_OUTPUT_PRICE = 10.00

_TOKENS_PER_MILLION = 1_000_000

_VERBOSE_LOGGING = True

_GPT_ASTRA_SHORT = """\
Choose one label for the customer's main banking issue.

- account_management: Eligibility, account closure, personal details, passcodes,
  identity verification, and source of funds.
- card_orders_and_delivery: Getting physical, virtual or disposable cards,
  delivery, expiry, renewal, and replacement.
- card_setup_and_use: Where cards are accepted, activation, linking, PINs,
  contactless, wallets, limits, and cards that don't work.
- card_payments: Purchases, declines, statement charges, duplicate or pending
  payments, reversals, and merchant refunds.
- cash_withdrawals: ATM access, cards retained by machines, withdrawal failures,
  amounts, fees, and rates.
- money_transfers: Sending or receiving bank transfers, salary, beneficiaries,
  delays, blocks, cancellations, and fees.
- account_funding: Adding money, cash or cheque deposits and all top-up issues
  including verification, fees, and missing funds.
- currency_exchange: Converting money, supported currencies, rates, and fees.
- security_and_fraud: Lost, stolen, or compromised cards or phones and any
  unrecognised payment, withdrawal, or direct debit."""

_GPT_ASTRA_MEDIUM = """\
Choose one label for the customer's main banking issue.

First check for security_and_fraud. Use it for lost, stolen or compromised
cards or phones, suspected fraud, and payments, withdrawals or direct debits
the customer does not recognise or authorise. A declined or blocked transaction
alone does not imply fraud.

Otherwise identify the banking activity. Keep fees, delays, failures, missing
money and incorrect rates with the activity that caused them.

- card_setup_and_use: Where or whether a card is accepted, activation, linking,
  PINs, contactless, digital wallets, disposable card limits and cards that
  fail to work. General usability belongs here even when paying is mentioned.
- card_payments: A specific purchase, declined or pending payment, duplicate
  or extra statement charge, reversal or refund. Requests to get money back
  from a seller belong here.
- card_orders_and_delivery: Obtaining physical, virtual, spare or disposable
  cards, card types, delivery arrangements, expiry, renewal and replacement.
- cash_withdrawals: ATM availability, withdrawals, incorrect cash amounts,
  debits after failed withdrawals and retrieving a card retained by a machine.
- account_funding: Adding money by card, cash or cheque, automatic funding
  and top-ups, including limits, verification and bank transfers used to top up.
- money_transfers: How to send or receive bank transfers, salary payments,
  beneficiaries, blocked transfers, cancellations and funds yet to arrive.
- currency_exchange: Converting money, supported currencies and general
  questions about exchange rates or conversion fees.
- account_management: Eligibility, supported countries, personal details,
  forgotten passcodes, account closure, identity checks and source of funds."""


# Results:
#   | Classifier                                 | Correct | Accuracy | Inference |
#   |                                            |  / 180  |          |   (CPU)   |
#   |--------------------------------------------|---------|----------|-----------|
#   | BGE Small - KNN                            |   179   |  99.44%  |      .1s  |
#   | BGE Small - weighted KNN                   |   178   |  98.89%  |      .1s  |
#   | Voting ensemble (BGE, ModernBERT, MiniML)  |   177   |  98.33%  |      .2s  |
#   | Gemma 4 12B                                |   176   |  97.78%  |    28.6s  |
#   | Gemma 4 12B - GPT Astra short              |   175   |  97.22%  |    41.9s  |
#   | GPT-4o - GPT Astra short                   |   175   |  97.22%  |     1.7s  |
#   | BGE Small                                  |   175   |  97.22%  |      .1s  |
#   | BGE Small - 77 centroids                   |   173   |  96.11%  |      .1s  |
#   | BGE Small - linear SVM                     |   173   |  96.67%  |      .1s  |
#   | ModernBERT Base                            |   173   |  96.11%  |      .1s  |
#   | GPT-4o                                     |   173   |  96.11%  |     1.6s  |
#   | All-MiniLM-L6-v2                           |   169   |  93.89%  |      .1s  |
#   | Logistic regression                        |   167   |  92.78%  |      .1s  |
#   | Granite 4.1 3B - GPT Astra short           |   165   |  91.67%  |     3.2s  |
#   | Granite 4.1 8B                             |   164   |  91.11%  |     9.7s  |
#   | Qwen 3 4B Instruct                         |   163   |  90.56%  |     6.5s  |
#   | BGE Small - nine centroids                 |   162   |  90.00%  |      .1s  |
#   | Granite 4.1 3B - GPT Astra medium          |   160   |  88.89%  |     3.0s  |
#   | Granite 4.1 3B - GEPA                      |   158   |  87.78%  |     3.0s  |
#   | Ministral 3 3B                             |   158   |  87.78%  |     7.6s  |
#   | Granite 4.1 3B                             |   157   |  87.22%  |     4.3s  |
#   | Granite 4.1 3B - COPRO optimized 4x2       |   157   |  87.22%  |     3.7s  |
#   | Phi-4 Mini 3.8B                            |   156   |  86.67%  |     2.3s  |
#   | Granite 4.1 3B - GEPA extended             |   155   |  86.11%  |     3.8s  |
#   | Granite 4.1 3B - COPRO optimized 4x4       |   155   |  86.11%  |     4.5s  |
#   | Granite 4.1 3B - 9 shot labeled            |   154   |  85.56%  |     4.5s  |
#   | Gemma 3 4B                                 |   154   |  85.56%  |     5.3s  |
#   | Granite 4.1 3B - COPRO optimized 4x2 broad |   146   |  81.11%  |     3.2s  |
#   | Granite 4.1 3B - 4 shot random             |   146   |  81.11%  |     4.4s  |
#   | Granite 4.1 3B - 9 shot reversed           |   145   |  80.56%  |     4.2s  |
#   | Qwen 2.5 3B                                |   138   |  76.67%  |     3.0s  |
#   | Granite 4.1 3B - 9 shot random             |   135   |  75.00%  |     4.1s  |
#   | Llama 3.2 3B                               |   129   |  71.67%  |     3.4s  |
#   | DeBERTa-v3 XSmall                          |   108   |  60.00%  |      .3s  |
#   | DeBERTa-v3 XSmall - descriptions           |    93   |  51.67%  |      .3s  |
#   | GLiClass Small                             |    84   |  46.67%  |      .2s  |
#   | GLiClass Small - descriptions              |    77   |  42.78%  |      .3s  |
#   | MiniLM NLI                                 |    66   |  36.67%  |      .2s  |
#   | MiniLM NLI - descriptions                  |    63   |  35.00%  |      .3s  |
#
def main() -> None:
    """Evaluate classifiers against a shared validation dataset."""
    dspy.configure(adapter=dspy.JSONAdapter())

    validation_examples = _load_validation_examples()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_directory = Path(".runs") / timestamp
    run_directory.mkdir(parents=True)

    print(f"Validation examples: {len(validation_examples):,}")
    print(f"Failed prediction reports: {run_directory}")
    print()

    evaluator = dspy.Evaluate(
        devset=validation_examples,
        metric=classification_accuracy,
        num_threads=1,
        max_errors=1,
        display_progress=True,
    )

    bge_experiments = [
        (_EVALUATE_BGE_9_CENTROIDS, "bge-9-centroids"),
        (_EVALUATE_BGE_77_CENTROIDS, "bge-77-centroids"),
        (_EVALUATE_BGE_KNN, "bge-knn"),
        (_EVALUATE_BGE_WEIGHTED_KNN, "bge-weighted-knn"),
        (_EVALUATE_BGE_LINEAR_SVM, "bge-linear-svm"),
    ]
    selected = [name for enabled, name in bge_experiments if enabled]
    if selected:
        _evaluate_bge_experiments(selected, evaluator, run_directory)

    if _EVALUATE_VOTING_ENSEMBLE:
        _evaluate_ensemble(evaluator, run_directory)

    discriminative_models = [
        (_EVALUATE_GLICLASS_SMALL, "gliclass-small"),
        (_EVALUATE_MINILM_NLI, "minilm-nli"),
        (_EVALUATE_DEBERTA_XSMALL, "deberta-xsmall"),
        (_EVALUATE_MINILM_EMBEDDING, "minilm-embedding"),
        (_EVALUATE_BGE_SMALL_EMBEDDING, "bge-small-embedding"),
        (_EVALUATE_MODERNBERT_BASE, "modernbert-base"),
    ]
    for enabled, model in discriminative_models:
        if enabled:
            _evaluate_discriminative_model(model, evaluator, run_directory)

    models_with_descriptions = [
        (_EVALUATE_GLICLASS_SMALL_DESCRIPTIONS, "gliclass-small"),
        (_EVALUATE_MINILM_NLI_DESCRIPTIONS, "minilm-nli"),
        (_EVALUATE_DEBERTA_XSMALL_DESCRIPTIONS, "deberta-xsmall"),
    ]
    for enabled, model in models_with_descriptions:
        if enabled:
            _evaluate_discriminative_model(
                model, evaluator, run_directory, use_descriptions=True
            )

    if _EVALUATE_LOCAL_REGRESSION:
        regression = get_local_regression_classifier()

        _evaluate_classifier(
            "Logistic regression",
            regression,
            evaluator,
            run_directory / "logistic_regression.txt",
        )

    if _EVALUATE_GRANITE_BASELINE:
        granite_smallest_baseline = get_granite_smallest_classifier(
            include_descriptions=False,
        )

        _evaluate_classifier(
            "Granite 4.1 3B - Baseline",
            granite_smallest_baseline,
            evaluator,
            run_directory / "granite4.1-3b.txt",
        )

    granite_smallest_descriptions: dspy.Predict | None = None

    if _EVALUATE_GRANITE_SMALLEST:
        granite_smallest_descriptions = get_granite_smallest_classifier(
            include_descriptions=True,
        )

        _evaluate_classifier(
            "Granite 4.1 3B - Classification descriptions",
            granite_smallest_descriptions,
            evaluator,
            run_directory / "granite4.1-3b-desc.txt",
        )

    if _EVALUATE_GRANITE_SMALLEST_FEW_SHOT:
        if granite_smallest_descriptions is None:
            granite_smallest_descriptions = get_granite_smallest_classifier(
                include_descriptions=True,
            )

        granite_smallest_few_shot = _compile_few_shot_classifier(
            granite_smallest_descriptions
        )

        _print_demonstrations(granite_smallest_few_shot)

        _evaluate_classifier(
            f"Granite 4.1 3B - with {_DEMONSTRATION_COUNT} demonstrations",
            granite_smallest_few_shot,
            evaluator,
            run_directory / f"granite4.1-3b-{_DEMONSTRATION_COUNT}shot.txt",
        )

    if _EVALUATE_GRANITE_SMALLEST_LABELED_FEW_SHOT:
        if granite_smallest_descriptions is None:
            granite_smallest_descriptions = get_granite_smallest_classifier(
                include_descriptions=True,
            )

        granite_smallest_labeled_few_shot = _compile_labeled_few_shot_classifier(
            granite_smallest_descriptions
        )

        _print_demonstrations(granite_smallest_labeled_few_shot)

        _evaluate_classifier(
            f"Granite 4.1 3B - with {_DEMONSTRATION_COUNT} labeled demonstrations",
            granite_smallest_labeled_few_shot,
            evaluator,
            run_directory / f"granite4.1-3b-{_DEMONSTRATION_COUNT}shot-labeled.txt",
        )

    if _EVALUATE_GRANITE_SMALLEST_LABELED_REVERSED_FEW_SHOT:
        if granite_smallest_descriptions is None:
            granite_smallest_descriptions = get_granite_smallest_classifier(
                include_descriptions=True,
            )

        granite_smallest_labeled_reversed_few_shot = (
            _compile_labeled_few_shot_classifier(
                granite_smallest_descriptions,
                reversed=True,
            )
        )

        _print_demonstrations(granite_smallest_labeled_reversed_few_shot)

        _evaluate_classifier(
            f"Granite 4.1 3B - with {_DEMONSTRATION_COUNT} labeled demonstrations",
            granite_smallest_labeled_reversed_few_shot,
            evaluator,
            run_directory
            / (f"granite4.1-3b-{_DEMONSTRATION_COUNT}shot-labeled-reversed.txt"),
        )

    if _EVALUATE_GRANITE_SMALLEST_COPRO:
        if granite_smallest_descriptions is None:
            granite_smallest_descriptions = get_granite_smallest_classifier(
                include_descriptions=True,
            )

        granite_copro = _compile_copro_classifier(
            granite_smallest_descriptions,
        )

        _evaluate_classifier(
            "Granite 4.1 3B - COPRO optimized instructions",
            granite_copro,
            evaluator,
            run_directory / "granite4.1-3b-copro.txt",
        )

    if _EVALUATE_GRANITE_SMALLEST_COPRO_BROAD:
        if granite_smallest_descriptions is None:
            granite_smallest_descriptions = get_granite_smallest_classifier(
                include_descriptions=True,
            )

        granite_broad = _compile_copro_classifier(
            granite_smallest_descriptions,
            broad=True,
        )

        _evaluate_classifier(
            "Granite 4.1 3B - COPRO broad (all 77 intents)",
            granite_broad,
            evaluator,
            run_directory / "granite4.1-3b-copro-broad.txt",
        )

    if _EVALUATE_GRANITE_SMALLEST_GEPA:
        if granite_smallest_descriptions is None:
            granite_smallest_descriptions = get_granite_smallest_classifier(
                include_descriptions=True,
            )

        granite_gepa = _compile_gepa_classifier(granite_smallest_descriptions)
        _evaluate_classifier(
            "Granite 4.1 3B - GEPA optimized instructions",
            granite_gepa,
            evaluator,
            run_directory / "granite4.1-3b-gepa.txt",
        )

    if _EVALUATE_GRANITE_SMALLEST_GEPA_EXTENDED:
        if granite_smallest_descriptions is None:
            granite_smallest_descriptions = get_granite_smallest_classifier(
                include_descriptions=True,
            )

        granite_gepa = _compile_gepa_classifier(
            granite_smallest_descriptions,
            extended_instructions=True,
        )
        _evaluate_classifier(
            "Granite 4.1 3B - GEPA optimized, extended instructions",
            granite_gepa,
            evaluator,
            run_directory / "granite4.1-3b-gepa-ext.txt",
        )

    if _EVALUATE_GRANITE_SMALLEST_GPT_ASTRA_SHORT:
        granite_short = get_granite_smallest_classifier()
        _set_astra_instructions(granite_short, _GPT_ASTRA_SHORT)
        _evaluate_classifier(
            "Granite 4.1 3B - GPT Astra short",
            granite_short,
            evaluator,
            run_directory / "granite4.1-3b-gpt-astra-short.txt",
        )

    if _EVALUATE_GRANITE_SMALLEST_GPT_ASTRA_MEDIUM:
        granite_medium = get_granite_smallest_classifier()
        _set_astra_instructions(granite_medium, _GPT_ASTRA_MEDIUM)
        _evaluate_classifier(
            "Granite 4.1 3B - GPT Astra medium",
            granite_medium,
            evaluator,
            run_directory / "granite4.1-3b-gpt-astra-medium.txt",
        )

    local_models = [
        (_EVALUATE_QWEN3_4B_INSTRUCT, "qwen3:4b-instruct"),
        (_EVALUATE_MINISTRAL_3_3B, "ministral-3:3b"),
        (_EVALUATE_PHI4_MINI_3_8B, "phi4-mini:3.8b"),
        (_EVALUATE_GEMMA3_4B, "gemma3:4b"),
        (_EVALUATE_LLAMA3_2_3B, "llama3.2:3b"),
        (_EVALUATE_QWEN2_5_3B, "qwen2.5:3b"),
    ]
    for enabled, model in local_models:
        if enabled:
            _evaluate_local_model(model, evaluator, run_directory)

    if _EVALUATE_GRANITE_SMALL:
        granite_small_descriptions = get_granite_small_classifier(
            include_descriptions=True,
        )

        _evaluate_classifier(
            "Granite 4.1 8B - Classification descriptions",
            granite_small_descriptions,
            evaluator,
            run_directory / "granite4.1-8b-desc.txt",
        )

    if _EVALUATE_GEMMA_MEDIUM:
        gemma_medium_descriptions = get_gemma_medium_classifier(
            include_descriptions=True,
        )

        _evaluate_classifier(
            "Gemma 4 12B - Classification descriptions",
            gemma_medium_descriptions,
            evaluator,
            run_directory / "gemma4-12b-desc.txt",
        )

    if _EVALUATE_GEMMA_MEDIUM_ASTRA_SHORT:
        gemma_short = get_gemma_medium_classifier()
        _set_astra_instructions(gemma_short, _GPT_ASTRA_SHORT)
        _evaluate_classifier(
            "Gemma 4 12B - Astra short",
            gemma_short,
            evaluator,
            run_directory / "gemma4-12b-astra-short.txt",
        )

    if _EVALUATE_GPT_4O:
        gpt_4o = create_gpt_4o_classifier(
            descriptions_path=_DATASET_DIRECTORY / "banking77.json",
        )

        with dspy.track_usage() as tracker:
            _evaluate_classifier(
                "GPT-4o - Classification descriptions",
                gpt_4o,
                evaluator,
                run_directory / "gpt-4o-desc.txt",
            )

        usage = tracker.get_total_tokens()

        _print_gpt_4o_usage(usage)

    if _EVALUATE_GPT_4O_ASTRA_SHORT:
        gpt_short = create_gpt_4o_classifier()
        _set_astra_instructions(gpt_short, _GPT_ASTRA_SHORT)
        with dspy.track_usage() as tracker:
            _evaluate_classifier(
                "GPT-4o - Astra short",
                gpt_short,
                evaluator,
                run_directory / "gpt-4o-astra-short.txt",
            )

        usage = tracker.get_total_tokens()
        _print_gpt_4o_usage(usage)


def classification_accuracy(
    example: dspy.Example,
    prediction: dspy.Prediction,
    trace: object | None = None,
) -> bool:
    """Determine whether the predicted classification is acceptable."""
    if prediction.classification == example.classification:
        return True

    if example.alternative_classification is not None:
        return prediction.classification == example.alternative_classification

    return False


def _evaluate_bge_experiments(
    names: list[str], evaluator: dspy.Evaluate, run_directory: Path
) -> None:
    from ._classifiers._discriminative import BgeTraining, create_bge_classifier

    print("Preparing BGE Small training vectors...")
    training = BgeTraining(_DATASET_DIRECTORY)
    for name in names:
        classifier = create_bge_classifier(name, training)
        _ = classifier(message=_WARM_UP_MESSAGE)
        _evaluate_classifier(name, classifier, evaluator, run_directory / f"{name}.txt")


def _evaluate_ensemble(evaluator: dspy.Evaluate, run_directory: Path) -> None:
    from ._classifiers._discriminative import VotingEnsemble

    print("Preparing voting ensemble...")
    classifier = VotingEnsemble(_DATASET_DIRECTORY)
    _ = classifier(message=_WARM_UP_MESSAGE)
    _evaluate_classifier(
        "Majority vote - BGE Small, ModernBERT and MiniLM",
        classifier,
        evaluator,
        run_directory / "voting-ensemble.txt",
    )


def _evaluate_discriminative_model(
    model: str,
    evaluator: dspy.Evaluate,
    run_directory: Path,
    *,
    use_descriptions: bool = False,
) -> None:
    from ._classifiers._discriminative import create_classifier

    name = f"{model}-desc" if use_descriptions else model
    print(f"Preparing {name}...")
    classifier = create_classifier(
        model, _DATASET_DIRECTORY, use_descriptions=use_descriptions
    )
    _ = classifier(message=_WARM_UP_MESSAGE)
    _evaluate_classifier(name, classifier, evaluator, run_directory / f"{name}.txt")


def _evaluate_local_model(
    model: str,
    evaluator: dspy.Evaluate,
    run_directory: Path,
) -> None:
    classifier = _create_local_llm_classifier(
        ollama_model_identifier=model,
        description_path=_DATASET_DIRECTORY / _MAPPING_FILENAME,
    )
    report_name = model.replace(":", "-") + "-desc.txt"
    print(f"Warming up {model}...")
    try:
        _ = classifier(message=_WARM_UP_MESSAGE)
        _evaluate_classifier(
            f"{model} - Classification descriptions",
            classifier,
            evaluator,
            run_directory / report_name,
        )
    finally:
        # Release the model's memory before loading the next one.
        subprocess.run(["ollama", "stop", model], check=True)


def _set_astra_instructions(classifier: dspy.Predict, instructions: str) -> None:
    signature = classifier.signature
    if signature is None:
        raise ValueError("Astra instructions require a classification signature.")
    classifier.signature = signature.with_instructions(instructions)


def _evaluate_classifier(
    name: str,
    classifier: dspy.Module,
    evaluator: dspy.Evaluate,
    report_path: Path,
) -> None:
    history_start = 0

    if isinstance(classifier, dspy.Predict):
        history_start = len(classifier.history)

    with print_elapsed_time():
        print()
        print("-" * 40)
        print(name)
        print()

        # DSPy performs the iteration, inference, evaluation, and aggregation.
        start = perf_counter()
        result = evaluator(classifier)
        elapsed = perf_counter() - start

        correct = sum(score for _example, _prediction, score in result.results)

        total = len(result.results)

        if _VERBOSE_LOGGING:
            print(f"Correct predictions:   {correct}")
            print(f"Incorrect predictions: {total - correct}")
            print(f"Accuracy:              {result.score:.2f}%")
            print(f"Mean evaluation time:  {elapsed * 1000 / total:.2f} ms/message")
        else:
            print(f"Accuracy: {result.score:.2f}%")

    with report_path.open("x", encoding="utf-8") as report:
        if isinstance(classifier, dspy.Predict):
            _write_first_prompt(
                report,
                classifier,
                history_start,
            )

        print("FAILED PREDICTIONS", file=report)
        print("=" * 60, file=report)
        print(file=report)

        for example, prediction, score in result.results:
            if score:
                continue

            print(f"Message:     {example.message}", file=report)
            print(f"Expected:    {example.classification}", file=report)

            alternative = example.alternative_classification

            if alternative is not None:
                print(f"Alternative: {alternative}", file=report)

            print(f"Predicted:   {prediction.classification}", file=report)
            print(file=report)


def _load_validation_examples() -> list[dspy.Example]:
    path = _DATASET_DIRECTORY / "test.json"

    with path.open(encoding="utf-8") as file:
        rows = json.load(file)

    rng = Random(_RANDOM_SEED)
    rng.shuffle(rows)

    classifications = {row["original_classification"] for row in rows}

    examples: list[dspy.Example] = []

    for classification in sorted(classifications):
        matches = [
            row for row in rows if row["original_classification"] == classification
        ]

        if len(matches) < _EXAMPLES_PER_CLASS:
            raise ValueError(f"Insufficient examples for {classification}.")

        for row in matches[:_EXAMPLES_PER_CLASS]:
            example = dspy.Example(
                message=row["message"],
                classification=row["original_classification"],
                alternative_classification=row.get("alternative_classification"),
            )

            examples.append(example.with_inputs("message"))

    return examples


def _load_training_examples() -> list[dspy.Example]:
    training = load_training_examples(_DATASET_DIRECTORY)

    examples: list[dspy.Example] = []

    for row in training:
        example = dspy.Example(
            message=row.message,
            classification=row.classification,
        )

        examples.append(example.with_inputs("message"))

    return examples


def _load_copro_examples(*, broad: bool = False) -> list[dspy.Example]:
    if broad:
        sample = _load_broad_copro_sample()
    else:
        sample = load_validation_sample(
            _DATASET_DIRECTORY,
            per_class=_COPRO_EXAMPLES_PER_CLASS,
            seed=_COPRO_RANDOM_SEED,
        )

    examples: list[dspy.Example] = []

    for row in sample:
        example = dspy.Example(
            message=row.message,
            classification=row.classification,
            alternative_classification=None,
        )

        examples.append(example.with_inputs("message"))

    return examples


def _load_broad_copro_sample() -> list[_machine_learning._Example]:
    mapping = _machine_learning._load_intent_mapping(_DATASET_DIRECTORY)
    rows = _machine_learning._load_examples(_DATASET_DIRECTORY, mapping)
    _, validation = _machine_learning._split_examples(rows)

    labels = sorted(set(mapping.values()))
    if len(labels) != 9 or len(mapping) != 77:
        raise ValueError("Broad COPRO requires 77 intents across nine classes.")

    rng = Random(_COPRO_RANDOM_SEED)
    rng.shuffle(validation)
    sample: list[_machine_learning._Example] = []
    for label in labels:
        # Reserve one random example per intent before filling the remaining places.
        missing = {intent for intent, group in mapping.items() if group == label}
        selected = []
        remaining = []
        for row in validation:
            if row.classification != label:
                continue
            if row.original_intent in missing:
                selected.append(row)
                missing.remove(row.original_intent)
            else:
                remaining.append(row)

        if missing:
            raise ValueError(
                f"Missing validation intents for {label}: {sorted(missing)}"
            )
        extra = _COPRO_BROAD_EXAMPLES_PER_CLASS - len(selected)
        if not 0 <= extra <= len(remaining):
            raise ValueError(f"Cannot meet the broad COPRO quota for {label}.")
        selected.extend(remaining[:extra])
        sample.extend(selected)

    return sample


def _create_copro_prompt_model() -> dspy.LM:
    return dspy.LM(
        model="openai/gpt-4o",
        temperature=_COPRO_TEMPERATURE,
        max_tokens=2_048,
        cache=False,
    )


def _compile_copro_classifier(
    student_classifier: dspy.Predict,
    *,
    broad: bool = False,
) -> dspy.Predict:
    optimization_examples = _load_copro_examples(broad=broad)
    depth = _COPRO_BROAD_DEPTH if broad else _COPRO_DEPTH
    original = getattr(student_classifier.signature, "instructions", None)
    if not isinstance(original, str):
        raise ValueError("COPRO requires a student with instructions.")
    prompt_model = _create_copro_prompt_model()

    print()
    print("-" * 40)
    print(
        "COPRO broad instruction optimization"
        if broad
        else "COPRO instruction optimization"
    )
    print()
    print(f"Optimization examples: {len(optimization_examples)}")
    print(f"Breadth:               {_COPRO_BREADTH}")
    print(f"Depth:                 {depth}")
    print()

    optimizer = dspy.COPRO(
        metric=classification_accuracy,
        breadth=_COPRO_BREADTH,
        depth=depth,
        init_temperature=_COPRO_TEMPERATURE,
    )

    with print_elapsed_time(), _suppress_optimizer_logging("copro_optimizer"):
        with dspy.context(lm=prompt_model, max_errors=1):
            with dspy.track_usage() as tracker:
                compiled_classifier = optimizer.compile(
                    student=student_classifier,
                    trainset=optimization_examples,
                    eval_kwargs={
                        "num_threads": 1,
                        "display_progress": False,
                        "display_table": False,
                    },
                )

    usage = tracker.get_total_tokens()
    _print_copro_summary(compiled_classifier, original)

    print()
    print("COPRO instruction generation - GPT-4o")

    _print_gpt_4o_usage(usage)

    return compiled_classifier


def _print_copro_summary(classifier: dspy.Predict, original: str) -> None:
    # COPRO ranks its retained candidates by descending optimization score.
    candidates = vars(classifier)["candidate_programs"]
    calls = vars(classifier)["total_calls"]
    scores = {candidate["score"] for candidate in candidates}
    original_score = next(
        (c["score"] for c in candidates if c["instruction"] == original),
        None,
    )
    retained = candidates[0]["instruction"] == original

    print()
    print("COPRO optimization summary")
    if original_score is None:
        print("Original instruction score: unavailable")
    else:
        print(f"Original instruction score: {original_score:.2f}%")
    print(f"Best instruction score:     {max(scores):.2f}%")
    print(f"Candidates evaluated:       {calls}")
    print(f"Distinct candidate scores:  {len(scores)}")
    print(f"Original instructions retained: {'Yes' if retained else 'No'}")


def _compile_gepa_classifier(
    student: dspy.Predict, extended_instructions: bool = False
) -> dspy.Predict:
    reflection, selection = _load_gepa_examples()
    reflection_model = dspy.LM(
        model="openai/gpt-4o",
        temperature=1.0,
        max_tokens=2_048,
        cache=False,
    )
    if extended_instructions:
        proposer = InstructionProposer(
            additional_instructions=(
                "Keep all nine classification names and a concise description of each. "
                "You may revise the task instructions and the descriptions together. "
                "Identify recurring classification errors and determine which category "
                "boundaries are unclear or overlapping. "
                "Improve the instructions by explicitly distinguishing categories "
                "that the classifier confuses. "
                "Where appropriate, explain which category takes precedence when "
                "a customer message concerns multiple categories. "
                "Preserve distinctions that already produce correct classifications. "
                "Avoid purely stylistic changes and unnecessary verbosity. "
                "Do not include examples, demonstrations, or output formatting "
                "instructions. Require exactly one classification."
            ),
        )
    else:
        proposer = InstructionProposer(
            additional_instructions=(
                "Keep all nine classification names and a concise description of each. "
                "You may revise the task instructions and the descriptions together. "
                "Do not include examples or demonstrations. Require exactly one label "
                "and leave output formatting to the existing adapter."
            ),
        )
    optimizer = dspy.GEPA(
        metric=_gepa_feedback,
        reflection_lm=reflection_model,
        instruction_proposer=proposer,
        reflection_minibatch_size=_GEPA_MINIBATCH_SIZE,
        max_metric_calls=_GEPA_MAX_METRIC_CALLS,
        num_threads=1,
        track_stats=True,
        seed=_RANDOM_SEED,
    )

    print()
    print("-" * 40)
    print("GEPA instruction optimization")
    print()
    print(f"Reflection examples:   {len(reflection)}")
    print(f"Selection examples:    {len(selection)}")
    print(f"Metric call budget:    {_GEPA_MAX_METRIC_CALLS}")
    print()

    with (
        print_elapsed_time(),
        _suppress_optimizer_logging("gepa.gepa"),
        dspy.track_usage() as tracker,
    ):
        compiled = optimizer.compile(
            student=student,
            trainset=reflection,
            valset=selection,
        )

    if not isinstance(compiled, dspy.Predict):
        raise TypeError("Expected GEPA to return a DSPy predictor.")

    _print_gepa_summary(compiled)
    print()
    print("GEPA reflection - GPT-4o")
    usage = tracker.get_total_tokens()
    _print_gpt_4o_usage(usage)
    return compiled


def _load_gepa_examples() -> tuple[list[dspy.Example], list[dspy.Example]]:
    # Split the same 99 examples used by broad COPRO, keeping both sets balanced.
    examples = _load_copro_examples(broad=True)
    rng = Random(_RANDOM_SEED)
    rng.shuffle(examples)
    labels = sorted({example.classification for example in examples})
    reflection: list[dspy.Example] = []
    selection: list[dspy.Example] = []
    for label in labels:
        group = [example for example in examples if example.classification == label]
        if not 0 < _GEPA_SELECTION_PER_CLASS < len(group):
            raise ValueError(f"Cannot split GEPA examples for {label}.")
        selection.extend(group[:_GEPA_SELECTION_PER_CLASS])
        reflection.extend(group[_GEPA_SELECTION_PER_CLASS:])

    return reflection, selection


def _gepa_feedback(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: object | None = None,
    pred_name: str | None = None,
    pred_trace: object | None = None,
    program_trace: object | None = None,
) -> ScoreWithFeedback:
    correct = classification_accuracy(gold, pred)
    if correct:
        feedback = f"Correctly classified as {pred.classification}."
    else:
        feedback = f"Expected {gold.classification}, predicted {pred.classification}."
    return ScoreWithFeedback(score=float(correct), feedback=feedback)


def _print_gepa_summary(classifier: dspy.Predict) -> None:
    results = vars(classifier)["detailed_results"]
    scores = results.val_aggregate_scores
    retained = results.best_idx == 0

    print()
    print("GEPA optimization summary (selection set)")
    print(f"Original instruction score: {scores[0]:.2%}")
    print(f"Best instruction score:     {scores[results.best_idx]:.2%}")
    print(f"Fully scored candidates:    {len(scores)}")
    print(f"Metric calls:               {results.total_metric_calls}")
    print(f"Original instructions retained: {'Yes' if retained else 'No'}")


def _select_balanced_demonstrations(
    training_examples: list[dspy.Example],
    reversed: bool = False,
) -> list[dspy.Example]:
    grouped: dict[str, list[dspy.Example]] = {}

    for example in training_examples:
        classification = example.classification

        if classification not in grouped:
            grouped[classification] = []

        grouped[classification].append(example)

    if len(grouped) != _DEMONSTRATION_COUNT:
        raise ValueError(
            f"Expected {_DEMONSTRATION_COUNT} classifications, "
            f"but found {len(grouped)}."
        )

    rng = Random(_DEMONSTRATION_SEED)

    demonstrations: list[dspy.Example] = []

    for classification in sorted(grouped):
        candidates = grouped[classification]
        demonstration = rng.choice(candidates)
        demonstrations.append(demonstration)

    rng.shuffle(demonstrations)

    if reversed:
        demonstrations.reverse()

    return demonstrations


def _compile_few_shot_classifier(
    student_classifier: dspy.Predict,
) -> dspy.Predict:
    training_examples = _load_training_examples()

    optimizer = dspy.LabeledFewShot(
        k=_DEMONSTRATION_COUNT,
    )

    compiled_classifier = optimizer.compile(
        student=student_classifier,
        trainset=training_examples,
    )

    language_model = student_classifier.get_lm()
    compiled_classifier.set_lm(language_model)

    return compiled_classifier


def _compile_labeled_few_shot_classifier(
    student_classifier: dspy.Predict, reversed: bool = False
) -> dspy.Predict:
    training_examples = _load_training_examples()

    demonstrations = _select_balanced_demonstrations(
        training_examples,
        reversed=reversed,
    )

    optimizer = dspy.LabeledFewShot(
        k=_DEMONSTRATION_COUNT,
    )

    compiled_classifier = optimizer.compile(
        student=student_classifier,
        trainset=demonstrations,
        sample=False,
    )

    language_model = student_classifier.get_lm()
    compiled_classifier.set_lm(language_model)

    return compiled_classifier


def _print_demonstrations(
    classifier: dspy.Predict,
) -> None:
    print()
    print("Selected demonstrations")
    print("-" * 20)

    for index, example in enumerate(classifier.demos, start=1):
        print()
        print(f"Demonstration {index}")
        print(f"Message:        {example.message}")
        print(f"Classification: {example.classification}")

    print()


def _write_first_prompt(
    report: TextIO,
    classifier: dspy.Predict,
    history_start: int,
) -> None:
    print("FIRST EVALUATION PROMPT", file=report)
    print("=" * 60, file=report)
    print(file=report)

    if len(classifier.history) <= history_start:
        print("No prompt history available.", file=report)
        print(file=report)
        return

    interaction = classifier.history[history_start]
    messages = interaction["messages"]

    usage = interaction.get("usage") or {}
    input_tokens = usage.get("prompt_tokens")

    if input_tokens is not None:
        print(f"Input tokens: {input_tokens:,}", file=report)
        print(file=report)

    for message in messages:
        role = message["role"].upper()
        content = message["content"]

        print(role, file=report)
        print("-" * 60, file=report)

        if isinstance(content, str):
            print(content, file=report)
        else:
            formatted = json.dumps(
                content,
                indent=4,
                ensure_ascii=False,
            )
            print(formatted, file=report)

        print(file=report)


def _print_gpt_4o_usage(
    usage: dict[str, dict[str, Any]],
) -> None:
    model_usage = usage.get("openai/gpt-4o")

    if not model_usage:
        print("GPT-4o token usage is unavailable.")
        return

    input_tokens = model_usage["prompt_tokens"]
    output_tokens = model_usage["completion_tokens"]

    input_details = model_usage.get("prompt_tokens_details") or {}
    cached_input_tokens = input_details.get("cached_tokens") or 0

    uncached_input_tokens = input_tokens - cached_input_tokens

    input_cost = uncached_input_tokens * _GPT_4O_INPUT_PRICE / _TOKENS_PER_MILLION

    cached_input_cost = (
        cached_input_tokens * _GPT_4O_CACHED_INPUT_PRICE / _TOKENS_PER_MILLION
    )

    output_cost = output_tokens * _GPT_4O_OUTPUT_PRICE / _TOKENS_PER_MILLION

    total_cost = input_cost + cached_input_cost + output_cost
    total_tokens = input_tokens + output_tokens

    print()
    print("Token usage")
    print(f"  Input:            {input_tokens:>10,}")
    print(f"  Uncached input:   {uncached_input_tokens:>10,}")
    print(f"  Cached input:     {cached_input_tokens:>10,}")
    print(f"  Output:           {output_tokens:>10,}")
    print(f"  Total:            {total_tokens:>10,}")

    print()
    print("Estimated cost (USD)")
    print(f"  Uncached input:   ${input_cost:>9.6f}")
    print(f"  Cached input:     ${cached_input_cost:>9.6f}")
    print(f"  Output:           ${output_cost:>9.6f}")
    print(f"  Total:            ${total_cost:>9.6f}")
    print()


@contextmanager
def _suppress_optimizer_logging(name: str) -> Generator[None]:
    optimizer_logger = logging.getLogger(f"dspy.teleprompt.{name}")
    evaluation_logger = logging.getLogger("dspy.evaluate.evaluate")

    optimizer_level = optimizer_logger.level
    evaluation_level = evaluation_logger.level

    try:
        optimizer_logger.setLevel(logging.WARNING)
        evaluation_logger.setLevel(logging.WARNING)

        yield

    finally:
        optimizer_logger.setLevel(optimizer_level)
        evaluation_logger.setLevel(evaluation_level)


if __name__ == "__main__":
    main()
