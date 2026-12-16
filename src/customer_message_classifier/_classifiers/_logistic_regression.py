"""Classify customer messages using logistic regression."""

from pathlib import Path

import dspy
import joblib
from sklearn.pipeline import Pipeline


# A DSPy module encapsulates an operation that accepts inputs and produces outputs.
# Although DSPy is primarily associated with programming language models, a custom
# module can contain ordinary Python logic, traditonal machine learning inference,
# database lookups, or other computational operations.
# https://dspy.ai/current/getting-started/changing-modules/
class LogisticRegressionClassifier(dspy.Module):
    """Classify customer messages using a trained scikit-learn pipeline."""

    def __init__(
        self,
        model_path: Path,
    ) -> None:
        super().__init__()

        # Load the model once, and use it for all predictions.
        self._model: Pipeline = joblib.load(model_path)

    # Defines what happens when the DSPy module is called.
    # DSPy provides the underlying `__call__()` implementation.
    # So we can invoke our classifier like a function:
    #    result = classifier(message="Someone has stolen my bank card.")
    # https://dspy.ai/3.4.0/api/primitives/Prediction/
    def forward(
        self,
        message: str,
    ) -> dspy.Prediction:
        predictions = self._model.predict([message])

        return dspy.Prediction(
            classification=predictions[0],
        )
