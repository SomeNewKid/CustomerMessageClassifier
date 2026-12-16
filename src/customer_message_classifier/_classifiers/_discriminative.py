"""CPU classifiers backed by pinned local Hugging Face snapshots."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random
from typing import Any

import dspy
import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .._machine_learning import load_training_examples

_ROOT = Path(r"C:\Git\__Models")
_TRAINED = Path("models")
_SNAPSHOTS = {
    "gliclass-small": _ROOT
    / "knowledgator/gliclass-small-v1.0"
    / "21edefaf7951f68c68c505f9139ba536d3b448f7",
    "minilm-nli": _ROOT
    / "cross-encoder/nli-MiniLM2-L6-H768"
    / "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
    "deberta-xsmall": _ROOT
    / "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
    / "262ae02f29173eec1c250f90804dc7edc677dcff",
    "minilm-embedding": _ROOT
    / "sentence-transformers/all-MiniLM-L6-v2"
    / "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "bge-small-embedding": _ROOT
    / "BAAI/bge-small-en-v1.5"
    / "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "modernbert-base": _ROOT
    / "answerdotai/ModernBERT-base"
    / "8949b909ec900327062f0ebf497f51aef5e6f0c8",
}
_BATCH_SIZE = 32
_MAX_LENGTH = 128
_EPOCHS = 2


class _Classifier(dspy.Module):
    def forward(self, message: str) -> dspy.Prediction:
        """Return the highest-scoring banking category."""
        with torch.inference_mode():
            label = self._classify(message)
        return dspy.Prediction(classification=label)

    def _classify(self, message: str) -> str:
        raise NotImplementedError


class _GLiClass(_Classifier):
    def __init__(self, path: Path, candidates: dict[str, str]) -> None:
        super().__init__()
        from gliclass import GLiClassModel, ZeroShotClassificationPipeline

        model = GLiClassModel.from_pretrained(str(path), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self._pipeline = ZeroShotClassificationPipeline(
            model.eval(),
            tokenizer,
            classification_type="single-label",
            device="cpu",
            progress_bar=False,
        )
        self._labels = {text: label for label, text in candidates.items()}

    def _classify(self, message: str) -> str:
        results = self._pipeline(message, list(self._labels))[0]
        return self._labels[results[0]["label"]]


class _NLI(_Classifier):
    def __init__(self, path: Path, candidates: dict[str, str]) -> None:
        super().__init__()
        self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True
        ).eval()
        self._entailment = self._model.config.label2id["entailment"]
        self._labels = list(candidates)
        self._hypotheses = [
            f"This banking enquiry concerns {text.rstrip('.')}."
            for text in candidates.values()
        ]

    def _classify(self, message: str) -> str:
        inputs = self._tokenizer(
            [message] * len(self._labels),
            self._hypotheses,
            padding=True,
            truncation="only_first",
            max_length=256,
            return_tensors="pt",
        )
        logits = self._model(**inputs).logits
        best = logits[:, self._entailment].argmax().item()
        return self._labels[best]


class _Encoder:
    def __init__(self, name: str, path: Path) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self._model = AutoModel.from_pretrained(path, local_files_only=True).eval()
        self._use_cls = name == "bge-small-embedding"

    def encode_training(self, messages: list[str]) -> np.ndarray:
        """Encode a training partition in bounded batches."""
        features = []
        for start in range(0, len(messages), _BATCH_SIZE):
            if start % 1024 == 0:
                print(f"Encoding training messages: {start:,} / {len(messages):,}")
            features.append(self.encode(messages[start : start + _BATCH_SIZE]))
        return np.concatenate(features)

    @torch.inference_mode()
    def encode(self, messages: list[str]) -> np.ndarray:
        """Return unit-length vectors for cosine similarity."""
        inputs = _tokenize(self._tokenizer, messages)
        hidden = self._model(**inputs).last_hidden_state
        if self._use_cls:
            vectors = hidden[:, 0]
        else:
            mask = inputs.attention_mask.unsqueeze(-1)
            vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        return torch.nn.functional.normalize(vectors, dim=1).numpy()


class _Embedding(_Classifier):
    def __init__(self, name: str, path: Path, dataset: Path) -> None:
        super().__init__()
        self._encoder = _Encoder(name, path)
        saved = _TRAINED / f"{name}-logistic-regression.joblib"
        if saved.exists():
            self._head = joblib.load(saved)
        else:
            training = load_training_examples(dataset)
            features = self._encoder.encode_training([r.message for r in training])
            self._head = LogisticRegression(max_iter=1000)
            self._head.fit(features, [r.classification for r in training])
            saved.parent.mkdir(exist_ok=True)
            joblib.dump(self._head, saved)

    def _classify(self, message: str) -> str:
        vector = self._encoder.encode([message])
        return str(self._head.predict(vector)[0])


class BgeTraining:
    """Share the BGE encoder and training vectors across classification methods."""

    def __init__(self, dataset: Path) -> None:
        name = "bge-small-embedding"
        path = _SNAPSHOTS[name]
        self.encoder = _Encoder(name, path)
        rows = load_training_examples(dataset)
        self.labels = [row.classification for row in rows]
        self.intents = [row.original_intent for row in rows]
        messages = [row.message for row in rows]

        # A new model revision, truncation limit or message order invalidates the cache.
        key = json.dumps([str(path), _MAX_LENGTH, messages]).encode()
        digest = hashlib.sha256(key).hexdigest()[:16]
        cache = _TRAINED / f"bge-training-{digest}.npy"
        if cache.exists():
            self.vectors = np.load(cache)
        else:
            self.vectors = self.encoder.encode_training(messages)
            cache.parent.mkdir(exist_ok=True)
            np.save(cache, self.vectors)


class _Centroids(_Classifier):
    def __init__(self, training: BgeTraining, *, by_intent: bool) -> None:
        super().__init__()
        self._encoder = training.encoder
        groups = training.intents if by_intent else training.labels
        indices: dict[str, list[int]] = {}
        for index, group in enumerate(groups):
            indices.setdefault(group, []).append(index)

        centers = []
        self._labels = []
        for members in indices.values():
            center = training.vectors[members].mean(axis=0)
            centers.append(center / np.linalg.norm(center))
            # Each original intent maps to exactly one consolidated label.
            self._labels.append(training.labels[members[0]])
        self._centers = np.stack(centers)

    def _classify(self, message: str) -> str:
        vector = self._encoder.encode([message])[0]
        scores = self._centers @ vector
        return self._labels[scores.argmax()]


class _Neighbours(_Classifier):
    def __init__(self, training: BgeTraining, *, weighted: bool) -> None:
        super().__init__()
        self._training = training
        self._weighted = weighted

    def _classify(self, message: str) -> str:
        vector = self._training.encoder.encode([message])[0]
        similarities = self._training.vectors @ vector
        nearest = np.argsort(-similarities, kind="stable")[:5]
        votes: dict[str, float] = {}
        for index in nearest:
            label = self._training.labels[index]
            weight = max(0.0, float(similarities[index])) if self._weighted else 1.0
            votes[label] = votes.get(label, 0.0) + weight
        # Insertion order breaks ties in favour of the nearest neighbour.
        return max(votes, key=votes.__getitem__)


class _LinearSVM(_Classifier):
    def __init__(self, training: BgeTraining) -> None:
        super().__init__()
        self._encoder = training.encoder
        self._head = LinearSVC(dual="auto", random_state=42)
        self._head.fit(training.vectors, training.labels)

    def _classify(self, message: str) -> str:
        vector = self._encoder.encode([message])
        return str(self._head.predict(vector)[0])


class VotingEnsemble(_Classifier):
    """Combine the three supervised classifiers by majority vote."""

    def __init__(self, dataset: Path) -> None:
        super().__init__()
        self._bge = create_classifier("bge-small-embedding", dataset)
        self._modernbert = create_classifier("modernbert-base", dataset)
        self._minilm = create_classifier("minilm-embedding", dataset)

    def _classify(self, message: str) -> str:
        # Counter keeps the first vote (BGE) when all three labels differ.
        models = (self._bge, self._modernbert, self._minilm)
        votes = Counter(model(message=message).classification for model in models)
        return votes.most_common(1)[0][0]


class _ModernBert(_Classifier):
    def __init__(self, path: Path, dataset: Path, labels: list[str]) -> None:
        super().__init__()
        self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        saved = _TRAINED / "modernbert-base-banking77"
        if (saved / "model.safetensors").is_file():
            self._model = _load_modernbert(saved)
        else:
            torch.manual_seed(42)
            self._model = _load_modernbert(
                path,
                id2label=dict(enumerate(labels)),
                label2id={label: i for i, label in enumerate(labels)},
            )
            self._train(dataset)
            self._model.save_pretrained(saved)
        self._model.eval()

    def _train(self, dataset: Path) -> None:
        training = load_training_examples(dataset)
        rng = Random(42)
        self._model.train()
        optimizer = torch.optim.AdamW(self._model.parameters(), lr=2e-5, foreach=False)
        batch_size = 8
        for epoch in range(_EPOCHS):
            rng.shuffle(training)
            for start in range(0, len(training), batch_size):
                if start % 400 == 0:
                    print(f"Epoch {epoch + 1}/{_EPOCHS}: {start:,} / {len(training):,}")
                rows = training[start : start + batch_size]
                inputs = _tokenize(self._tokenizer, [r.message for r in rows])
                targets = [self._model.config.label2id[r.classification] for r in rows]
                optimizer.zero_grad(set_to_none=True)
                loss = self._model(**inputs, labels=torch.tensor(targets)).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()

    def _classify(self, message: str) -> str:
        inputs = _tokenize(self._tokenizer, [message])
        index = self._model(**inputs).logits.argmax().item()
        return self._model.config.id2label[index]


def create_bge_classifier(name: str, training: BgeTraining) -> dspy.Module:
    """Build a classifier using the shared training partition."""
    if name in ("bge-9-centroids", "bge-77-centroids"):
        return _Centroids(training, by_intent=name == "bge-77-centroids")
    if name in ("bge-knn", "bge-weighted-knn"):
        return _Neighbours(training, weighted=name == "bge-weighted-knn")
    if name == "bge-linear-svm":
        return _LinearSVM(training)
    raise ValueError(f"Unknown BGE experiment: {name}")


def create_classifier(
    name: str, dataset: Path, *, use_descriptions: bool = False
) -> dspy.Module:
    """Load one local CPU classifier, training it on first use if required."""
    path = _SNAPSHOTS[name]
    with (dataset / "banking77.json").open(encoding="utf-8") as file:
        classes = json.load(file)["classifications"]
    if name in ("gliclass-small", "minilm-nli", "deberta-xsmall"):
        candidates = {}
        for label, details in classes.items():
            text = (
                details["description"].strip()
                if use_descriptions
                else label.replace("_", " ")
            )
            if not text or text in candidates.values():
                raise ValueError(f"Missing or duplicate candidate text for {label}.")
            candidates[label] = text
        if name == "gliclass-small":
            return _GLiClass(path, candidates)
        return _NLI(path, candidates)
    if name in ("minilm-embedding", "bge-small-embedding"):
        return _Embedding(name, path, dataset)
    return _ModernBert(path, dataset, list(classes))


def _tokenize(tokenizer: Any, messages: list[str]) -> Any:
    return tokenizer(
        messages,
        padding=True,
        truncation=True,
        max_length=_MAX_LENGTH,
        return_tensors="pt",
    )


def _load_modernbert(path: Path, **kwargs: Any) -> Any:
    return AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
        reference_compile=False,
        attn_implementation="eager",
        **kwargs,
    )
