# Customer Message Classifier

How accurately and quickly can a laptop sort customer messages into nine banking
categories? This project uses [DSPy](https://dspy.ai/) to compare traditional
machine learning, small local classifiers, and generative language models
running locally or through an online API.

## Highlights

**BGE Small with five nearest neighbours (KNN) offered the best combination of
accuracy and speed.** It correctly classified 179 of 180 messages on each of
two separate test sets, running entirely on a laptop CPU.

The first 180-message test set included all five classifiers below.

| Classifier | Accuracy | Approx. time per message |
|---|---:|---:|
| BGE Small + KNN | 99.44% | 100 ms |
| Gemma 4 12B | 97.78% | 28.6 s |
| BGE Small + logistic regression | 97.22% | 73 ms |
| GPT-4o | 96.11% | 1.6 s |
| All-MiniLM-L6-v2 + logistic regression | 93.89% | 38 ms |

MiniLM was the fastest. Gemma 4 12B was the most accurate generative model.
GPT-4o timings include network latency.

**Scope.** Both test sets came from BANKING77. These results cover one
classification task on one dataset and should not be treated as a general
ranking of classifiers.

## Setup

From the repository root, use PowerShell and Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

For a BGE-only run, enable just `_EVALUATE_BGE_KNN` in
[evaluate.py](src/customer_message_classifier/evaluate.py).
Use the Hugging Face CLI to download the model, then run the evaluation.

```powershell
$revision = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
$destination = "C:\Git\__Models\BAAI\bge-small-en-v1.5\$revision"
$files = "model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"
.\.venv\Scripts\hf.exe download BAAI/bge-small-en-v1.5 @files --revision $revision --local-dir $destination
.\.venv\Scripts\python.exe -m customer_message_classifier.evaluate
```

## Dataset attribution

[PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets#banking) released
[BANKING77](https://huggingface.co/datasets/PolyAI/banking77) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project grouped
77 intents into nine categories, added descriptions, and created two reviewed
JSON test sets with optional alternative labels. The adapted data retains the
same licence.

Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson, and Ivan Vulić
(2020). [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/).
2nd Workshop on Natural Language Processing for Conversational AI, pp. 38–45.
