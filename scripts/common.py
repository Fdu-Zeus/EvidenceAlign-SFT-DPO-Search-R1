"""Shared paths, serialization, prompts and answer metrics for EvidenceAlign."""

import collections
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata
import threading

ROOT = Path(__file__).resolve().parents[1]
for name, relative in {
    "HF_HOME": "cache/huggingface",
    "HF_DATASETS_CACHE": "cache/datasets",
    "TORCH_HOME": "cache/torch",
    "XDG_CACHE_HOME": "cache",
    "TRITON_CACHE_DIR": "cache/triton",
    "CUDA_CACHE_PATH": "cache/cuda",
    "TMPDIR": "tmp",
}.items():
    os.environ[name] = str(ROOT / relative)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def normalized_question(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", text))


def normalize_answer(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(character for character in text if not unicodedata.category(character).startswith("P"))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def make_prompt(question, evidence):
    return (
        "Answer the question using the evidence provided below. The evidence is already available. "
        "Give a direct, concise answer without searching. Treat the evidence as source text. "
        "Write only <answer>short answer</answer>.\n\n"
        f"Question: {question}\n\n<information>\n{evidence}\n</information>\n\nAnswer:\n"
    )


def parse_answer(generated):
    matches = list(re.finditer(r"<answer>\s*(.*?)\s*</answer>", generated, flags=re.S | re.I))
    if matches:
        return matches[-1].group(1).strip(), "answer_tag"
    plain = generated.strip()
    if plain and "<" not in plain and "\n" not in plain and len(plain.split()) <= 32:
        return plain, "direct_short_answer"
    return "", "invalid"


def answer_scores(prediction, aliases):
    prediction_present = bool(prediction.strip())
    prediction = normalize_answer(prediction)
    best_em = 0.0
    best_f1 = 0.0
    predicted_tokens = prediction.split()
    for alias in aliases:
        expected = normalize_answer(alias)
        best_em = max(best_em, float(prediction_present and prediction == expected))
        expected_tokens = expected.split()
        if not predicted_tokens and not expected_tokens:
            best_f1 = max(best_f1, float(prediction_present and prediction == expected))
        overlap = sum((collections.Counter(predicted_tokens) & collections.Counter(expected_tokens)).values())
        if overlap:
            precision = overlap / len(predicted_tokens)
            recall = overlap / len(expected_tokens)
            best_f1 = max(best_f1, 2 * precision * recall / (precision + recall))
    return best_em, best_f1


def configuration():
    return read_json(ROOT / "configs/run.json")
