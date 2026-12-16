import logging
import threading
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.config import MODELS_DIR

logger = logging.getLogger(__name__)

LABELS = ["O", "B-SKILL", "I-SKILL"]
MODEL_DIR = MODELS_DIR / "skill_ner"


def encode_with_labels(tokenizer, text: str, spans: list[list[int]], max_length: int = 128) -> dict:
    encoded = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=max_length)
    labels = []
    for start, end in encoded["offset_mapping"]:
        if start == end:
            labels.append(-100)
            continue
        label = 0
        for span_start, span_end in spans:
            if start >= span_start and end <= span_end:
                label = 1 if start == span_start else 2
                break
        labels.append(label)
    return {"input_ids": encoded["input_ids"], "labels": labels}


def decode_spans(label_ids, offsets: list[list[int]], confidences) -> list[tuple[tuple[int, int], float]]:
    spans: list[tuple[tuple[int, int], float]] = []
    current: list | None = None
    for label, (start, end), confidence in zip(label_ids, offsets, confidences):
        if start == end:
            continue
        if label == 1 or (label == 2 and current is None):
            if current:
                spans.append(((current[0], current[1]), float(np.mean(current[2]))))
            current = [start, end, [confidence]]
        elif label == 2 and current is not None:
            current[1] = end
            current[2].append(confidence)
        elif current is not None:
            spans.append(((current[0], current[1]), float(np.mean(current[2]))))
            current = None
    if current:
        spans.append(((current[0], current[1]), float(np.mean(current[2]))))
    return spans


@dataclass
class SkillSpan:
    text: str
    start: int
    end: int
    confidence: float


class SkillNER:
    def __init__(self, model_dir=MODEL_DIR):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir)
        self.model.eval()
        self._lock = threading.Lock()

    def predict(self, texts: list[str], min_confidence: float = 0.6, batch_size: int = 32) -> list[list[SkillSpan]]:
        results: list[list[SkillSpan]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = self.tokenizer(batch, return_offsets_mapping=True, truncation=True, max_length=128, padding=True, return_tensors="pt")
            offsets = encoded.pop("offset_mapping").tolist()
            with self._lock, self._torch.no_grad():
                probabilities = self.model(**encoded).logits.softmax(-1).numpy()
            for row, text in enumerate(batch):
                labels = probabilities[row].argmax(-1)
                confidences = probabilities[row].max(-1)
                spans = [
                    SkillSpan(text[s:e], s, e, round(c, 4))
                    for (s, e), c in decode_spans(labels, offsets[row], confidences)
                    if c >= min_confidence and text[s:e].strip()
                ]
                results.append(spans)
        return results


@lru_cache(maxsize=1)
def get_skill_ner() -> SkillNER | None:
    if not (MODEL_DIR / "config.json").exists():
        logger.info("Skill NER model not found at %s; model-discovered skills are disabled.", MODEL_DIR)
        return None
    try:
        return SkillNER()
    except Exception as exc:
        logger.warning("Skill NER model could not be loaded: %s", type(exc).__name__)
        return None
