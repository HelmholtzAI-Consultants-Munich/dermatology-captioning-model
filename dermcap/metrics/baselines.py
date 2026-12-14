from __future__ import annotations

import re
from typing import Callable, Dict, List, Sequence

from ..tagging import strip_tags

_SMOOTH = None
_ROUGE = None


def plain(caption: str) -> str:
    return re.sub(r"\s+", " ", strip_tags(caption).strip())


def bleu1(prediction: str, reference: str) -> float:
    global _SMOOTH
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    if _SMOOTH is None:
        _SMOOTH = SmoothingFunction().method1
    pred = plain(prediction).split()
    ref = plain(reference).split()
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    return float(sentence_bleu([ref], pred, weights=(1.0, 0.0, 0.0, 0.0),
                               smoothing_function=_SMOOTH))


def rouge1(prediction: str, reference: str) -> float:
    global _ROUGE
    from rouge_score import rouge_scorer

    if _ROUGE is None:
        _ROUGE = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    pred, ref = plain(prediction), plain(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    return float(_ROUGE.score(ref, pred)["rouge1"].fmeasure)


def edit_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1,
                               current[j - 1] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def levenshtein(prediction: str, reference: str) -> float:
    pred, ref = plain(prediction), plain(reference)
    longest = max(len(pred), len(ref))
    if longest == 0 or pred == ref:
        return 1.0
    return 1.0 - edit_distance(pred, ref) / longest


BERTSCORE_MODELS: Dict[str, Dict[str, object]] = {
    "deberta": {"model_type": "microsoft/deberta-large-mnli"},
    "biomedbert": {
        "model_type": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "num_layers": 9,
    },
}


def bertscore(predictions: Sequence[str], references: Sequence[str],
              variant: str = "deberta", batch_size: int = 32) -> List[float]:
    from bert_score import BERTScorer

    if variant not in BERTSCORE_MODELS:
        raise KeyError("unknown BERTScore variant: %s" % variant)
    scorer = BERTScorer(lang="en", idf=False, batch_size=batch_size,
                        **BERTSCORE_MODELS[variant])
    _, _, f1 = scorer.score([plain(p) for p in predictions],
                            [plain(r) for r in references])
    return [float(v) for v in f1]


PAIRWISE: Dict[str, Callable[[str, str], float]] = {
    "bleu1": bleu1,
    "rouge1": rouge1,
    "levenshtein": levenshtein,
}


def score_batch(predictions: Sequence[str], references: Sequence[str],
                name: str) -> List[float]:
    if name in PAIRWISE:
        fn = PAIRWISE[name]
        return [fn(p, r) for p, r in zip(predictions, references)]
    if name.startswith("bertscore_"):
        return bertscore(predictions, references, variant=name.split("_", 1)[1])
    raise KeyError("unknown baseline: %s" % name)
