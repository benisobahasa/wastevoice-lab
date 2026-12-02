"""Text normalization and error-rate metrics."""
from __future__ import annotations

import re
import unicodedata
from typing import Sequence

import jiwer


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace.

    Keeps letters/digits of any script. Use the SAME normalization for every
    condition and language, and report it in your paper/proposal.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _prep(refs: Sequence[str], hyps: Sequence[str]):
    pairs = [(normalize_text(r), normalize_text(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]  # references must be non-empty
    return [r for r, _ in pairs], [h for _, h in pairs]


def corpus_wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    r, h = _prep(refs, hyps)
    return float(jiwer.wer(r, h)) if r else float("nan")


def corpus_cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    r, h = _prep(refs, hyps)
    return float(jiwer.cer(r, h)) if r else float("nan")


def word_errors(ref: str, hyp: str):
    """Return (errors, n_reference_words) for one utterance, or None if the reference is empty.

    errors = substitutions + deletions + insertions (after normalization).
    """
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return None
    out = jiwer.process_words(r, h)
    errors = out.substitutions + out.deletions + out.insertions
    return int(errors), int(out.substitutions + out.deletions + out.hits)
