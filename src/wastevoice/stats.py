"""Paired statistics for comparing a treated condition against the baseline.

Utterances are paired by (language, speaker, normalized reference text), i.e.
the same speaker saying the same sentence in both conditions. Pairing removes
sentence difficulty from the comparison, which is what makes small pilots usable.

Method: paired bootstrap over utterance pairs. Each resample draws pairs with
replacement and recomputes delta = WER(condition) - WER(baseline). Negative
delta means the condition improved accuracy. The p-value is the usual
two-sided bootstrap approximation; treat it as indicative, and prefer the CI.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np

from .metrics import normalize_text, word_errors

MIN_PAIRS_WARNING = 20


def paired_bootstrap(errors_base, errors_cond, words, n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    eb, ec, w = (np.asarray(x, dtype=np.float64) for x in (errors_base, errors_cond, words))
    n = len(w)
    if n == 0 or w.sum() == 0:
        return {k: float("nan") for k in ("wer_base", "wer_cond", "delta", "ci_low", "ci_high", "p_value")}
    d = ec - eb
    observed = d.sum() / w.sum()
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    chunk = max(1, 2_000_000 // n)
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(m, n))
        deltas[start:start + m] = d[idx].sum(axis=1) / w[idx].sum(axis=1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))
    return {
        "wer_base": float(eb.sum() / w.sum()), "wer_cond": float(ec.sum() / w.sum()),
        "delta": float(observed), "ci_low": float(lo), "ci_high": float(hi),
        "p_value": float(max(min(p, 1.0), 1.0 / n_boot)),
    }


def _index(rows: Sequence[Dict[str, str]]):
    """(language, condition) -> {pair_key: (errors, n_words)}; repeated takes get a counter."""
    table = defaultdict(dict)
    seen = defaultdict(int)
    for r in rows:
        res = word_errors(r["reference"], r.get("hypothesis", ""))
        if res is None:
            continue
        base_key = (r.get("language", ""), r.get("speaker", ""), normalize_text(r["reference"]))
        occ_key = (r["condition"],) + base_key
        key = base_key + (seen[occ_key],)
        seen[occ_key] += 1
        table[(r.get("language", ""), r["condition"])][key] = res
    return table


def compare_to_baseline(rows: Sequence[Dict[str, str]], baseline: str = "baseline",
                        n_boot: int = 10000, seed: int = 0) -> List[Dict]:
    """One result row per (language, condition) versus the baseline of the same language."""
    table = _index(rows)
    results = []
    for (lang, cond), items in sorted(table.items()):
        if cond == baseline:
            continue
        base = table.get((lang, baseline))
        if not base:
            continue
        keys = sorted(set(items) & set(base))
        if not keys:
            continue
        eb = [base[k][0] for k in keys]
        ec = [items[k][0] for k in keys]
        words = [base[k][1] for k in keys]
        stat = paired_bootstrap(eb, ec, words, n_boot=n_boot, seed=seed)
        results.append({
            "condition": cond, "language": lang, "n_pairs": len(keys),
            **{k: round(v, 4) for k, v in stat.items()},
            "ci_excludes_zero": bool(stat["ci_low"] > 0 or stat["ci_high"] < 0),
            "note": f"fewer than {MIN_PAIRS_WARNING} pairs: treat as anecdotal" if len(keys) < MIN_PAIRS_WARNING else "",
        })
    return results


COMPARISON_FIELDS = ["condition", "language", "n_pairs", "wer_base", "wer_cond", "delta",
                     "ci_low", "ci_high", "p_value", "ci_excludes_zero", "note"]
