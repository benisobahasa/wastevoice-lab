"""Run a condition-comparison experiment from two CSV manifests.

conditions.csv : condition, material, thickness_cm, rir_path   (rir_path optional)
utterances.csv : audio_path, condition, language, speaker, reference

Relative paths are resolved from the CSV's own folder.
Outputs (in out_dir): acoustics.csv, utterances_results.csv, summary.csv, comparisons.csv
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from typing import Dict, List, Optional

from . import acoustics
from .asr import Transcriber
from .metrics import corpus_cer, corpus_wer
from .stats import COMPARISON_FIELDS, compare_to_baseline


def _read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def _write_csv(path: str, rows: List[Dict], fields: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _fmt(x: Optional[float], nd: int = 4):
    return "" if x is None or x != x else round(x, nd)


def run(
    conditions_csv: str,
    utterances_csv: str,
    transcriber: Transcriber,
    out_dir: str = "results",
    baseline: str = "baseline",
    n_boot: int = 10000,
    seed: int = 0,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    cdir = os.path.dirname(os.path.abspath(conditions_csv))
    udir = os.path.dirname(os.path.abspath(utterances_csv))
    conditions = {r["condition"]: r for r in _read_csv(conditions_csv)}

    # 1) acoustics per condition
    acoustic_rows = []
    for name, c in conditions.items():
        row = {"condition": name, "material": c.get("material", ""), "thickness_cm": c.get("thickness_cm", "")}
        if c.get("rir_path"):
            res = acoustics.analyze_file(os.path.join(cdir, c["rir_path"]))
            row.update(rt60_t20=_fmt(res.rt60_t20), rt60_t30=_fmt(res.rt60_t30),
                       drr_db=_fmt(res.drr_db, 2), dynamic_range_db=_fmt(res.dynamic_range_db, 1))
        acoustic_rows.append(row)
    _write_csv(os.path.join(out_dir, "acoustics.csv"), acoustic_rows,
               ["condition", "material", "thickness_cm", "rt60_t20", "rt60_t30", "drr_db", "dynamic_range_db"])

    # 2) transcribe every utterance
    utt_rows = []
    groups = defaultdict(lambda: ([], []))
    for u in _read_csv(utterances_csv):
        hyp = transcriber(os.path.join(udir, u["audio_path"]), u.get("language") or None)
        utt_rows.append({**u, "hypothesis": hyp, "wer": _fmt(corpus_wer([u["reference"]], [hyp]))})
        refs, hyps = groups[(u["condition"], u.get("language", ""))]
        refs.append(u["reference"])
        hyps.append(hyp)
    _write_csv(os.path.join(out_dir, "utterances_results.csv"), utt_rows,
               ["audio_path", "condition", "language", "speaker", "reference", "hypothesis", "wer"])

    # 3) summary per (condition, language) + delta vs. baseline
    by_key = {k: (corpus_wer(*v), corpus_cer(*v), len(v[0])) for k, v in groups.items()}
    ac = {r["condition"]: r for r in acoustic_rows}
    summary = []
    for (cond, lang), (wer, cer, n) in sorted(by_key.items()):
        base = by_key.get((baseline, lang))
        summary.append({
            "condition": cond, "language": lang, "n_utterances": n,
            "wer": _fmt(wer), "cer": _fmt(cer),
            "delta_wer_vs_baseline": _fmt(wer - base[0]) if base and cond != baseline else "",
            "rt60_t20": ac.get(cond, {}).get("rt60_t20", ""), "drr_db": ac.get(cond, {}).get("drr_db", ""),
            "material": ac.get(cond, {}).get("material", ""),
            "thickness_cm": ac.get(cond, {}).get("thickness_cm", ""),
        })
    _write_csv(os.path.join(out_dir, "comparisons.csv"),
               compare_to_baseline(utt_rows, baseline, n_boot, seed), COMPARISON_FIELDS)
    path = os.path.join(out_dir, "summary.csv")
    _write_csv(path, summary, ["condition", "language", "n_utterances", "wer", "cer",
                               "delta_wer_vs_baseline", "rt60_t20", "drr_db", "material", "thickness_cm"])
    return path
