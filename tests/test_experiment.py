import csv

import numpy as np
import soundfile as sf

from wastevoice import acoustics
from wastevoice.experiment import run


def test_run_end_to_end_with_fake_asr(tmp_path):
    sr = 16000
    for name, rt in [("base", 0.9), ("coir", 0.4)]:
        sf.write(tmp_path / f"{name}_ir.wav", acoustics.synthetic_ir(rt, sr, seconds=1.5), sr)
        sf.write(tmp_path / f"{name}_utt.wav", np.zeros(sr), sr)

    (tmp_path / "conditions.csv").write_text(
        "condition,material,thickness_cm,rir_path\n"
        "baseline,none,0,base_ir.wav\n"
        "coir,coconut fiber,3,coir_ir.wav\n"
    )
    (tmp_path / "utterances.csv").write_text(
        "audio_path,condition,language,speaker,reference\n"
        "base_utt.wav,baseline,id,s1,saya makan nasi goreng\n"
        "coir_utt.wav,coir,id,s1,saya makan nasi goreng\n"
    )

    def fake_asr(path, lang):  # baseline makes 1 error, treated makes none
        return "saya makan nasi" if "base" in path else "saya makan nasi goreng"

    out = run(str(tmp_path / "conditions.csv"), str(tmp_path / "utterances.csv"), fake_asr, str(tmp_path / "out"))
    rows = {r["condition"]: r for r in csv.DictReader(open(out, encoding="utf-8"))}
    assert float(rows["baseline"]["wer"]) == 0.25
    assert float(rows["coir"]["wer"]) == 0.0
    assert float(rows["coir"]["delta_wer_vs_baseline"]) == -0.25
    assert float(rows["coir"]["rt60_t20"]) < float(rows["baseline"]["rt60_t20"])
    assert (tmp_path / "out" / "comparisons.csv").exists()
