import numpy as np

from wastevoice.metrics import word_errors
from wastevoice.stats import compare_to_baseline, paired_bootstrap


def test_word_errors():
    assert word_errors("saya makan nasi", "saya makan roti") == (1, 3)
    assert word_errors("saya makan nasi", "") == (3, 3)
    assert word_errors("", "apa saja") is None


def _rows(n, base_err_rate, cond_err_rate, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        ref = f"kalimat nomor {i} dalam daftar uji"
        words = ref.split()
        for cond, rate in (("baseline", base_err_rate), ("coir", cond_err_rate)):
            hyp = [w if rng.random() > rate else "xx" for w in words]
            rows.append({"condition": cond, "language": "id", "speaker": "s1",
                         "reference": ref, "hypothesis": " ".join(hyp)})
    return rows


def test_clear_improvement_is_significant():
    res = compare_to_baseline(_rows(60, 0.5, 0.1), n_boot=2000)
    assert len(res) == 1
    r = res[0]
    assert r["n_pairs"] == 60 and r["delta"] < -0.2 and r["ci_excludes_zero"]


def test_no_effect_is_not_significant():
    res = compare_to_baseline(_rows(60, 0.3, 0.3, seed=1), n_boot=2000)
    assert not res[0]["ci_excludes_zero"]


def test_small_sample_is_flagged():
    res = compare_to_baseline(_rows(5, 0.5, 0.1), n_boot=500)
    assert "anecdotal" in res[0]["note"]


def test_bootstrap_identical_is_zero():
    out = paired_bootstrap([1, 2, 0], [1, 2, 0], [5, 5, 5], n_boot=500)
    assert out["delta"] == 0 and out["ci_low"] <= 0 <= out["ci_high"]
