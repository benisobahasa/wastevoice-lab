import math

from wastevoice.metrics import corpus_cer, corpus_wer, normalize_text


def test_normalize():
    assert normalize_text("  Halo,   Dunia! ") == "halo dunia"


def test_wer_perfect_and_one_error():
    assert corpus_wer(["saya makan nasi"], ["Saya makan nasi."]) == 0.0
    assert math.isclose(corpus_wer(["saya makan nasi"], ["saya makan roti"]), 1 / 3)


def test_cer_nonzero_on_typo():
    assert corpus_cer(["makan"], ["makam"]) > 0
