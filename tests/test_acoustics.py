import numpy as np
import pytest

from wastevoice import acoustics


@pytest.mark.parametrize("rt60", [0.3, 0.6, 1.0])
def test_rt60_recovers_known_value(rt60):
    ir = acoustics.synthetic_ir(rt60, sr=16000, seconds=rt60 * 2)
    res = acoustics.analyze_ir(ir, 16000)
    assert res.rt60_t20 == pytest.approx(rt60, rel=0.2)
    assert res.rt60_t30 == pytest.approx(rt60, rel=0.2)


def test_more_absorption_gives_shorter_rt60():
    dry = acoustics.analyze_ir(acoustics.synthetic_ir(0.25), 16000).rt60_t20
    live = acoustics.analyze_ir(acoustics.synthetic_ir(0.9), 16000).rt60_t20
    assert dry < live


def test_octave_bands_run():
    ir = acoustics.synthetic_ir(0.6, sr=16000, seconds=1.5)
    bands = acoustics.octave_band_rt60(ir, 16000)
    assert 1000 in bands and 4000 in bands
