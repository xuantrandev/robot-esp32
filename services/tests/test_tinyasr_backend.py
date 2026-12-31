"""Adapter boundaries without model downloads."""
import ctypes as C
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tinyasr_backend import TinyASR


def test_resampling_padding_punctuation_and_cleanup(tmp_path):
    path = tmp_path / 'stereo.wav'
    sf.write(path, np.ones((8000, 2), dtype=np.float32) * .1, 8000)
    audio, freed = [], []
    finished = False
    emitted = False
    def finish(handle):
        nonlocal finished
        finished = True
    def next_words(handle):
        nonlocal emitted
        if finished and not emitted:
            emitted = True
            return json.dumps([{'text': 'Hello'}, {'text': ',', 'join': True}, {'text': 'world!'}]).encode()
        return None
    def push(handle, ptr, size):
        audio.extend(np.ctypeslib.as_array(C.cast(ptr, C.POINTER(C.c_float)), shape=(size,)).copy())
    model = TinyASR.__new__(TinyASR)
    model.models, model.beam = {'en': 1}, 4
    model.lib = SimpleNamespace(tinyasr_file_new=lambda *args: 2, tinyasr_file_push=push,
                               tinyasr_file_next=next_words, tinyasr_file_finish=finish,
                               tinyasr_file_free=freed.append)
    assert model.decode(path, 'en') == 'Hello, world!'
    assert len(audio) == 32000
    assert not np.any(audio[:8000]) and not np.any(audio[-8000:])
    assert freed == [2]


def test_nonfinite_audio_rejected(tmp_path):
    path = tmp_path / 'bad.wav'
    sf.write(path, np.array([float('nan')], dtype=np.float32), 16000, subtype='FLOAT')
    with pytest.raises(ValueError, match='Non-finite'):
        TinyASR.__new__(TinyASR).decode(path)
