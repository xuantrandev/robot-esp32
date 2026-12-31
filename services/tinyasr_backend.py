"""TinyASR API v10 bindings. Source/models pinned by the deployment manifest."""
import ctypes as C
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd


class TinyASR:
    def __init__(self, root, threads=2, beam=4):
        self.lib = C.CDLL(os.environ.get('TINYASR_LIBRARY', '/opt/r1/libtinyasr.so'))
        p, s, z, u = C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint32
        signatures = {
            'tinyasr_version': ([], u),
            'tinyasr_load_file': ([s, s, p, z], p),
            'tinyasr_free': ([p], None),
            'tinyasr_set_threads': ([p, u], None),
            'tinyasr_lang_count': ([p], u), 'tinyasr_lang': ([p, u], s),
            'tinyasr_file_new': ([p, s, u, p, z], p),
            'tinyasr_file_push': ([p, p, z], None),
            'tinyasr_file_finish': ([p], None),
            'tinyasr_file_next': ([p], s), 'tinyasr_file_free': ([p], None),
            'tinylid_load': ([p, z], p), 'tinylid_free': ([p], None),
            'tinylid_set_threads': ([p, u], None),
            'tinylid_set_vad': ([p, p, z], C.c_int),
            'tinylid_detect': ([p, p, z, s, p, z, p], C.c_int),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, result
        if self.lib.tinyasr_version() != 10:
            raise RuntimeError('TinyASR API v10 required')
        self.models, self.lid, self.beam = {}, None, beam
        root = Path(root)
        err = C.create_string_buffer(1024)
        try:
            for lang, filename in [('vi', 'vi.tzf'), ('en', 'en-ru-uk.tzf')]:
                model = self.lib.tinyasr_load_file(os.fsencode(root / filename), os.fsencode(root / 'silero_vad.onnx'), err, len(err))
                if not model:
                    raise RuntimeError(err.value.decode())
                self.models[lang] = model
                codes = [self.lib.tinyasr_lang(model, i).decode() for i in range(self.lib.tinyasr_lang_count(model))]
                if lang not in codes:
                    raise RuntimeError('Required language missing: ' + lang)
                self.lib.tinyasr_set_threads(model, threads)
            raw = (root / 'tinylid.bin').read_bytes()
            self.lid = self.lib.tinylid_load(raw, len(raw))
            if not self.lid:
                raise RuntimeError('Invalid language detection model')
            self.lib.tinylid_set_threads(self.lid, threads)
            vad = (root / 'silero_vad.onnx').read_bytes()
            if self.lib.tinylid_set_vad(self.lid, vad, len(vad)) != 0:
                raise RuntimeError('Invalid language detection VAD')
        except Exception:
            self.close()
            raise

    def close(self):
        for model in self.models.values():
            self.lib.tinyasr_free(model)
        self.models.clear()
        if self.lid:
            self.lib.tinylid_free(self.lid)
            self.lid = None

    def decode(self, path, language='auto'):
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        audio = audio.mean(axis=1)
        if rate != 16000:
            divisor = gcd(rate, 16000)
            audio = resample_poly(audio, 16000 // divisor, rate // divisor)
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if not np.isfinite(audio).all():
            raise ValueError('Non-finite audio')
        if not audio.size:
            return ''
        # Give the native VAD pre-roll for clips beginning immediately with speech.
        audio = np.pad(audio, (8000, 8000))
        if language == 'auto':
            lang, probability = C.create_string_buffer(32), C.c_float()
            status = self.lib.tinylid_detect(self.lid, audio.ctypes.data, audio.size, b'en,vi', lang, len(lang), C.byref(probability))
            if status == 0:
                return ''
            if status != 1:
                raise RuntimeError('Language detection failed')
            language = lang.value.decode()
        if language not in self.models:
            raise ValueError('Unsupported language')
        err = C.create_string_buffer(1024)
        handle = self.lib.tinyasr_file_new(self.models[language], language.encode(), self.beam, err, len(err))
        if not handle:
            raise RuntimeError(err.value.decode())
        words = []
        def drain():
            while True:
                raw = self.lib.tinyasr_file_next(handle)
                if raw is None:
                    break
                words.extend(json.loads(raw))
        try:
            for start in range(0, audio.size, 16000):
                chunk = audio[start:start + 16000]
                self.lib.tinyasr_file_push(handle, chunk.ctypes.data, chunk.size)
                drain()
            self.lib.tinyasr_file_finish(handle)
            drain()
        finally:
            self.lib.tinyasr_file_free(handle)
        return ''.join(('' if i == 0 or w.get('join') else ' ') + w['text'] for i, w in enumerate(words)).strip()
