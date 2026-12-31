"""Actual native frontend parity and PCM chunk/reset regression checks."""
import numpy as np
from pymicro_features import MicroFrontend
from custom_train import Native, NATIVE, MODEL
import pytest


@pytest.mark.skipif(not NATIVE.exists(), reason="Build the native host runtime first")
def test_frontend_matches_training_library_with_arbitrary_chunk_boundaries():
    rng = np.random.default_rng(17)
    audio = rng.integers(-16000, 16000, size=16000, dtype=np.int16)
    frontend = MicroFrontend()
    expected = []
    for i in range(0, len(audio), 160):
        result = frontend.process_samples(audio[i:i + 160].tobytes())
        expected.extend(result.features)
    native = Native(None)
    try:
        actual = native.process(audio)
        np.testing.assert_array_equal(actual, np.asarray(expected, dtype=np.float32))
        native.reset()
        chunks = []
        offset = 0
        while offset < len(audio):
            size = int(rng.integers(1, 973))
            chunks.append(native.process(audio[offset:offset + size]))
            offset += size
        np.testing.assert_array_equal(np.concatenate(chunks), actual)
        native.reset()
        np.testing.assert_array_equal(native.process(audio), actual)
    finally:
        native.close()


def test_streaming_decision_requires_sustained_probability_and_cooldown():
    from custom_train import detections
    assert detections([0.] * 40 + [1.] + [0.] * 10, .9, 3) == 0
    assert detections([0.] * 40 + [1.] * 4, .9, 3) == 1
    assert detections([1.] * 30, .9, 3) == 0
    assert detections([0.] * 40 + [1.] * 80, .9, 3) == 2


def test_positive_trial_cannot_pass_by_firing_during_preroll_or_after_the_trial():
    from custom_train import true_positive
    assert not true_positive({"scores": [1.] * 40 + [0.] * 120, "seconds": 1}, .9, 3)
    assert true_positive({"scores": [0.] * 70 + [1.] * 4, "seconds": 1}, .9, 3)
    assert not true_positive({"scores": [0.] * 200 + [1.] * 4, "seconds": 1}, .9, 3)


def test_continuous_negative_augmentation_does_not_force_a_silent_ending():
    from custom_train import augment
    audio = np.full(96000, .25, dtype=np.float32)
    output = augment(audio, np.random.default_rng(123), None, positive=False)
    assert output.shape == (51200,)
    assert np.sqrt(np.mean(output[-800:] ** 2)) > .01


def test_isolated_negative_fragments_cannot_be_spliced_into_a_positive():
    from custom_train import evaluation_sources
    sources = {"positive": ["positive.wav"], "negative": [
        "/data/synthetic/oh_ke.wav", "/data/synthetic/cu_ben.wav", "/data/speech/real.wav", "/app/stop.wav"],
        "chime": ["/app/stop.wav"]}
    groups = evaluation_sources(sources)
    assert groups["negative"] == ["/data/speech/real.wav"]
    assert groups["near_miss"] == ["/data/synthetic/oh_ke.wav", "/data/synthetic/cu_ben.wav"]
    assert groups["chime"] == ["/app/stop.wav"]


def test_held_out_acceptance_limits_are_not_rounded_or_replaced_by_training_metrics():
    from custom_train import passes_acceptance
    limits = dict(recall=.95, negative_hours=4., false_wakes_per_hour=.5, chime_false_wakes=0)
    assert passes_acceptance(limits)
    for key, value in (("recall", .949), ("negative_hours", 3.999),
                       ("false_wakes_per_hour", .501), ("chime_false_wakes", 1)):
        assert not passes_acceptance(dict(limits, **{key: value}))


@pytest.mark.skipif(not (MODEL / "wake.tflite").exists(), reason="Train the actual custom model first")
def test_actual_model_preserves_scores_across_chunking_and_reset():
    rng = np.random.default_rng(31)
    audio = rng.integers(-24000, 24000, 64000, dtype=np.int16)
    native = Native(MODEL / "wake.tflite")
    try:
        expected = native.process(audio)
        native.reset()
        outputs = []
        for offset in range(0, len(audio), 960):
            outputs.append(native.process(audio[offset:offset + 960]))
        np.testing.assert_array_equal(np.concatenate(outputs), expected)
        native.reset()
        np.testing.assert_array_equal(native.process(audio), expected)
    finally:
        native.close()
