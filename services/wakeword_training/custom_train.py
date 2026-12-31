"""CPU training, strict streaming evaluation and packaging for the R1 custom wake.

Uses microWakeWord's MixedNet trainer/exporter and the SAME native frontend and
TFLM runtime on host and Android. No clip-maximum shortcut is used for acceptance.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly
from custom_data import DATA, HOME, ROOT, mono16, write_json

# Use the pinned checkout directly. tensorflow-cpu provides the tensorflow
# module; installing upstream's distribution would also request the full
# tensorflow distribution as a second provider of those same files.
VENDOR = HOME / "vendor/microWakeWord"
sys.path.insert(0, str(VENDOR))
os.environ["PYTHONPATH"] = str(VENDOR) + os.pathsep + os.environ.get("PYTHONPATH", "")

sys.path.insert(0, str(ROOT / "setup"))
from custom_wake_config import read_phrase, validate_assets

NATIVE = Path.home() / ".cache/r1-custom-wake/host/libcustom_wake.so"
MODEL = HOME / "models/ku_ben"
REPORT = HOME / "reports/ku_ben"
ASSETS = ROOT / "xiaozhi-android/app/generated-wake-assets/custom_wake"


class Native:
    def __init__(self, model: Path | None):
        self.library = ct.CDLL(str(NATIVE))
        self.library.r1_wake_create.argtypes = [ct.c_void_p, ct.c_size_t]
        self.library.r1_wake_create.restype = ct.c_void_p
        self.library.r1_wake_process.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
        self.library.r1_wake_process.restype = ct.c_int
        self.library.r1_wake_reset.argtypes = [ct.c_void_p]
        self.library.r1_wake_destroy.argtypes = [ct.c_void_p]
        self.library.r1_wake_error.restype = ct.c_char_p
        data = ct.create_string_buffer(model.read_bytes()) if model else None
        self.handle = self.library.r1_wake_create(data, len(data) - 1 if data else 0)
        if not self.handle:
            raise RuntimeError(self.library.r1_wake_error().decode())

    def reset(self):
        if self.library.r1_wake_reset(self.handle):
            raise RuntimeError("Native stream reset failed")

    def process(self, pcm):
        pcm = np.ascontiguousarray(pcm, dtype=np.int16)
        output = np.empty(max(4096, len(pcm) // 4), dtype=np.float32)
        count = self.library.r1_wake_process(self.handle, pcm.ctypes.data, len(pcm), output.ctypes.data, len(output))
        if count < 0:
            raise RuntimeError(self.library.r1_wake_error().decode())
        return output[:count]

    def close(self):
        if self.handle:
            self.library.r1_wake_destroy(self.handle)
            self.handle = None


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    return mono16(audio, sr)


def pcm16(audio):
    return np.clip(audio * 32768, -32768, 32767).astype(np.int16)


def augment(audio, rng, noise, positive):
    # Independent source splits already exist. These random variants never
    # cross them. Joint speed/pitch plus simulated room impulse and real speech.
    speed = int(rng.integers(90, 112))
    audio = resample_poly(audio, 100, speed)
    if positive and len(audio) > 48000:
        audio = audio[:48000]
    if rng.random() < 0.65:
        size = int(rng.integers(800, 6400))
        impulse = rng.normal(0, .015, size) * np.exp(-np.arange(size) / (size / 6))
        impulse[0] = 1
        audio = fftconvolve(audio, impulse).astype(np.float32)
    # Positive phrases end near the end of the training window, matching the
    # trainer's truncate_start strategy. Continuous evaluation adds silence.
    target = 51200
    if positive:
        tail = int(rng.integers(1600, 4800))
        if len(audio) + tail > target:
            audio = audio[:target - tail]
        out = np.zeros(target, dtype=np.float32)
        start = target - tail - len(audio)
        out[start:start + len(audio)] = audio
    elif len(audio) >= target:
        # Continuous room speech must include windows ending mid-syllable,
        # without the synthetic trailing silence used for positive alignment.
        start = int(rng.integers(0, len(audio) - target + 1))
        out = audio[start:start + target].copy()
    else:
        out = np.zeros(target, dtype=np.float32)
        start = int(rng.integers(0, target - len(audio) + 1))
        out[start:start + len(audio)] = audio
    out *= 10 ** (rng.uniform(-14, 5) / 20)
    if noise is not None and rng.random() < .75:
        background = np.resize(noise, target)
        background = np.roll(background, int(rng.integers(target)))
        rms = max(0.005, float(np.sqrt(np.mean(out ** 2))))
        snr = rng.uniform(0, 22)
        out += background * rms / (max(1e-5, np.sqrt(np.mean(background ** 2))) * 10 ** (snr / 20))
    out += rng.normal(0, rng.uniform(0, .002), target)
    return np.clip(out, -1, 1).astype(np.float32)


def features():
    from mmap_ninja.ragged import RaggedMmap
    manifest = json.loads((DATA / "manifest.json").read_text())
    native = Native(None)
    rng = np.random.default_rng(20261225)
    background_paths = json.loads((DATA / "corpus_manifest.json").read_text())["train"]["negative"]
    background = [load_audio(p) for p in background_paths[:40]]
    for split, upstream in (("train", "training"), ("val", "validation"), ("test", "testing")):
        for label, folder in (("positive", "positive"), ("negative", "negative_vi")):
            out = DATA / "features" / folder / upstream / "custom_mmap"
            if out.exists():
                raise ValueError(f"Features already exist: {out}; use a fresh output for regeneration")
            out.parent.mkdir(parents=True, exist_ok=True)

            def generate():
                for index, path in enumerate(manifest[split][label]):
                    audio = load_audio(path)
                    if split == "train":
                        repeats = 64 if label == "positive" else 400 if path in manifest[split]["chime"] else 24 if "synthetic" in Path(path).parts else 4
                    else:
                        repeats = 12 if label == "positive" else 1
                    for _ in range(repeats):
                        mixed = augment(audio, rng, background[int(rng.integers(len(background)))] if split == "train" else None,
                                        label == "positive")
                        native.reset()
                        value = native.process(pcm16(mixed)).reshape(-1, 40)
                        yield value
                    if index % 50 == 0:
                        print(f"{split}/{label}: {index}/{len(manifest[split][label])}", flush=True)
                if label == "negative":
                    # Include true digital silence as well as different noise
                    # floors; a detector must never fire solely on cold-start
                    # state or on the transition into silence.
                    for index in range(240 if split == "train" else 24):
                        amplitude = (0., .0001, .002, .02, .15, .005)[index % 6]
                        audio = rng.normal(0, amplitude, 51200).astype(np.float32)
                        native.reset()
                        yield native.process(pcm16(audio)).reshape(-1, 40)

            RaggedMmap.from_generator(str(out), generate(), batch_size=100, verbose=False)
        # Ambient splits enable upstream model selection by false wakes/hour.
        out = DATA / "features/negative_vi" / (upstream + "_ambient") / "ambient_mmap"
        if split != "train":
            out.parent.mkdir(parents=True, exist_ok=True)

            def ambient():
                for path in manifest[split]["negative"][:100]:
                    native.reset()
                    yield native.process(pcm16(load_audio(path))).reshape(-1, 40)

            RaggedMmap.from_generator(str(out), ambient(), batch_size=100, verbose=False)
    native.close()


def train(steps):
    from train import build_config, write_config, build_train_command, export_tflite
    # A separate shard also makes silence/noise coverage explicit when resuming
    # feature extraction produced by an earlier pipeline invocation.
    from mmap_ninja.ragged import RaggedMmap
    noise_directory = DATA / "features/negative_vi/training/noise_mmap"
    if not noise_directory.exists():
        native = Native(None)
        rng = np.random.default_rng(511)
        def noise_features():
            for index in range(240):
                amplitude = (0., .0001, .002, .02, .15, .005)[index % 6]
                native.reset()
                yield native.process(pcm16(rng.normal(0, amplitude, 51200))).reshape(-1, 40)
        RaggedMmap.from_generator(str(noise_directory), noise_features(), batch_size=100, verbose=False)
        native.close()
    # Mine ONLY training speech using the failed candidate, never validation or
    # test recordings. Continuous frontend state is retained, matching the false
    # trigger mechanism seen during streaming validation.
    teachers = list(MODEL.parent.glob("ku_ben_attempt[0-9]*/wake.tflite"))
    teacher_path = max(teachers, key=lambda p: int(p.parent.name.split("attempt")[-1])) if teachers else MODEL.parent / "missing_teacher"
    teacher_digest = None
    if teacher_path.exists():
        teacher_digest = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
        mined_directory = DATA / f"features/negative_vi/training/mined_{teacher_digest[:12]}_mmap"
        teacher_metadata = json.loads(teacher_path.with_name("metadata.json").read_text())
        if teacher_metadata["phrase"] != read_phrase(ROOT / ".env"):
            raise ValueError("Hard-negative teacher belongs to a different wake phrase")
        if not mined_directory.exists():
            speech = json.loads((DATA / "corpus_manifest.json").read_text())["train"]["negative"]
            frontend, teacher = Native(None), Native(teacher_path)
            stride = teacher_metadata["input_shape"][1]
            def mined_features():
                carry = np.empty((0, 40), dtype=np.float32)
                total_frames = total_scores = written = 0
                for index, path in enumerate(speech):
                    audio = pcm16(load_audio(path))
                    features = frontend.process(audio).reshape(-1, 40)
                    scores = teacher.process(audio)
                    combined = np.concatenate((carry, features))
                    selected = []
                    for score_index in np.argsort(scores)[::-1]:
                        if scores[score_index] < .2 or len(selected) == 3:
                            break
                        end = (total_scores + int(score_index) + 1) * stride
                        local_end = len(carry) + end - total_frames
                        if local_end < 250 or any(abs(end - old) < 100 for old in selected):
                            continue
                        selected.append(end)
                        # Exactly the trainer's 237-frame input window for
                        # this stride-3/2500 ms recipe: random right cropping
                        # must not remove the mined false-trigger event.
                        window = combined[local_end - 237:local_end].copy()
                        # Deliberate hard-negative sampling weight, not new
                        # independent source recordings.
                        for _ in range(4):
                            yield window
                            written += 1
                    carry = combined[-318:].copy()
                    total_frames += len(features)
                    total_scores += len(scores)
                    if index % 100 == 0:
                        print(f"Training-only negative mining: {index}/{len(speech)}, windows={written}", flush=True)
            try:
                RaggedMmap.from_generator(str(mined_directory), mined_features(), batch_size=100, verbose=False)
            finally:
                frontend.close(); teacher.close()
    MODEL.mkdir(parents=True, exist_ok=True)
    config = build_config(DATA / "features", DATA / "unused_standard", str(MODEL / "training"),
                          training_steps=[steps * 3 // 5, steps - steps * 3 // 5], batch_size=32, eval_step_interval=250, clip_duration_ms=2500)
    config.update(negative_class_weight=[5], positive_class_weight=[1],
                  learning_rates=[.001, .0001],
                  time_mask_count=[1], time_mask_max_size=[5], freq_mask_count=[1], freq_mask_max_size=[3])
    config_path = MODEL / "parameters.yaml"
    write_config(config, config_path)
    command = build_train_command(config_path)
    # Use upstream's standard 64-channel network. ARMv7 real-time performance
    # is measured before activation, rather than reducing model discrimination.
    command[command.index("--pointwise_filters") + 1] = "64,64,64,64"
    command[command.index("--first_conv_filters") + 1] = "32"
    subprocess.run(command, check=True)
    export_tflite(MODEL / "training", MODEL / "wake.tflite")
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=str(MODEL / "wake.tflite"))
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    phrase = json.loads((DATA / "phrase.json").read_text())
    metadata = dict(phrase, schema_version=1, sample_rate=16000, feature_step_ms=10,
                    feature_window_ms=30, feature_channels=40, threshold=.95,
                    smoothing_windows=4, warmup_ms=1000, cooldown_ms=2000,
                    input_shape=inputs[0]["shape"].tolist(), output_shape=outputs[0]["shape"].tolist(),
                    sha256=hashlib.sha256((MODEL / "wake.tflite").read_bytes()).hexdigest(),
                    trainer_revision="4665173cd35f1cff9a61e06fc427f124766c488e",
                    runtime_revision="0afb6241d6e1e08e2f09efc4db2ba9eda538794c",
                    source_manifest_sha256=hashlib.sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
                    negative_mining_teacher_sha256=teacher_digest,
                    pointwise_filters=[64, 64, 64, 64], training_steps=steps,
                    eligible=False)
    write_json(MODEL / "metadata.json", metadata)


def detection_times(scores, threshold, stride, warmup_ms=1000, smooth=4, cooldown_ms=2000):
    values = np.fromiter(scores, dtype=np.float64)
    if len(values) < smooth:
        return []
    means = np.convolve(values, np.ones(smooth) / smooth, mode="valid")
    # The first full mean is available at score index smooth-1 (elapsed
    # smooth*step), exactly as in CustomWakeDecision on Android.
    times = (np.arange(len(means)) + smooth) * stride * 10
    hits = times[(means >= threshold) & (times >= warmup_ms)]
    accepted, last = [], -cooldown_ms
    for elapsed in hits:
        if elapsed - last >= cooldown_ms:
            accepted.append(int(elapsed))
            last = elapsed
    return accepted


def detections(scores, threshold, stride, **kwargs):
    return len(detection_times(scores, threshold, stride, **kwargs))


def true_positive(entry, threshold, stride):
    times = detection_times(entry["scores"], threshold, stride)
    # Reject a trial that fires before the phrase's two-second pre-roll ends.
    # Such a fire is not evidence that the target phrase was recognized.
    return bool(times and min(times) >= 2000 and any(t <= 3000 + entry["seconds"] * 1000 for t in times))


def evaluation_sources(source):
    """Continuous speech and isolated phrase tests have different boundaries.

    Concatenating isolated 'ô kê' and 'cu ben' negatives would synthesize an
    actual positive. Never classify that reconstructed phrase as a false wake.
    """
    chimes = set(source["chime"])
    return {"positive": source["positive"], "chime": source["chime"],
            "near_miss": [p for p in source["negative"] if "synthetic" in Path(p).parts and p not in chimes],
            "negative": [p for p in source["negative"] if "synthetic" not in Path(p).parts and p not in chimes]}


def passes_acceptance(test):
    """The agreed acceptance limits apply to the independent held-out test.

    Validation selects the operating threshold; its metrics remain visible but
    are not a second, undocumented acceptance requirement.
    """
    return bool(test["recall"] >= .95 and test["negative_hours"] >= 4 and
                test["false_wakes_per_hour"] <= .5 and test["chime_false_wakes"] == 0)


def evaluate():
    metadata = json.loads((MODEL / "metadata.json").read_text())
    manifest = json.loads((DATA / "manifest.json").read_text())
    native = Native(MODEL / "wake.tflite")
    stride = metadata["input_shape"][1]
    REPORT.mkdir(parents=True, exist_ok=True)
    # Cache full score sequences, not maxima, and bind them to the model digest.
    cache = REPORT / (metadata["sha256"][:16] + "_streaming_v5_scores.json")
    if cache.exists():
        data = json.loads(cache.read_text())
    else:
        data = {s: {"positive": [], "negative": [], "near_miss": [], "chime": []} for s in ("val", "test")}
        for split in data:
            sources = evaluation_sources(manifest[split])
            rng = np.random.default_rng(333 if split == "val" else 777)
            backgrounds = [load_audio(p) for p in manifest[split]["negative"][-12:]]
            for label in data[split]:
                native.reset()
                for index, path in enumerate(sources[label]):
                    source = load_audio(path)
                    variants = [source]
                    if label in ("positive", "chime"):
                        # Entire held-out source voices are unseen during training.
                        # Report variant counts separately from independent sources.
                        variants.extend(augment(source, rng, backgrounds[k % len(backgrounds)], label == "positive") for k in range(12 if label == "positive" else 40))
                    for variant, audio in enumerate(variants):
                        seconds = len(audio) / 16000
                        if label != "negative":
                            # Independent positive/chime trials get streaming pre-roll.
                            # Ordinary negatives run continuously across source boundaries:
                            # no reset, artificial silence or repeated warmup exclusion.
                            audio = np.concatenate((np.zeros(32000), audio, np.zeros(16000))).astype(np.float32)
                            native.reset()
                        scores = native.process(pcm16(audio)).tolist()
                        data[split][label].append({"path": path, "variant": variant, "seconds": seconds, "scores": scores})
                    if index % 100 == 0:
                        print(f"Evaluation {split}/{label}: {index}/{len(sources[label])}", flush=True)
                if label == "negative":
                    # Original, non-musical procedural noise supplements real
                    # speech without fetching media or recording the household.
                    from scipy.signal import lfilter
                    noise_rng = np.random.default_rng(1001 if split == "val" else 2002)
                    for name, amplitude in (("silence", 0.), ("quiet", .002), ("room", .02), ("loud", .15), ("fan", .06)):
                        audio = noise_rng.normal(0, amplitude, 60 * 16000).astype(np.float32)
                        if name == "fan":
                            audio = lfilter([.1], [1, -.9], audio).astype(np.float32)
                        scores = native.process(pcm16(audio)).tolist()
                        data[split][label].append({"path": "procedural_noise:" + name, "variant": 0,
                                                  "seconds": 60, "scores": scores})
        write_json(cache, data)
    native.close()

    def metrics(split, threshold):
        entries = data[split]
        positives = entries["positive"]
        negative = entries["negative"]
        hours = sum(e["seconds"] for e in negative) / 3600
        fires = lambda e: detections(e["scores"], threshold, stride)
        false_wakes = detections(itertools.chain.from_iterable(e["scores"] for e in negative), threshold, stride)
        return {"threshold": threshold, "positive_clips": len(positives),
                "positive_sources": len({e["path"] for e in positives}),
                "recall": sum(true_positive(e, threshold, stride) for e in positives) / max(1, len(positives)),
                "negative_hours": hours, "false_wakes": false_wakes,
                "false_wakes_per_hour": false_wakes / max(1e-9, hours),
                "near_miss_false_wakes": sum(fires(e) for e in entries["near_miss"]),
                "chime_false_wakes": sum(fires(e) for e in entries["chime"])}

    sweep = [metrics("val", float(t)) for t in np.arange(.005, .996, .005)]
    # Apply the agreed gates to wake recall, app sounds and continuous negative
    # audio. Isolated near-miss challenge trials have no natural hours-based
    # exposure rate; report their errors separately, without inventing a new
    # zero-error acceptance requirement.
    acceptable = [m for m in sweep if m["recall"] >= .95 and m["false_wakes_per_hour"] <= .5 and m["chime_false_wakes"] == 0]
    selected = min(acceptable, key=lambda m: (-m["recall"], m["false_wakes_per_hour"], m["near_miss_false_wakes"], -m["threshold"])) if acceptable else min(sweep, key=lambda m: (m["chime_false_wakes"], m["false_wakes_per_hour"], -m["recall"], -m["threshold"]))
    test = metrics("test", selected["threshold"])
    passed = passes_acceptance(test)
    report = {"model_sha256": metadata["sha256"], "validation": selected, "test": test,
              "evaluation_version": 7, "validation_target_met": bool(acceptable),
              "positive_preroll_false_wakes_rejected": True,
              "isolated_negatives_are_not_concatenated": True,
              "near_miss_policy": "Isolated challenge trials; errors reported separately from continuous-audio false wakes/hour",
              "passed": passed, "synthetic_positives_only": True, "physical_verification": "pending",
              "negative_audio": "FLEURS Vietnamese speech, synthetic near-misses, known app sounds, procedural noise",
              "chime_suite": "known app chimes, regression only; not held-out sources",
              "validation_sweep": sweep}
    write_json(REPORT / "acceptance.json", report)
    metadata.update(threshold=selected["threshold"], eligible=passed, experimental=True,
                    validation_recall=selected["recall"], test_recall=test["recall"])
    write_json(MODEL / "metadata.json", metadata)
    print(json.dumps({k: v for k, v in report.items() if k != "validation_sweep"}, indent=2))


def package():
    metadata = validate_assets(ROOT / ".env", MODEL)
    report = json.loads((REPORT / "acceptance.json").read_text())
    if not metadata["eligible"] or not report["passed"] or report.get("evaluation_version") != 7 or report["model_sha256"] != metadata["sha256"]:
        raise ValueError("Acceptance gate failed; keep OK Nabu selected")
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name in ("wake.tflite", "metadata.json"):
        shutil.copyfile(MODEL / name, ASSETS / name)
    licenses = ASSETS / "licenses"
    licenses.mkdir(exist_ok=True)
    dependencies = Path.home() / ".cache/r1-custom-wake"
    for name in ("tflite-micro", "pymicro-features", "flatbuffers"):
        for license_file in (dependencies / name).glob("LICENSE*"):
            shutil.copyfile(license_file, licenses / (name + "_" + license_file.name))
    # This vendored KissFFT copy carries its full BSD notice in the source
    # header rather than a separate COPYING file.
    kissfft = (dependencies / "pymicro-features/kissfft/kiss_fft.cc").read_text()
    (licenses / "kissfft_LICENSE.txt").write_text(kissfft.split("*/", 1)[0] + "*/\n")
    print("Packaged validated custom wake model and dependency licenses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "train", "evaluate", "package"))
    parser.add_argument("--steps", type=int, default=10000)
    args = parser.parse_args()
    {"features": features, "train": lambda: train(args.steps), "evaluate": evaluate, "package": package}[args.stage]()
