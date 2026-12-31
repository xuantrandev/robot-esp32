"""Reproducible, resumable synthetic Vietnamese custom-wake data preparation.

All sources and derivatives stay under the ignored data/ directory. FLEURS
Vietnamese speech (CC BY 4.0) supplies non-music conversational negatives.
Split source recordings/voices BEFORE augmentation; testing never feeds training.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "setup"))
from custom_wake_config import read_phrase

HOME = Path(__file__).resolve().parent
DATA = HOME / "data" / "ku_ben"
PRONUNCIATION = "ô kê, cu ben"
CORPUS_REVISION = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"
CORPUS_SHA256 = "6a754f3497f7b9b60549963372a7780bf2e60d2508030aec917da57a86af9251"
HARD = ["ô kê", "cu ben", "ben", "ô kê cu", "ô kê cu bon", "ô kê cu bi",
        "ô kê cu kem", "ô kê chú ben", "ô kê cô bé", "cu ben ơi", "OK Nabu", "Alexa"]
GENERAL = ["Hôm nay trời đẹp quá", "Con ăn cơm chưa", "Mẹ ơi con đói bụng",
           "Bao giờ mình đi chơi", "Anh đang làm gì đấy", "Bố đi làm về chưa",
           "Tối nay ăn gì hả mẹ", "Xin chào, tôi có thể giúp gì cho bạn",
           "Đã tắt đèn phòng khách", "Âm lượng hiện tại là hai mươi phần trăm",
           "Bây giờ là bảy giờ sáng", "Tạm biệt và hẹn gặp lại",
           "Tôi chưa nghe rõ, bạn có thể nói lại không", "Đây là thông tin thời tiết",
           "Bật đèn lên giúp tôi", "Cuốn sách này rất hay", "Cô bé đang chơi ngoài sân",
           "Hôm nay bé Ben đi học rồi"]


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temporary.replace(path)


def mono16(audio, sr):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        from math import gcd
        factor = gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // factor, sr // factor)
    return audio


def synthesize(url: str, text: str, voice: str, path: Path) -> None:
    if path.exists():
        return
    response = requests.post(url + "/v1/audio/speech", json={
        "input": text, "voice": voice, "response_format": "wav"}, timeout=180)
    response.raise_for_status()
    audio, sr = sf.read(io.BytesIO(response.content), dtype="float32")
    audio = mono16(audio, sr)
    if len(audio) < 1600 or np.max(np.abs(audio)) < 0.001:
        raise ValueError("TTS returned empty or silent training audio")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path.with_suffix(".tmp.wav"), audio, 16000, subtype="PCM_16")
    path.with_suffix(".tmp.wav").replace(path)


def synthetic(url: str, pronunciation: str | None = None) -> None:
    phrase = read_phrase(ROOT / ".env")
    if pronunciation is None:
        if re.sub(r"[\W_]+", " ", phrase.lower()).strip() != "ok ku ben":
            raise ValueError("Supply --pronunciation for a different wake_word; never reuse Ku Ben labels")
        pronunciation = PRONUNCIATION
    DATA.mkdir(parents=True, exist_ok=True)
    config_path = DATA / "phrase.json"
    config = {"phrase": phrase, "pronunciation": pronunciation}
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Phrase changed; use a new dataset directory, never reuse old labels")
    write_json(config_path, config)
    response = requests.get(url + "/voice", timeout=15)
    response.raise_for_status()
    voices = response.json()["voices"]
    voice_file = DATA / "voices.json"
    if voice_file.exists() and json.loads(voice_file.read_text()) != voices:
        raise ValueError("Voice catalog changed; use a new dataset directory")
    write_json(voice_file, voices)
    if len(voices) < 5:
        raise ValueError("Need at least five distinct Vietnamese voices")
    manifest = {s: {"positive": [], "negative": [], "chime": []} for s in ("train", "val", "test")}
    records = []
    # Every voice's positives belong to just one split, including all punctuation variants.
    for vi, voice in enumerate(voices):
        split = "test" if vi % 10 == 9 else "val" if vi % 10 == 8 else "train"
        texts = [pronunciation, pronunciation.replace(",", "") + "!",
                 pronunciation.capitalize() + ".", pronunciation.replace(",", "!") + "!"]
        for ti, text in enumerate(texts):
            path = DATA / "synthetic" / f"positive_v{vi:02d}_{ti}.wav"
            synthesize(url, text, voice, path)
            manifest[split]["positive"].append(str(path))
            records.append({"path": str(path), "voice": voice, "text": text,
                            "split": split, "positive": True})
        print(f"Positive voice {vi + 1}/{len(voices)} complete", flush=True)
    # Negative sentences are also separated by source voice, not augmented filename.
    for vi in (0, 4, 8, 9, 12, 18, 19, 22):
        if vi >= len(voices):
            continue
        split = "test" if vi % 10 == 9 else "val" if vi % 10 == 8 else "train"
        for ti, text in enumerate(HARD + GENERAL):
            path = DATA / "synthetic" / f"negative_v{vi:02d}_{ti:02d}.wav"
            synthesize(url, text, voices[vi], path)
            manifest[split]["negative"].append(str(path))
            records.append({"path": str(path), "voice": voices[vi], "text": text,
                            "split": split, "positive": False})
        print(f"Negative voice {vi} complete", flush=True)
    write_json(DATA / "synthetic_manifest.json", manifest)
    write_json(DATA / "synthetic_sources.json", records)


def corpus() -> None:
    import pyarrow.parquet as pq
    source = DATA / "corpus" / "fleurs_vi_train.parquet"
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/google/fleurs/resolve/{CORPUS_REVISION}/vi_vn/train/0000.parquet"
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with source.with_suffix(".part").open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        source.with_suffix(".part").replace(source)
    digest = hashlib.sha256()
    with source.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CORPUS_SHA256:
        raise ValueError("FLEURS corpus checksum mismatch")
    manifest = {s: {"negative": []} for s in ("train", "val", "test")}
    # Reserve >=4 actual hours, without repeating clips, before selecting training data.
    durations = {s: 0.0 for s in manifest}
    index = 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            encoded = row["audio"]["bytes"]
            digest = hashlib.sha256(encoded).hexdigest()
            # Source hash keeps duplicate source files together.
            group = int(digest[:8], 16) % 10
            split = "test" if group < 5 else "val" if group == 5 else "train"
            path = DATA / "speech" / split / f"{digest[:24]}.wav"
            if path.exists():
                seconds = sf.info(path).duration
            else:
                audio, sr = sf.read(io.BytesIO(encoded), dtype="float32")
                audio = mono16(audio, sr)
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, audio, 16000, subtype="PCM_16")
                seconds = len(audio) / 16000
            if str(path) not in manifest[split]["negative"]:
                manifest[split]["negative"].append(str(path))
                durations[split] += seconds
            index += 1
        print(f"Corpus: {index} clips; hours={ {s: round(d/3600, 2) for s,d in durations.items()} }", flush=True)
    write_json(DATA / "corpus_manifest.json", manifest)
    write_json(DATA / "corpus_sources.json", {
        "dataset": "google/fleurs", "configuration": "vi_vn", "split": "train",
        "license": "CC-BY-4.0", "url": "https://huggingface.co/datasets/google/fleurs",
        "parquet_revision": CORPUS_REVISION, "parquet_sha256": CORPUS_SHA256,
        "seconds": durations})


def merge() -> None:
    manifest = json.loads((DATA / "synthetic_manifest.json").read_text())
    speech = json.loads((DATA / "corpus_manifest.json").read_text())
    for split in manifest:
        manifest[split]["negative"].extend(speech[split]["negative"])
    chimes = ROOT / "xiaozhi-android" / "app" / "src" / "main" / "res" / "raw"
    for path in sorted(chimes.glob("*.wav")):
        # Include start/stop AND the actual installed volume tick sounds.
        # Known chimes are regression cases, not held-out generalization data.
        for split in manifest:
            manifest[split]["chime"].append(str(path))
            manifest[split]["negative"].append(str(path))
    write_json(DATA / "manifest.json", manifest)
    print({s: {k: len(v) for k, v in d.items()} for s, d in manifest.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "corpus", "merge"))
    parser.add_argument("--tts-url", default="http://127.0.0.1:8002")
    parser.add_argument("--pronunciation", help="Explicit spoken Vietnamese spelling; defaults only for OK, Ku Ben")
    args = parser.parse_args()
    {"synthetic": lambda: synthetic(args.tts_url, args.pronunciation), "corpus": corpus, "merge": merge}[args.stage]()
