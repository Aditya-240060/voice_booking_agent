"""Generate 16kHz mono PCM WAV/MP3 caller clips for data/test_calls.json using edge-tts & numpy."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

import edge_tts
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALLS_PATH = PROJECT_ROOT / "data" / "test_calls.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "generated_calls"
DEFAULT_RECORDINGS_DIR = PROJECT_ROOT / "data" / "recordings"

SAMPLE_RATE = 16000
NOISE_SIGMA_MAP = {
    "clean": 0.0,
    "light": 0.012,
    "heavy": 0.045,
}
SPECIAL_MARKERS = {"SILENCE", "NOISE_ONLY", "BARGE_IN"}


def encode_pcm16_wav(samples_float32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode normalized [-1.0, 1.0] mono float32 samples into 16-bit PCM WAV bytes."""
    clipped = np.clip(samples_float32, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def make_silence_wav(duration_ms: int = 600, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Create a pure silence 16kHz mono 16-bit PCM WAV buffer."""
    n_frames = int(sample_rate * (duration_ms / 1000.0))
    return encode_pcm16_wav(np.zeros(n_frames, dtype=np.float32), sample_rate=sample_rate)


def make_noise_only_wav(
    duration_ms: int = 600,
    sigma: float = 0.003,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 42,
) -> bytes:
    """Create a noise-only 16kHz mono 16-bit PCM WAV buffer using numpy Gaussian noise."""
    n_frames = int(sample_rate * (duration_ms / 1000.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=n_frames).astype(np.float32)
    return encode_pcm16_wav(noise, sample_rate=sample_rate)


def inject_gaussian_noise(
    wav_bytes: bytes,
    noise_level: str,
    seed: int = 42,
) -> bytes:
    """Inject synthetic Gaussian noise into a 16-bit PCM WAV buffer."""
    sigma = NOISE_SIGMA_MAP.get(noise_level, 0.0)
    if sigma <= 0.0:
        return wav_bytes

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        raw_frames = wf.readframes(wf.getnframes())

    if sampwidth != 2 or not raw_frames:
        return wav_bytes

    arr = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels > 1:
        usable = (arr.size // n_channels) * n_channels
        arr = arr[:usable].reshape(-1, n_channels).mean(axis=1)

    rng = np.random.default_rng(seed)
    noisy = arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return encode_pcm16_wav(noisy, sample_rate=framerate)


def _decode_mp3_to_wav_16k(mp3_bytes: bytes) -> bytes | None:
    """Try decoding MP3 bytes to 16kHz mono PCM WAV via ffmpeg or GStreamer."""
    if not mp3_bytes:
        return None

    ffmpeg_bin = shutil.which("ffmpeg")
    gst_bin = shutil.which("gst-launch-1.0")
    if not ffmpeg_bin and not gst_bin:
        return None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        in_mp3 = tmp / "input.mp3"
        out_wav = tmp / "output.wav"
        in_mp3.write_bytes(mp3_bytes)

        if ffmpeg_bin:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(in_mp3),
                    "-ac",
                    "1",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-sample_fmt",
                    "s16",
                    str(out_wav),
                ],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 44:
                return out_wav.read_bytes()

        if gst_bin:
            proc = subprocess.run(
                [
                    gst_bin,
                    "-q",
                    "filesrc",
                    f"location={in_mp3}",
                    "!",
                    "decodebin",
                    "!",
                    "audioconvert",
                    "!",
                    "audioresample",
                    "!",
                    f"audio/x-raw,format=S16LE,channels=1,rate={SAMPLE_RATE}",
                    "!",
                    "wavenc",
                    "!",
                    "filesink",
                    f"location={out_wav}",
                ],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 44:
                return out_wav.read_bytes()

    return None


async def _synthesize_edge_tts_mp3(text: str, voice: str) -> bytes:
    communicator = edge_tts.Communicate(text, voice=voice)
    chunks: list[bytes] = []
    async for chunk in communicator.stream():
        if isinstance(chunk, dict) and chunk.get("type") == "audio" and chunk.get("data"):
            chunks.append(bytes(chunk["data"]))
    return b"".join(chunks)


def find_custom_recording(
    recordings_dir: Path, call_id: str, turn_idx: int
) -> Path | None:
    """Locate an optional human recording in data/recordings/ for a call turn."""
    candidates = [
        recordings_dir / f"{call_id}_turn_{turn_idx}.wav",
        recordings_dir / f"{call_id}_turn_{turn_idx}.mp3",
        recordings_dir / call_id / f"turn_{turn_idx}.wav",
        recordings_dir / call_id / f"turn_{turn_idx}.mp3",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


async def synthesize_turn_audio(
    *,
    call_id: str,
    turn_idx: int,
    utterance: str,
    voice: str,
    noise_level: str,
    out_dir: Path,
    recordings_dir: Path,
    overwrite: bool = False,
) -> Path | None:
    """Synthesize or copy audio clip for a single turn; returns generated file path."""
    if utterance == "BARGE_IN":
        return None

    call_out_dir = out_dir / call_id
    call_out_dir.mkdir(parents=True, exist_ok=True)
    wav_target = call_out_dir / f"turn_{turn_idx}.wav"
    mp3_target = call_out_dir / f"turn_{turn_idx}.mp3"

    if not overwrite:
        if wav_target.exists():
            return wav_target
        if mp3_target.exists():
            return mp3_target

    custom_path = find_custom_recording(recordings_dir, call_id, turn_idx)
    if custom_path is not None:
        dest = call_out_dir / f"turn_{turn_idx}{custom_path.suffix.lower()}"
        shutil.copy2(custom_path, dest)
        return dest

    seed = abs(hash((call_id, turn_idx))) % (2**31)
    if utterance == "SILENCE":
        wav_target.write_bytes(make_silence_wav())
        return wav_target

    if utterance == "NOISE_ONLY":
        wav_target.write_bytes(make_noise_only_wav(seed=seed))
        return wav_target

    mp3_bytes = await _synthesize_edge_tts_mp3(utterance, voice=voice)
    decoded_wav = _decode_mp3_to_wav_16k(mp3_bytes)
    if decoded_wav is not None:
        final_wav = inject_gaussian_noise(decoded_wav, noise_level=noise_level, seed=seed)
        wav_target.write_bytes(final_wav)
        return wav_target

    mp3_target.write_bytes(mp3_bytes)
    return mp3_target


async def generate_all_audio(
    calls_path: Path = DEFAULT_CALLS_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    recordings_dir: Path = DEFAULT_RECORDINGS_DIR,
    limit: int | None = None,
    overwrite: bool = False,
    call_id_filter: str | None = None,
) -> list[Path]:
    """Generate audio clips for test calls defined in data/test_calls.json."""
    calls = json.loads(calls_path.read_text(encoding="utf-8"))
    if call_id_filter:
        calls = [c for c in calls if c["call_id"] == call_id_filter]
    if limit is not None and limit >= 0:
        calls = calls[:limit]

    generated: list[Path] = []
    for idx, call in enumerate(calls, start=1):
        cid = call["call_id"]
        voice = call.get("accent_voice", "en-IN-NeerjaNeural")
        noise = call.get("noise_level", "clean")
        print(f"[{idx}/{len(calls)}] Generating audio for {cid} ({voice}, noise={noise})...", flush=True)
        for turn_idx, turn in enumerate(call["turns"]):
            out_path = await synthesize_turn_audio(
                call_id=cid,
                turn_idx=turn_idx,
                utterance=str(turn),
                voice=voice,
                noise_level=noise,
                out_dir=out_dir,
                recordings_dir=recordings_dir,
                overwrite=overwrite,
            )
            if out_path is not None:
                generated.append(out_path)
    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate caller WAV/MP3 test clips for UrbanCare Voice Benchmark."
    )
    parser.add_argument("--calls", type=Path, default=DEFAULT_CALLS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--recordings-dir", type=Path, default=DEFAULT_RECORDINGS_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--call-id", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    paths = asyncio.run(
        generate_all_audio(
            calls_path=args.calls,
            out_dir=args.out_dir,
            recordings_dir=args.recordings_dir,
            limit=args.limit,
            overwrite=args.overwrite,
            call_id_filter=args.call_id,
        )
    )
    print(f"Generated/prepared {len(paths)} audio clip(s) under {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
