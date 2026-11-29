"""Audio decoding, 8kHz mel-40 spectral fingerprinting, frame energy/flux, and 16kHz VAD.

Bit-compatible with `SpectralFingerprint.js` (`mel40-hann1024-v1` at 8kHz, 100ms step)
while extracting 16kHz voice-activity intervals and dB/flux envelopes in a single pass.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

RATE_8K = 8000
RATE_16K = 16000
STEP = 0.1
SIZE = 1024
BANDS = 40
CACHE_VERSION = "l1-window-v2.1"

DEFAULT_ENV_ROOT = Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env")
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"


def resolve_ffmpeg(ffmpeg_bin: str | None = None) -> str:
    if ffmpeg_bin and os.path.exists(ffmpeg_bin):
        return ffmpeg_bin
    env_ff = os.environ.get("FFMPEG_PATH")
    if env_ff and os.path.exists(env_ff):
        return env_ff
    tc_path = DEFAULT_ENV_ROOT / "toolchain.json"
    if tc_path.exists():
        try:
            tc = json.loads(tc_path.read_text())
            p = tc.get("binaries", {}).get("ffmpeg", {}).get("path")
            if p and os.path.exists(p):
                return p
        except Exception:
            pass
    default_bin = DEFAULT_ENV_ROOT / "bin" / "ffmpeg"
    if default_bin.exists():
        return str(default_bin)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError("ffmpeg binary not found in env/toolchain.json or PATH")


def _build_mel_filterbank() -> np.ndarray:
    mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    edges = [
        (hz(mel(80.0) + ((mel(3800.0) - mel(80.0)) * i) / (BANDS + 1)) * SIZE) / RATE_8K
        for i in range(BANDS + 2)
    ]
    w_mat = np.zeros((BANDS, SIZE // 2 + 1), dtype=np.float64)
    for b in range(BANDS):
        k_start = math.ceil(edges[b])
        k_end = math.floor(edges[b + 2])
        for k in range(k_start, k_end + 1):
            if 0 <= k <= SIZE // 2:
                if k < edges[b + 1]:
                    weight = (k - edges[b]) / (edges[b + 1] - edges[b])
                else:
                    weight = (edges[b + 2] - k) / (edges[b + 2] - edges[b + 1])
                if weight > 0.0:
                    w_mat[b, k] = weight
    return w_mat


MEL_FILTERBANK = _build_mel_filterbank()
HANN_1024 = 0.5 - 0.5 * np.cos((2.0 * np.pi * np.arange(SIZE)) / (SIZE - 1))

_VAD_LOAD_LOCK = threading.Lock()
_VAD_TLS = threading.local()
_SILERO_FAILED = False


def _get_silero_model():
    global _SILERO_FAILED
    if _SILERO_FAILED:
        return None
    cached = getattr(_VAD_TLS, "model", None)
    if cached is not None:
        return cached
    with _VAD_LOAD_LOCK:
        if _SILERO_FAILED:
            return None
        try:
            import silero_vad

            model = silero_vad.load_silero_vad(onnx=False)
            _VAD_TLS.model = model
            return model
        except Exception:
            _SILERO_FAILED = True
            return None


@dataclasses.dataclass
class EdgeWindow:
    unit_id: str
    kind: str  # "intro", "outro", or "interior"
    chapter_start: float
    chapter_end: float
    window_start: float
    window_end: float
    features: np.ndarray        # (T, 40) float32, L2-normalized centered log-mel
    valid: np.ndarray           # (T,) bool
    energy: np.ndarray          # (T,) float32 linear RMS
    rms_db: np.ndarray          # (T,) float32 dBFS
    spectral_flux: np.ndarray   # (T,) float32 1 - cos(f[t], f[t-1]) on active frames
    vad_segments: list[dict[str, float]]  # [{"start": s, "end": e}] in source/book seconds
    step: float = STEP
    chapter_id: str = ""
    title: str = ""
    is_m4b: bool = False

    @property
    def num_frames(self) -> int:
        return int(self.features.shape[0])

    @property
    def duration(self) -> float:
        return float(self.window_end - self.window_start)

    def frame_to_time(self, frame_idx: float) -> float:
        return float(self.window_start + frame_idx * self.step)

    def time_to_frame(self, source_sec: float) -> int:
        return int(round((source_sec - self.window_start) / self.step))

    def to_dict(self, include_features: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "unitId": self.unit_id,
            "chapterId": self.chapter_id,
            "title": self.title,
            "kind": self.kind,
            "chapterStart": self.chapter_start,
            "chapterEnd": self.chapter_end,
            "windowStart": self.window_start,
            "windowEnd": self.window_end,
            "step": self.step,
            "isM4b": self.is_m4b,
            "numFrames": self.num_frames,
            "vadSegments": self.vad_segments,
            "rmsDb": [round(float(x), 2) for x in self.rms_db],
            "spectralFlux": [round(float(x), 4) for x in self.spectral_flux],
        }
        if include_features:
            out["features"] = [
                [round(float(v), 6) for v in self.features[i]] if self.valid[i] else None
                for i in range(self.num_frames)
            ]
        return out


def spectral_fingerprint(pcm_8k: np.ndarray) -> dict[str, Any]:
    """Compute exact `mel40-hann1024-v1` features + energy + flux from 8kHz int16 PCM."""
    hop = int(round(RATE_8K * STEP))  # 800 samples
    n_frames = int(len(pcm_8k) // hop)
    if n_frames <= 0:
        empty_f = np.zeros((0, BANDS), dtype=np.float32)
        empty_b = np.zeros((0,), dtype=np.bool_)
        empty_1 = np.zeros((0,), dtype=np.float32)
        return {
            "features": empty_f,
            "valid": empty_b,
            "energy": empty_1,
            "rms_db": empty_1,
            "spectral_flux": empty_1,
            "step": STEP,
            "algorithm": "mel40-hann1024-v1",
        }

    # Frame center = round((frame + 0.5) * 800) = frame * 800 + 400; window starts at center - 512 = frame * 800 - 112
    pad_left = SIZE // 2 - hop // 2  # 512 - 400 = 112
    pad_right = max(0, (n_frames - 1) * hop + (hop // 2) + (SIZE // 2) - len(pcm_8k))
    padded = np.pad(pcm_8k.astype(np.float64) / 32768.0, (pad_left, pad_right), mode="constant")

    idx = (np.arange(n_frames) * hop)[:, None] + np.arange(SIZE)[None, :]
    frames = padded[idx]  # (n_frames, 1024)
    mean_sq = np.mean(frames * frames, axis=1)
    energy = np.sqrt(mean_sq)
    rms_db = 20.0 * np.log10(np.maximum(energy, 1e-7))
    valid = mean_sq >= 1e-7

    spec = np.fft.rfft(frames * HANN_1024[None, :], n=SIZE, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2) / SIZE
    bands = np.log(1e-6 + power @ MEL_FILTERBANK.T)
    centered = bands - np.mean(bands, axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    valid = valid & (norms[:, 0] > 1e-6)

    feats = np.zeros((n_frames, BANDS), dtype=np.float64)
    feats[valid] = centered[valid] / norms[valid]
    feats_f32 = feats.astype(np.float32)

    flux = np.zeros((n_frames,), dtype=np.float32)
    if n_frames > 1:
        both_valid = valid[1:] & valid[:-1]
        dots = np.sum(feats_f32[1:] * feats_f32[:-1], axis=1)
        flux_vals = np.clip(1.0 - dots, 0.0, 2.0)
        flux[1:] = np.where(both_valid, flux_vals, 0.0)

    return {
        "features": feats_f32,
        "valid": valid,
        "energy": energy.astype(np.float32),
        "rms_db": rms_db.astype(np.float32),
        "spectral_flux": flux,
        "step": STEP,
        "algorithm": "mel40-hann1024-v1",
    }


def _fallback_dsp_vad(pcm_16k: np.ndarray, window_start: float) -> list[dict[str, float]]:
    """Pure-DSP speech-band (250..3400Hz) energy + modulation VAD fallback if Torch/Silero unavailable."""
    if len(pcm_16k) < 1600:
        return []
    x = pcm_16k.astype(np.float32) / 32768.0
    b, a = butter(4, [250.0 / 8000.0, 3400.0 / 8000.0], btype="band")
    y = filtfilt(b, a, x)
    hop = 320  # 20ms
    n = len(y) // hop
    if n < 5:
        return []
    frames = y[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    noise_floor = float(np.percentile(db, 15))
    thresh = max(-45.0, min(-28.0, noise_floor + 12.0))
    active = db > thresh
    segs: list[dict[str, float]] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i + 1
        while j < n:
            if active[j]:
                j += 1
            elif j + 8 <= n and np.any(active[j : j + 8]):  # bridge <=160ms pauses
                j += 1
            else:
                break
        dur = (j - i) * 0.02
        if dur >= 0.16:
            segs.append({
                "start": round(window_start + max(0.0, i * 0.02 - 0.03), 3),
                "end": round(window_start + min(len(pcm_16k) / RATE_16K, j * 0.02 + 0.03), 3),
            })
        i = j
    return segs


def compute_vad_segments_16k(pcm_16k: np.ndarray, window_start: float) -> list[dict[str, float]]:
    """Run local Silero VAD on 16kHz int16 PCM, returning speech segments in source seconds."""
    if len(pcm_16k) < 800:
        return []
    model = _get_silero_model()
    if model is None:
        return _fallback_dsp_vad(pcm_16k, window_start)
    import silero_vad
    import torch

    wav = torch.from_numpy(pcm_16k.astype(np.float32) / 32768.0)
    with torch.inference_mode():
        ts = silero_vad.get_speech_timestamps(
            wav,
            model,
            threshold=0.45,
            sampling_rate=RATE_16K,
            min_speech_duration_ms=140,
            min_silence_duration_ms=150,
            speech_pad_ms=30,
            return_seconds=True,
        )
    return [
        {
            "start": round(float(window_start + item["start"]), 3),
            "end": round(float(window_start + item["end"]), 3),
        }
        for item in ts
        if item["end"] > item["start"]
    ]


def decode_pcm16(
    parts: list[dict[str, Any]],
    start: float,
    end: float,
    sample_rate: int = RATE_16K,
    ffmpeg_bin: str | None = None,
) -> np.ndarray:
    """Decode exact sample-bounded mono int16 PCM across chapter/container `parts`."""
    if end <= start + 1e-4:
        return np.zeros((0,), dtype=np.int16)
    ff = resolve_ffmpeg(ffmpeg_bin)
    selected: list[tuple[str, float, float]] = []
    for p in parts:
        path = p.get("filePath") or p.get("path") or p.get("track", {}).get("metadata", {}).get("path")
        tr_start = float(p.get("trackStartOffset", p.get("start", 0.0) - p.get("fileStart", 0.0)))
        tr_dur = float(p.get("trackDuration", p.get("duration", p.get("fileEnd", 0.0))))
        tr_end = tr_start + tr_dur
        if tr_end <= start + 1e-6 or tr_start >= end - 1e-6:
            continue
        seg_s = max(start, tr_start)
        seg_e = min(end, tr_end)
        file_s = max(0.0, seg_s - tr_start)
        file_e = min(tr_dur, seg_e - tr_start)
        if file_e > file_s + 1e-5:
            selected.append((path, file_s, file_e))

    if not selected:
        return np.zeros((0,), dtype=np.int16)

    args = [ff, "-v", "error", "-nostdin", "-vn"]
    for path, fs, fe in selected:
        args += ["-ss", f"{fs:.6f}", "-t", f"{fe - fs:.6f}", "-i", path]
    n = len(selected)
    target_samples = int(round((end - start) * sample_rate))
    filt = ";".join(
        f"[{i}:a]aresample={sample_rate},aformat=sample_fmts=s16:channel_layouts=mono[a{i}]"
        for i in range(n)
    )
    filt += ";" + "".join(f"[a{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1[out];"
    filt += f"[out]atrim=end_sample={target_samples},asetpts=PTS-STARTPTS[bounded]"
    args += ["-filter_complex", filt, "-map", "[bounded]", "-ar", str(sample_rate), "-ac", "1", "-f", "s16le", "pipe:1"]
    raw = subprocess.check_output(args)
    return np.frombuffer(raw, dtype=np.int16).copy()


def _window_cache_key(parts: list[dict[str, Any]], start: float, end: float) -> str:
    part_Spec = []
    for p in parts:
        path = p.get("filePath") or p.get("path") or ""
        tr_s = round(float(p.get("trackStartOffset", p.get("start", 0.0) - p.get("fileStart", 0.0))), 4)
        tr_d = round(float(p.get("trackDuration", p.get("duration", p.get("fileEnd", 0.0)))), 4)
        part_Spec.append((path, tr_s, tr_d))
    payload = json.dumps([CACHE_VERSION, part_Spec, round(start, 4), round(end, 4)], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_edge_window(
    unit_id: str,
    kind: str,
    chapter_start: float,
    chapter_end: float,
    parts: list[dict[str, Any]],
    window_start: float | None = None,
    window_end: float | None = None,
    is_m4b: bool = False,
    edge_seconds: float = 45.0,
    m4b_cross_seconds: float = 28.0,
    chapter_id: str = "",
    title: str = "",
    cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    ffmpeg_bin: str | None = None,
) -> EdgeWindow:
    """Extract (or load from deterministic cache) an EdgeWindow with mel-40, dB, flux, and 16kHz VAD."""
    if window_start is None or window_end is None:
        p0 = parts[0]
        tr_start = float(p0.get("trackStartOffset", p0.get("start", 0.0) - p0.get("fileStart", 0.0)))
        p_last = parts[-1]
        tr_last_start = float(p_last.get("trackStartOffset", p_last.get("start", 0.0) - p_last.get("fileStart", 0.0)))
        tr_end = tr_last_start + float(p_last.get("trackDuration", p_last.get("duration", p_last.get("fileEnd", 0.0))))
        if kind == "intro":
            window_start = max(tr_start, chapter_start - m4b_cross_seconds) if is_m4b else chapter_start
            window_end = min(chapter_end, chapter_start + edge_seconds)
        elif kind == "outro":
            window_start = max(chapter_start, chapter_end - edge_seconds)
            window_end = min(tr_end, chapter_end + m4b_cross_seconds) if is_m4b else chapter_end
        else:
            mid = 0.5 * (chapter_start + chapter_end)
            half = min(12.5, 0.25 * (chapter_end - chapter_start))
            window_start = max(chapter_start, mid - half)
            window_end = min(chapter_end, mid + half)

    cdir = Path(cache_dir) if cache_dir else None
    key = _window_cache_key(parts, window_start, window_end)
    npz_path = cdir / f"win-{key}.npz" if cdir else None
    meta_path = cdir / f"win-{key}.json" if cdir else None

    if npz_path and meta_path and npz_path.exists() and meta_path.exists():
        try:
            arrs = np.load(npz_path)
            meta = json.loads(meta_path.read_text())
            return EdgeWindow(
                unit_id=unit_id,
                chapter_id=chapter_id,
                title=title,
                kind=kind,
                chapter_start=float(chapter_start),
                chapter_end=float(chapter_end),
                window_start=float(window_start),
                window_end=float(window_end),
                features=arrs["features"],
                valid=arrs["valid"],
                energy=arrs["energy"],
                rms_db=arrs["rms_db"],
                spectral_flux=arrs["spectral_flux"],
                vad_segments=meta["vad_segments"],
                step=STEP,
                is_m4b=is_m4b,
            )
        except Exception:
            pass

    pcm16 = decode_pcm16(parts, window_start, window_end, sample_rate=RATE_16K, ffmpeg_bin=ffmpeg_bin)
    vad_segments = compute_vad_segments_16k(pcm16, window_start)
    if len(pcm16) >= 4:
        pcm8 = np.clip(np.round(resample_poly(pcm16.astype(np.float32), 1, 2)), -32768, 32767).astype(np.int16)
    else:
        pcm8 = np.zeros((0,), dtype=np.int16)
    fp = spectral_fingerprint(pcm8)

    if cdir and npz_path and meta_path:
        tmp_npz = cdir / f".tmp-{os.getpid()}-{threading.get_ident()}-{key}.npz"
        tmp_meta = cdir / f".tmp-{os.getpid()}-{threading.get_ident()}-{key}.json"
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                tmp_npz,
                features=fp["features"],
                valid=fp["valid"],
                energy=fp["energy"],
                rms_db=fp["rms_db"],
                spectral_flux=fp["spectral_flux"],
            )
            tmp_meta.write_text(json.dumps({"vad_segments": vad_segments, "version": CACHE_VERSION}))
            os.replace(tmp_npz, npz_path)
            os.replace(tmp_meta, meta_path)
        except OSError:
            for p in (tmp_npz, tmp_meta):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    return EdgeWindow(
        unit_id=unit_id,
        chapter_id=chapter_id,
        title=title,
        kind=kind,
        chapter_start=float(chapter_start),
        chapter_end=float(chapter_end),
        window_start=float(window_start),
        window_end=float(window_end),
        features=fp["features"],
        valid=fp["valid"],
        energy=fp["energy"],
        rms_db=fp["rms_db"],
        spectral_flux=fp["spectral_flux"],
        vad_segments=vad_segments,
        step=STEP,
        is_m4b=is_m4b,
    )


def from_cached_mel40(
    unit_id: str,
    kind: str,
    chapter_start: float,
    chapter_end: float,
    window_start: float,
    features_list: list[list[float] | None],
    energy_list: list[float] | None = None,
    vad_segments: list[dict[str, float]] | None = None,
    step: float = STEP,
    is_m4b: bool = False,
    chapter_id: str = "",
    title: str = "",
) -> EdgeWindow:
    """Construct an EdgeWindow from serialized JS `album-acoustic-*.json` / `features-*.json`."""
    n = len(features_list)
    feats = np.zeros((n, BANDS), dtype=np.float32)
    valid = np.zeros((n,), dtype=np.bool_)
    for i, row in enumerate(features_list):
        if row is not None and len(row) == BANDS:
            v = np.asarray(row, dtype=np.float32)
            norm = float(np.linalg.norm(v))
            if norm > 1e-6:
                feats[i] = v / norm
                valid[i] = True
    if energy_list is not None and len(energy_list) == n:
        energy = np.asarray(energy_list, dtype=np.float32)
    else:
        energy = np.where(valid, 0.05, 1e-7).astype(np.float32)
    rms_db = (20.0 * np.log10(np.maximum(energy, 1e-7))).astype(np.float32)
    flux = np.zeros((n,), dtype=np.float32)
    if n > 1:
        both = valid[1:] & valid[:-1]
        dots = np.sum(feats[1:] * feats[:-1], axis=1)
        flux[1:] = np.where(both, np.clip(1.0 - dots, 0.0, 2.0), 0.0)
    return EdgeWindow(
        unit_id=unit_id,
        chapter_id=chapter_id,
        title=title,
        kind=kind,
        chapter_start=float(chapter_start),
        chapter_end=float(chapter_end),
        window_start=float(window_start),
        window_end=float(window_start + n * step),
        features=feats,
        valid=valid,
        energy=energy,
        rms_db=rms_db,
        spectral_flux=flux,
        vad_segments=list(vad_segments or []),
        step=step,
        is_m4b=is_m4b,
    )
