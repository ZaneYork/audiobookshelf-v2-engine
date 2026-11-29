"""16kHz Voice Activity Detection (VAD) and pause-aware ASR speech chunker.

Supports two offline engines:
1. Primary (`silero`): Offline bundled Silero VAD PyTorch JIT (`silero_vad==6.3`,
   512-sample = 32ms frames at 16kHz) enriched with 16kHz RMS, dBFS, and
   300-3400Hz speech-band spectral energy ratio.
2. Pure-DSP fallback (`dsp`): 16kHz speech-band energy (300-3400Hz) + spectral
   flatness + harmonic voicing ratio VAD implemented purely in NumPy/PyTorch,
   requiring zero neural VAD model files.

Produces:
- `vadSegments`: Fine-grained speech intervals for BGM envelope snapping and
  cold-open / post-outro speech protection.
- `asrChunks`: Pause-grouped utterances strictly bounded to `<= max_chunk_sec`
  (default target 20.0s, hard cap 22.0s) so SenseVoiceSmall and Paraformer-zh
  never suffer long-audio BGM hallucinations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

SAMPLE_RATE = 16000
SILERO_FRAME_SAMPLES = 512  # 32 ms @ 16kHz


@dataclass
class VadConfig:
    mode: str = "auto"  # "auto" | "silero" | "dsp"
    threshold: float = 0.35
    min_speech_ms: int = 180
    min_silence_ms: int = 240
    speech_pad_ms: int = 60
    merge_gap_sec: float = 0.85
    target_chunk_sec: float = 20.0
    max_chunk_sec: float = 22.0
    chunk_pad_sec: float = 0.18


def _frame_acoustics(wav: np.ndarray, frame_samples: int = SILERO_FRAME_SAMPLES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-frame RMS, speech-band (300-3400Hz) energy ratio, and spectral flatness."""
    n_samples = len(wav)
    if n_samples == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty
    n_frames = math.ceil(n_samples / frame_samples)
    padded = np.zeros(n_frames * frame_samples, dtype=np.float32)
    padded[:n_samples] = wav
    frames = padded.reshape(n_frames, frame_samples)

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)

    window = np.hanning(frame_samples).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window[None, :], axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(frame_samples, d=1.0 / SAMPLE_RATE)
    speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    active_mask = (freqs >= 80.0) & (freqs <= 7600.0)

    total_e = np.sum(spec[:, active_mask], axis=1) + 1e-12
    speech_e = np.sum(spec[:, speech_mask], axis=1)
    speech_ratio = np.clip(speech_e / total_e, 0.0, 1.0).astype(np.float32)

    sub_spec = spec[:, speech_mask]
    geom_mean = np.exp(np.mean(np.log(sub_spec), axis=1))
    arith_mean = np.mean(sub_spec, axis=1) + 1e-12
    flatness = np.clip(geom_mean / arith_mean, 0.0, 1.0).astype(np.float32)
    return rms, speech_ratio, flatness


def _dsp_speech_probs(wav: np.ndarray, frame_samples: int = SILERO_FRAME_SAMPLES) -> np.ndarray:
    """Compute speech-band + voicing speech probability [0, 1] per 32ms frame (pure DSP)."""
    rms, speech_ratio, flatness = _frame_acoustics(wav, frame_samples=frame_samples)
    if len(rms) == 0:
        return rms
    speech_rms = rms * np.sqrt(speech_ratio + 1e-6)
    db = 20.0 * np.log10(speech_rms + 1e-7)
    floor_db = float(np.percentile(db, 20))
    peak_db = float(np.percentile(db, 92))
    dyn_thresh = max(-46.0, min(floor_db + 7.5, peak_db - 9.0))
    snr_score = 1.0 / (1.0 + np.exp(-0.45 * (db - dyn_thresh)))
    tonal_score = np.clip(1.0 - 1.35 * flatness, 0.0, 1.0)
    raw_prob = np.clip(snr_score * (0.45 + 0.55 * speech_ratio) * (0.4 + 0.6 * tonal_score), 0.0, 1.0)
    # 3-frame median-like smoothing
    if len(raw_prob) >= 3:
        kernel = np.array([0.25, 0.50, 0.25], dtype=np.float32)
        raw_prob = np.convolve(raw_prob, kernel, mode="same").astype(np.float32)
    return raw_prob


def _silero_frame_probs(wav: np.ndarray, model: Any) -> np.ndarray:
    """Compute exact 32ms frame speech probabilities using offline Silero VAD."""
    n_samples = len(wav)
    if n_samples == 0:
        return np.zeros(0, dtype=np.float32)
    n_frames = math.ceil(n_samples / SILERO_FRAME_SAMPLES)
    padded = np.zeros(n_frames * SILERO_FRAME_SAMPLES, dtype=np.float32)
    padded[:n_samples] = wav
    model.reset_states()
    probs = np.empty(n_frames, dtype=np.float32)
    tensor_all = torch.from_numpy(padded)
    with torch.inference_mode():
        for i in range(n_frames):
            chunk = tensor_all[i * SILERO_FRAME_SAMPLES : (i + 1) * SILERO_FRAME_SAMPLES]
            probs[i] = float(model(chunk, SAMPLE_RATE).item())
    model.reset_states()
    return probs


def _hysteresis_intervals(
    probs: np.ndarray,
    duration_sec: float,
    threshold: float,
    min_speech_ms: int,
    min_silence_ms: int,
    speech_pad_ms: int,
) -> list[tuple[float, float]]:
    """Convert 32ms frame probabilities into clean [start_sec, end_sec] speech intervals."""
    if len(probs) == 0 or duration_sec <= 0:
        return []
    frame_sec = SILERO_FRAME_SAMPLES / SAMPLE_RATE
    neg_threshold = max(0.15, threshold - 0.15)
    min_speech_frames = max(1, round((min_speech_ms / 1000.0) / frame_sec))
    min_silence_frames = max(1, round((min_silence_ms / 1000.0) / frame_sec))
    pad_sec = speech_pad_ms / 1000.0

    raw_segments: list[tuple[int, int]] = []
    triggered = False
    start_f = 0
    silence_count = 0

    for idx, p in enumerate(probs):
        if not triggered:
            if p >= threshold:
                triggered = True
                start_f = idx
                silence_count = 0
        else:
            if p < neg_threshold:
                silence_count += 1
                if silence_count >= min_silence_frames:
                    end_f = idx - silence_count + 1
                    if end_f - start_f >= min_speech_frames:
                        raw_segments.append((start_f, end_f))
                    triggered = False
                    silence_count = 0
            else:
                silence_count = 0

    if triggered:
        end_f = len(probs)
        if end_f - start_f >= min_speech_frames:
            raw_segments.append((start_f, end_f))

    # Apply padding and merge overlapping padded intervals
    merged: list[tuple[float, float]] = []
    for sf, ef in raw_segments:
        s_sec = max(0.0, sf * frame_sec - pad_sec)
        e_sec = min(duration_sec, ef * frame_sec + pad_sec)
        if e_sec <= s_sec:
            continue
        if merged and s_sec <= merged[-1][1] + 1e-4:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_sec))
        else:
            merged.append((s_sec, e_sec))
    return merged


def _split_long_interval(
    start_sec: float,
    end_sec: float,
    probs: np.ndarray,
    rms: np.ndarray,
    target_sec: float,
    max_sec: float,
) -> list[tuple[float, float]]:
    """Split any continuous speech interval > max_sec at lowest speech-prob/energy valleys."""
    pieces: list[tuple[float, float]] = []
    frame_sec = SILERO_FRAME_SAMPLES / SAMPLE_RATE
    cur = start_sec
    while end_sec - cur > max_sec:
        # Prefer splitting between [cur + 0.55*target_sec, cur + max_sec - 0.25]
        low_sec = cur + max(8.0, 0.55 * target_sec)
        high_sec = cur + max_sec - 0.20
        f0 = max(0, int(round(low_sec / frame_sec)))
        f1 = min(len(probs) - 1, int(round(high_sec / frame_sec)))
        if f1 <= f0:
            cut = min(end_sec, cur + target_sec)
        else:
            # Combined cost: low speechProb + low normalized RMS in a 3-frame valley
            sub_p = probs[f0 : f1 + 1]
            sub_r = rms[f0 : f1 + 1] / (float(np.max(rms[f0 : f1 + 1])) + 1e-8)
            score = 0.75 * sub_p + 0.25 * sub_r
            if len(score) >= 3:
                score = np.convolve(score, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            best_idx = f0 + int(np.argmin(score))
            cut = round(best_idx * frame_sec, 4)
            if cut <= cur + 1.0:
                cut = min(end_sec, cur + target_sec)
        pieces.append((cur, cut))
        cur = cut
    if end_sec - cur > 0.04:
        pieces.append((cur, end_sec))
    return pieces


class VadChunker:
    """16kHz speech-activity detector and pause-aware utterance chunker."""

    def __init__(self, config: VadConfig | None = None) -> None:
        self.config = config or VadConfig()
        self.silero_model: Any = None
        self.engine_name = "dsp-speechband-v2"
        if self.config.mode in ("auto", "silero"):
            try:
                import silero_vad

                self.silero_model = silero_vad.load_silero_vad(onnx=False)
                self.engine_name = "silero-vad-6.3-jit+speechband-v2"
            except Exception:
                if self.config.mode == "silero":
                    raise
                self.silero_model = None

    def analyze(
        self,
        wav: np.ndarray,
        window_book_start: float = 0.0,
        chapter_book_start: float = 0.0,
    ) -> dict[str, Any]:
        """Return fine-grained `vadSegments` and bounded `asrChunks` (`<= max_chunk_sec`)."""
        wav_f32 = np.asarray(wav, dtype=np.float32)
        duration_sec = len(wav_f32) / SAMPLE_RATE
        rms, speech_ratio, _ = _frame_acoustics(wav_f32)
        if self.silero_model is not None and self.config.mode != "dsp":
            probs = _silero_frame_probs(wav_f32, self.silero_model)
        else:
            probs = _dsp_speech_probs(wav_f32)

        intervals = _hysteresis_intervals(
            probs=probs,
            duration_sec=duration_sec,
            threshold=self.config.threshold,
            min_speech_ms=self.config.min_speech_ms,
            min_silence_ms=self.config.min_silence_ms,
            speech_pad_ms=self.config.speech_pad_ms,
        )

        frame_sec = SILERO_FRAME_SAMPLES / SAMPLE_RATE
        vad_segments: list[dict[str, Any]] = []
        for s_win, e_win in intervals:
            f0 = max(0, int(math.floor(s_win / frame_sec)))
            f1 = min(len(probs), max(f0 + 1, int(math.ceil(e_win / frame_sec))))
            seg_samples = wav_f32[int(round(s_win * SAMPLE_RATE)) : int(round(e_win * SAMPLE_RATE))]
            seg_rms = float(np.sqrt(np.mean(seg_samples * seg_samples) + 1e-12)) if len(seg_samples) else 0.0
            seg_dbfs = round(20.0 * math.log10(seg_rms + 1e-9), 2)
            b_start = round(window_book_start + s_win, 4)
            b_end = round(window_book_start + e_win, 4)
            vad_segments.append(
                {
                    "start": b_start,
                    "end": b_end,
                    "chapterStart": round(b_start - chapter_book_start, 4),
                    "chapterEnd": round(b_end - chapter_book_start, 4),
                    "windowStart": round(s_win, 4),
                    "windowEnd": round(e_win, 4),
                    "duration": round(e_win - s_win, 4),
                    "speechProb": round(float(np.mean(probs[f0:f1])), 4),
                    "maxSpeechProb": round(float(np.max(probs[f0:f1])), 4),
                    "rms": round(seg_rms, 5),
                    "dbfs": seg_dbfs,
                    "speechBandRatio": round(float(np.mean(speech_ratio[f0:f1])), 4),
                }
            )

        # Build bounded ASR chunks <= max_chunk_sec:
        # 1) Split any single long VAD interval > (max_chunk_sec - 2*pad) at valley
        inner_max = max(4.0, self.config.max_chunk_sec - 2.0 * self.config.chunk_pad_sec)
        inner_target = max(4.0, self.config.target_chunk_sec - 2.0 * self.config.chunk_pad_sec)
        atomic: list[tuple[float, float]] = []
        for s_win, e_win in intervals:
            if e_win - s_win > inner_max:
                atomic.extend(_split_long_interval(s_win, e_win, probs, rms, inner_target, inner_max))
            else:
                atomic.append((s_win, e_win))

        # 2) Group nearby speech intervals separated by <= merge_gap_sec while keeping total <= inner_target
        grouped: list[list[tuple[float, float]]] = []
        for s_win, e_win in atomic:
            if (
                grouped
                and (s_win - grouped[-1][-1][1]) <= self.config.merge_gap_sec
                and (e_win - grouped[-1][0][0]) <= inner_target
            ):
                grouped[-1].append((s_win, e_win))
            else:
                grouped.append([(s_win, e_win)])

        # 3) Add non-overlapping context padding (`chunk_pad_sec`) clamped at midpoints between chunks
        asr_chunks: list[dict[str, Any]] = []
        pad = self.config.chunk_pad_sec
        for idx, group in enumerate(grouped):
            raw_s = group[0][0]
            raw_e = group[-1][1]
            left_bound = 0.0 if idx == 0 else 0.5 * (grouped[idx - 1][-1][1] + raw_s)
            right_bound = duration_sec if idx + 1 == len(grouped) else 0.5 * (raw_e + grouped[idx + 1][0][0])
            c_s = max(left_bound, raw_s - pad)
            c_e = min(right_bound, raw_e + pad)
            if c_e - c_s > self.config.max_chunk_sec:
                c_e = c_s + self.config.max_chunk_sec
            f0 = max(0, int(math.floor(c_s / frame_sec)))
            f1 = min(len(probs), max(f0 + 1, int(math.ceil(c_e / frame_sec))))
            speech_dur = sum(b - a for a, b in group)
            b_start = round(window_book_start + c_s, 4)
            b_end = round(window_book_start + c_e, 4)
            asr_chunks.append(
                {
                    "chunkIndex": idx,
                    "start": b_start,
                    "end": b_end,
                    "chapterStart": round(b_start - chapter_book_start, 4),
                    "chapterEnd": round(b_end - chapter_book_start, 4),
                    "windowStart": round(c_s, 4),
                    "windowEnd": round(c_e, 4),
                    "duration": round(c_e - c_s, 4),
                    "speechDuration": round(speech_dur, 4),
                    "speechProb": round(float(np.mean(probs[f0:f1])), 4),
                    "maxSpeechProb": round(float(np.max(probs[f0:f1])), 4),
                }
            )

        return {
            "engine": self.engine_name,
            "sampleRate": SAMPLE_RATE,
            "duration": round(duration_sec, 4),
            "totalSpeechSeconds": round(sum(seg["duration"] for seg in vad_segments), 4),
            "vadSegments": vad_segments,
            "asrChunks": asr_chunks,
        }
