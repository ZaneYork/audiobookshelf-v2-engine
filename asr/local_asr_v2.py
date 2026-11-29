#!/usr/bin/env python3
"""L2 VAD-Segmented Local Offline ASR & Timestamp Pipeline (v2).

Fixes all three fatal v1 bugs:
1. Bug 1 (`VAD=False` on 60-180s BGM-heavy clips): Segments 16kHz audio via
   Silero VAD (+ speech-band energy/voicing fallback) into pause-bounded chunks
   (`<= 22s`) before ASR, stripping pure BGM intervals and eliminating long-clip
   SenseVoiceSmall / Paraformer hallucinations.
2. Bug 2 (Paraformer CIF `start < 0` / `end > dur` frame overhang): Installs
   verified `(alphas, peaks)` CIF fix and clamps benign LFR6 CIF frame overhang
   `start in [-0.15, 0)` -> `0.0` and `end in (dur, dur + 0.15]` -> `dur`,
   preserving token 0 (e.g. `"欢"` in `"欢迎收听"`) and terminal tokens with
   `alignmentValid=True, alignmentComplete=True`.
3. Bug 3 (99.63% failure rate in `local-ctc-align.py`): Completely eliminates
   cross-model SenseVoice greedy-argmax forced-alignment veto on Paraformer text.

Supports both Python library import (`LocalAsrV2Engine`) and CLI / JSONL modes.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import pathlib
import re
import socket
import subprocess
import sys
import time
from typing import Any

ASR_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_TOOLCHAIN_PATH = ASR_DIR.parent / "env" / "toolchain.json"
RUNTIME_CACHE_DIR = ASR_DIR / ".runtime-cache"
PIPELINE_VERSION = "local-asr-v2.0"
OVERHANG_TOLERANCE_SEC = 0.15


def _configure_offline_env(toolchain: dict[str, Any] | None = None) -> None:
    """Configure strict offline cache directories and PATH before importing FunASR."""
    RUNTIME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("ms", "hf", "torch", "numba", "xdg"):
        (RUNTIME_CACHE_DIR / sub).mkdir(parents=True, exist_ok=True)

    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        MODELSCOPE_CACHE=str(RUNTIME_CACHE_DIR / "ms"),
        HF_HOME=str(RUNTIME_CACHE_DIR / "hf"),
        TORCH_HOME=str(RUNTIME_CACHE_DIR / "torch"),
        NUMBA_CACHE_DIR=str(RUNTIME_CACHE_DIR / "numba"),
        XDG_CACHE_HOME=str(RUNTIME_CACHE_DIR / "xdg"),
    )
    if toolchain and toolchain.get("recommendedPathPrefix"):
        prefix = toolchain["recommendedPathPrefix"]
        cur = os.environ.get("PATH", "")
        if prefix not in cur:
            os.environ["PATH"] = f"{prefix}:{cur}"


class OfflineNetworkBlocker:
    """Blocks AF_INET / AF_INET6 socket connections during local ASR execution."""

    def __init__(self) -> None:
        self.refused_attempts: list[str] = []
        self._installed = False
        self._orig_connect = socket.socket.connect
        self._orig_connect_ex = socket.socket.connect_ex

    def install(self) -> None:
        if self._installed:
            return
        blocker = self

        def blocked_connect(sock: socket.socket, address: Any) -> Any:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                blocker.refused_attempts.append(f"connect:{address}")
                raise RuntimeError("Local ASR v2 offline policy: network access refused")
            return blocker._orig_connect(sock, address)

        def blocked_connect_ex(sock: socket.socket, address: Any) -> Any:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                blocker.refused_attempts.append(f"connect_ex:{address}")
                raise RuntimeError("Local ASR v2 offline policy: network access refused")
            return blocker._orig_connect_ex(sock, address)

        socket.socket.connect = blocked_connect  # type: ignore[assignment]
        socket.socket.connect_ex = blocked_connect_ex  # type: ignore[assignment]
        self._installed = True


NETWORK_BLOCKER = OfflineNetworkBlocker()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_toolchain(path: pathlib.Path = DEFAULT_TOOLCHAIN_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


TAG_RE = re.compile(r"<\|([^|]+)\|>")
CHAPTER_RE = re.compile(
    r"(?:第[零一二三四五六七八九十百千万两幺0-9]+|[零一二三四五六七八九十百千万两0-9]{2,})[集章回节话卷]|番外[零一二三四五六七八九十百0-9]*|最终章|楔子|后记"
)

INTRO_CUES = (
    "欢迎收听",
    "联合出品",
    "独家出品",
    "有声小说",
    "有声剧",
    "多人有声",
    "多人剧",
    "收听精彩内容",
    "第一时间收听",
    "欢迎订阅",
    "点击订阅",
    "点个订阅",
    "原著",
    "后期制作",
)

OUTRO_CUES = (
    "播讲完毕",
    "播完毕",
    "为您播讲",
    "感谢收听",
    "故事先讲到这",
    "先讲到这",
    "结算一下",
    "下集再见",
    "下集见",
    "下期见",
    "个人主页",
    "欢迎您来",
)

PROMO_CUES = (
    "新书上架",
    "上新书",
    "上新输",
    "新书",
    "已经上线",
    "听众朋友",
    "各位亲爱的",
    "大家好我是",
    "点订阅",
    "一下订阅",
    "点个订阅",
    "搜索",
    "评论区",
    "月卡",
    "满星好评",
    "点击我的头像",
    "订阅收听这张专辑",
    "听友圈",
    "年度主推",
    "爆款",
    "霸榜",
    "扮演者",
)

PROMO_CONTINUATION_CUES = (
    "主角",
    "爽文",
    "刺杀",
    "剧情",
    "这本",
    "书里",
    "本书",
    "专辑",
    "头像",
    "订阅",
    "搜索",
    "上线",
    "上架",
    "月卡",
    "评论区",
)

PROMO_OPENING_CUES = (
    "新书上架",
    "上新书",
    "上新输",
    "播讲完毕",
    "播完毕",
    "故事先讲到这",
    "最后再次感谢",
    "大家好我是",
)

GARBLED_ANCHOR_SUBSTRINGS = (
    "诡秘之处",
    "诡之",
    "爱潜水贼",
    "爱咸水",
    "宿命之魂",
    "大卫读书人",
    "必卫于书人",
    "黄客",
    "黄珂",
    "王珂",
    "狼哥",
    "王客",
    "上新输",
    "播完毕",
    "波奖",
    "波家",
    "郭家",
    "天佑群",
    "片佑群",
    "片友群",
    "挺有群",
    "不让降山",
    "搜索大兵",
    "憋不完毕",
    "鬼秘",
)

ALLOWED_REPEAT3 = {"哈", "嘿", "啪", "嗷", "啊", "哦", "嗯", "呜", "咚", "哒", "砰"}


def extract_tags_and_clean_text(raw_text: str) -> tuple[list[str], str]:
    tags = TAG_RE.findall(raw_text or "")
    cleaned = TAG_RE.sub("", raw_text or "").strip()
    return tags, cleaned


def has_stutter_or_garble(compact_text: str) -> bool:
    if not compact_text:
        return False
    if "\ufffd" in compact_text:
        return True
    # 3+ identical consecutive chars not in expressive interjections
    for m in re.finditer(r"(.)\1\1+", compact_text):
        ch = m.group(1)
        if ch not in ALLOWED_REPEAT3 and not ch.isdigit():
            return True
    # 2-char immediate repetition >= 3 times (e.g. 所所所所 / 的的的的)
    if re.search(r"(.{2})\1\1", compact_text):
        return True
    return False


def clamp_and_align_units(
    words: list[str] | None,
    timestamps_ms: list[list[float]] | None,
    chunk_duration: float,
    stage: str,
    chunk_vad_segments: list[dict[str, Any]] | None = None,
    overhang_tol: float = OVERHANG_TOLERANCE_SEC,
) -> dict[str, Any]:
    """Validate and clamp native CTC/CIF word timestamps within `[0.0, chunk_duration]`.

    Fixes Bug 2 by clamping benign LFR6 CIF frame overhangs:
      - `start in [-overhang_tol, 0.0)` -> `0.0` (preserving token 0, e.g. `"欢"`)
      - `end in (chunk_duration, chunk_duration + overhang_tol]` -> `chunk_duration`
    For Stage 1 (`sensevoice-small`), retains exact CTC peak onset `start` while
    extending 60ms spike `end` within the active VAD speech segment so sustained
    phrase-final vowels are not clipped early.
    """
    if not words and not timestamps_ms:
        return {
            "words": [],
            "alignmentValid": True,
            "alignmentComplete": True,
            "noSpeechDetected": True,
            "alignmentReason": None,
            "clampedLeadingUnits": 0,
            "clampedTerminalUnits": 0,
        }

    if (
        not isinstance(words, list)
        or not isinstance(timestamps_ms, list)
        or len(words) != len(timestamps_ms)
        or len(words) > 4000
    ):
        return {
            "words": [],
            "alignmentValid": False,
            "alignmentComplete": False,
            "noSpeechDetected": False,
            "alignmentReason": "missing-or-mismatched-words-timestamps",
            "clampedLeadingUnits": 0,
            "clampedTerminalUnits": 0,
        }

    n = len(words)
    raw_pairs: list[tuple[str, float, float]] = []
    clamped_leading = 0
    clamped_terminal = 0

    for w, pair in zip(words, timestamps_ms):
        if (
            not isinstance(w, str)
            or not w.strip()
            or len(w) > 100
            or not isinstance(pair, (list, tuple))
            or len(pair) != 2
        ):
            return {
                "words": [],
                "alignmentValid": False,
                "alignmentComplete": False,
                "noSpeechDetected": False,
                "alignmentReason": "invalid-alignment-unit",
                "clampedLeadingUnits": 0,
                "clampedTerminalUnits": 0,
            }
        s = float(pair[0]) / 1000.0
        e = float(pair[1]) / 1000.0
        if not (math.isfinite(s) and math.isfinite(e)):
            return {
                "words": [],
                "alignmentValid": False,
                "alignmentComplete": False,
                "noSpeechDetected": False,
                "alignmentReason": "nonfinite-timestamp",
                "clampedLeadingUnits": 0,
                "clampedTerminalUnits": 0,
            }
        if s < -overhang_tol or e > chunk_duration + overhang_tol or e <= s - 1e-6:
            return {
                "words": [],
                "alignmentValid": False,
                "alignmentComplete": False,
                "noSpeechDetected": False,
                "alignmentReason": "alignment-outside-tolerance",
                "clampedLeadingUnits": 0,
                "clampedTerminalUnits": 0,
            }
        raw_pairs.append((w.strip(), s, e))

    # Clamp into [0.0, chunk_duration] while preserving strict monotonicity and positive span
    min_span = min(0.015, max(0.002, chunk_duration / max(1, n * 4)))
    aligned: list[dict[str, Any]] = []
    prev_end = 0.0

    for idx, (tok, raw_s, raw_e) in enumerate(raw_pairs):
        s = raw_s
        e = raw_e
        if s < 0.0:
            s = 0.0
            clamped_leading += 1
        if e > chunk_duration:
            e = chunk_duration
            clamped_terminal += 1
        if s < prev_end - 0.06:
            return {
                "words": [],
                "alignmentValid": False,
                "alignmentComplete": False,
                "noSpeechDetected": False,
                "alignmentReason": "nonmonotonic-timestamps",
                "clampedLeadingUnits": clamped_leading,
                "clampedTerminalUnits": clamped_terminal,
            }
        if s < prev_end:
            s = prev_end
        # Ensure room for remaining tokens if crowded right at chunk_duration
        max_allowed_end = chunk_duration - (n - 1 - idx) * min_span
        if s > max_allowed_end - min_span:
            s = max(prev_end, max_allowed_end - min_span)
        if e <= s:
            e = min(chunk_duration, max(s + min_span, max_allowed_end))
        if e > max_allowed_end and idx < n - 1:
            e = max(s + min_span, max_allowed_end)

        # If SenseVoice CTC 60ms spike, extend syllable tail naturally within its VAD speech segment
        if stage == "sensevoice-small" and chunk_vad_segments:
            next_s = raw_pairs[idx + 1][1] if idx + 1 < n else chunk_duration
            next_s = max(e, min(chunk_duration, next_s))
            for vseg in chunk_vad_segments:
                vs, ve = vseg["chunkRelStart"], vseg["chunkRelEnd"]
                if vs - 0.08 <= s <= ve + 0.08:
                    natural_end = min(chunk_duration, next_s, ve, s + 0.38)
                    if natural_end > e:
                        e = natural_end
                    break

        if e <= s or s < 0.0 or e > chunk_duration + 1e-6:
            return {
                "words": [],
                "alignmentValid": False,
                "alignmentComplete": False,
                "noSpeechDetected": False,
                "alignmentReason": "degenerate-span-after-clamp",
                "clampedLeadingUnits": clamped_leading,
                "clampedTerminalUnits": clamped_terminal,
            }

        aligned.append(
            {
                "text": tok,
                "chunkStart": round(s, 4),
                "chunkEnd": round(e, 4),
                "rawChunkStart": round(raw_s, 4),
                "rawChunkEnd": round(raw_e, 4),
            }
        )
        prev_end = e

    return {
        "words": aligned,
        "alignmentValid": True,
        "alignmentComplete": True,
        "noSpeechDetected": False,
        "alignmentReason": None,
        "clampedLeadingUnits": clamped_leading,
        "clampedTerminalUnits": clamped_terminal,
    }


def decode_source_window(
    file_path: pathlib.Path | str,
    file_start: float,
    file_end: float,
    book_start: float,
    track_duration: float,
    ffmpeg_bin: str,
) -> tuple[Any, bytes, dict[str, Any]]:
    """Decode `[file_start, file_end]` directly to 16kHz mono s16le with exact sample clock."""
    import numpy as np

    src = pathlib.Path(file_path)
    if not src.is_file():
        raise FileNotFoundError(f"Audio source missing: {src}")
    req_dur = file_end - file_start
    if not (math.isfinite(file_start) and math.isfinite(file_end)) or file_start < -1e-6 or not (0.0 < req_dur <= 185.0):
        raise ValueError(f"Invalid source decode window [{file_start}, {file_end}]")
    file_start = max(0.0, file_start)
    expected_samples = max(1, round(req_dur * 16000))

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-nostdin",
        "-ss",
        f"{file_start:.6f}",
        "-t",
        f"{req_dur + 0.25:.6f}",
        "-i",
        str(src),
        "-map",
        "0:a:0",
        "-vn",
        "-af",
        f"aresample=16000,aformat=sample_fmts=s16:channel_layouts=mono,atrim=end_sample={expected_samples},asetpts=PTS-STARTPTS",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    pcm_bytes = proc.stdout
    if len(pcm_bytes) % 2 != 0:
        pcm_bytes = pcm_bytes[:-1]
    actual_samples = len(pcm_bytes) // 2
    actual_dur = actual_samples / 16000.0
    near_eof = file_end >= track_duration - 0.6

    if actual_samples == expected_samples:
        clock_status = "complete"
    elif actual_samples > 0 and near_eof and (expected_samples - actual_samples) <= round(0.8 * 16000):
        clock_status = "verified-source-eof"
    elif actual_samples > 0 and abs(actual_samples - expected_samples) <= 32:
        clock_status = "complete-within-2ms"
    else:
        clock_status = "short-read"

    wav_f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    clock = {
        "version": "decoded-source-sample-clock-v2",
        "sampleRate": 16000,
        "status": clock_status,
        "requestedFileRange": [round(file_start, 6), round(file_end, 6)],
        "requestedBookRange": [round(book_start, 6), round(book_start + req_dur, 6)],
        "expectedSamples": expected_samples,
        "actualSamples": actual_samples,
        "requestedDuration": round(req_dur, 6),
        "duration": round(actual_dur, 6),
        "bookStart": round(book_start, 6),
        "bookEnd": round(book_start + actual_dur, 6),
        "pcmSHA256": hashlib.sha256(pcm_bytes).hexdigest(),
    }
    return wav_f32, pcm_bytes, clock


class LocalAsrV2Engine:
    """Offline VAD-segmented two-stage FunASR engine (`sensevoice-small` -> `paraformer-zh`)."""

    def __init__(
        self,
        toolchain_path: pathlib.Path = DEFAULT_TOOLCHAIN_PATH,
        threads: int = 4,
        vad_mode: str = "auto",
        preload_paraformer: bool = False,
    ) -> None:
        self.toolchain = load_toolchain(toolchain_path)
        _configure_offline_env(self.toolchain)
        NETWORK_BLOCKER.install()

        import torch
        from cif_alignment import VERSION as CIF_VERSION, install as install_cif_fix
        from vad_chunker import VadChunker, VadConfig

        self.torch = torch
        self.threads = max(1, min(8, int(threads)))
        torch.set_num_threads(self.threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        with contextlib.redirect_stdout(sys.stderr):
            import funasr
            from funasr import AutoModel
            from funasr.models.paraformer import model as paraformer_module
            from funasr.utils import postprocess_utils

            self.cif_observations = install_cif_fix(paraformer_module, funasr.__version__, False)

        self.funasr = funasr
        self._AutoModel = AutoModel
        self.cif_version = CIF_VERSION

        # Hook sentence_postprocess once to capture exact (words, timestamps) pairs from Paraformer
        self._captured_post: list[tuple[list[str], list[list[float]]]] = []
        if not getattr(postprocess_utils, "_abs_v2_hooked", False):
            orig_post = postprocess_utils.sentence_postprocess
            captured_ref = self._captured_post

            def hooked_post(*args: Any, **kwargs: Any) -> Any:
                res = orig_post(*args, **kwargs)
                if len(res) == 3 and isinstance(res[1], list):
                    captured_ref.append((res[2], res[1]))
                return res

            postprocess_utils.sentence_postprocess = hooked_post
            postprocess_utils._abs_v2_hooked = True
            postprocess_utils._abs_v2_captured = captured_ref
        else:
            self._captured_post = postprocess_utils._abs_v2_captured

        self.ffmpeg_bin = self.toolchain["binaries"]["ffmpeg"]["path"]
        self.models_root = pathlib.Path(self.toolchain["models"]["modelsRoot"])
        self.sv_dir = pathlib.Path(self.toolchain["models"]["senseVoiceSmall"]["dir"])
        self.pf_dir = pathlib.Path(self.toolchain["models"]["paraformerZh"]["dir"])

        self.identities = {
            "sensevoice-small": self._verify_pinned_model("sensevoice-small", self.sv_dir),
            "paraformer-zh": self._verify_pinned_model("paraformer-zh", self.pf_dir),
        }

        self.vad = VadChunker(VadConfig(mode=vad_mode))
        self._sv_model: Any = None
        self._pf_model: Any = None
        self.cold_load_seconds: dict[str, float] = {}
        self._chunk_mem_cache: dict[tuple[str, str], dict[str, Any]] = {}

        self._ensure_model("sensevoice-small")
        if preload_paraformer:
            self._ensure_model("paraformer-zh")

    def _verify_pinned_model(self, stage: str, model_dir: pathlib.Path) -> dict[str, Any]:
        manifest_path = model_dir / "pinned-files.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        file_hashes: dict[str, str] = {}
        for row in manifest["files"]:
            fp = model_dir / row["file"]
            if not fp.is_file() or fp.stat().st_size != row["bytes"]:
                raise ValueError(f"Pinned model size mismatch: {fp}")
            digest = sha256_file(fp)
            if digest != row["sha256"]:
                raise ValueError(f"Pinned model SHA256 mismatch: {fp}")
            file_hashes[row["file"]] = digest
        ident = {
            "stage": stage,
            "repository": manifest["repository"],
            "revision": manifest["revision"],
            "funasrVersion": self.funasr.__version__,
            "torchVersion": self.torch.__version__,
            "alignmentPolicy": "sensevoice-vad-ctc-v2" if stage == "sensevoice-small" else self.cif_version,
            "pipelineVersion": PIPELINE_VERSION,
            "files": file_hashes,
        }
        ident["modelId"] = stage + "-v2-" + hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
        return ident

    def _ensure_model(self, stage: str) -> Any:
        if stage == "sensevoice-small":
            if self._sv_model is None:
                t0 = time.monotonic()
                with contextlib.redirect_stdout(sys.stderr):
                    self._sv_model = self._AutoModel(
                        model=str(self.sv_dir),
                        device="cpu",
                        ncpu=self.threads,
                        trust_remote_code=False,
                        disable_update=True,
                        disable_pbar=True,
                        log_level="ERROR",
                    )
                self.cold_load_seconds[stage] = round(time.monotonic() - t0, 4)
            return self._sv_model
        if stage == "paraformer-zh":
            if self._pf_model is None:
                t0 = time.monotonic()
                with contextlib.redirect_stdout(sys.stderr):
                    self._pf_model = self._AutoModel(
                        model=str(self.pf_dir),
                        device="cpu",
                        ncpu=self.threads,
                        trust_remote_code=False,
                        disable_update=True,
                        disable_pbar=True,
                        log_level="ERROR",
                    )
                self.cold_load_seconds[stage] = round(time.monotonic() - t0, 4)
            return self._pf_model
        raise ValueError(f"Unknown stage: {stage}")

    def _infer_chunk(
        self,
        chunk_wav: Any,
        stage: str,
        chunk_vad_segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        import numpy as np

        pcm_i16 = np.clip(chunk_wav * 32768.0, -32768, 32767).astype(np.int16).tobytes()
        chunk_hash = hashlib.sha256(pcm_i16).hexdigest()
        cache_key = (chunk_hash, stage)
        if cache_key in self._chunk_mem_cache:
            cached = dict(self._chunk_mem_cache[cache_key])
            cached["reusedFromMemory"] = True
            return cached

        model = self._ensure_model(stage)
        chunk_dur = len(chunk_wav) / 16000.0
        self._captured_post.clear()
        self.cif_observations.clear()

        t0 = time.monotonic()
        with contextlib.redirect_stdout(sys.stderr), self.torch.inference_mode():
            raw_list = model.generate(
                input=chunk_wav,
                language="zh",
                use_itn=False,
                output_timestamp=True,
                pred_timestamp=True,
                batch_size=1,
                disable_pbar=True,
            )
        wall_sec = time.monotonic() - t0
        raw = raw_list[0] if raw_list else {}

        tags, cleaned_text = extract_tags_and_clean_text(raw.get("text", ""))
        words = raw.get("words")
        timestamps = raw.get("timestamp")
        if words is None and stage == "paraformer-zh" and self._captured_post:
            words, timestamps = self._captured_post[-1]

        aligned = clamp_and_align_units(
            words=words,
            timestamps_ms=timestamps,
            chunk_duration=chunk_dur,
            stage=stage,
            chunk_vad_segments=chunk_vad_segments,
        )
        compact_text = "".join(w["text"] for w in aligned["words"])
        spaced_text = " ".join(w["text"] for w in aligned["words"])

        out = {
            "stage": stage,
            "chunkPcmSHA256": chunk_hash,
            "duration": round(chunk_dur, 4),
            "tags": tags,
            "rawText": raw.get("text", ""),
            "text": compact_text or re.sub(r"\s+", "", cleaned_text),
            "spacedText": spaced_text,
            "words": aligned["words"],
            "alignmentValid": aligned["alignmentValid"],
            "alignmentComplete": aligned["alignmentComplete"],
            "noSpeechDetected": aligned["noSpeechDetected"],
            "alignmentReason": aligned["alignmentReason"],
            "clampedLeadingUnits": aligned["clampedLeadingUnits"],
            "clampedTerminalUnits": aligned["clampedTerminalUnits"],
            "wallSeconds": round(wall_sec, 4),
            "reusedFromMemory": False,
        }
        self._chunk_mem_cache[cache_key] = out
        return out

    def _should_escalate_chunk(
        self,
        sv_res: dict[str, Any],
        chunk_info: dict[str, Any],
        chunk_vad_segs: list[dict[str, Any]],
        is_edge_critical: bool,
    ) -> list[str]:
        """Decide whether a Stage 1 (`sensevoice-small`) chunk should escalate to Stage 2 (`paraformer-zh`)."""
        reasons: list[str] = []
        if not sv_res["alignmentValid"]:
            reasons.append(f"stage1-alignment-invalid:{sv_res['alignmentReason']}")
            return reasons

        speech_dur = chunk_info["speechDuration"]
        max_prob = chunk_info["maxSpeechProb"]
        words = sv_res["words"]
        compact = sv_res["text"]

        if speech_dur >= 0.75 and max_prob >= 0.55 and len(words) == 0:
            reasons.append("empty-words-on-active-speech")
            return reasons

        if speech_dur >= 2.2 and max_prob >= 0.55:
            rate = len(compact) / max(0.1, speech_dur)
            if rate < 1.35:
                reasons.append(f"low-token-density:{rate:.2f}cps")
            elif rate > 9.5:
                reasons.append(f"excessive-token-burst:{rate:.2f}cps")

        if has_stutter_or_garble(compact):
            reasons.append("stutter-or-garbled-repetition")

        if "Event_UNK" in sv_res["tags"] and speech_dur >= 1.0 and len(words) < 3:
            reasons.append("event-unk-on-speech")

        # Check for timestamp gaps over active VAD speech segments
        for vseg in chunk_vad_segs:
            vdur = vseg["chunkRelEnd"] - vseg["chunkRelStart"]
            if vdur >= 1.35 and vseg["speechProb"] >= 0.52:
                overlapping = [
                    w
                    for w in words
                    if w["chunkEnd"] >= vseg["chunkRelStart"] - 0.10
                    and w["chunkStart"] <= vseg["chunkRelEnd"] + 0.10
                ]
                if not overlapping:
                    reasons.append("untranscribed-vad-speech-island")
                    break
                lead_gap = overlapping[0]["chunkStart"] - vseg["chunkRelStart"]
                tail_gap = vseg["chunkRelEnd"] - overlapping[-1]["chunkEnd"]
                if lead_gap > 1.65 or tail_gap > 1.65:
                    reasons.append("large-speech-edge-gap")
                    break
                for a, b in zip(overlapping, overlapping[1:]):
                    if b["chunkStart"] - a["chunkEnd"] > 2.1:
                        reasons.append("internal-timestamp-gap-over-speech")
                        break

        if is_edge_critical:
            for bad in GARBLED_ANCHOR_SUBSTRINGS:
                if bad in compact:
                    reasons.append(f"garbled-anchor-token:{bad}")
                    break
            if "BGM" in sv_res["tags"] and speech_dur >= 1.8:
                has_clean_cue = (
                    any(k in compact for k in INTRO_CUES)
                    or any(k in compact for k in OUTRO_CUES)
                    or bool(CHAPTER_RE.search(compact))
                )
                if not has_clean_cue and len(compact) < 18:
                    reasons.append("bgm-masked-short-edge-without-clear-cue")

        return reasons

    def transcribe_window_array(
        self,
        wav_f32: Any,
        window_book_start: float,
        chapter_book_start: float,
        kind: str = "intro",
        force_stage: str | None = None,
    ) -> dict[str, Any]:
        """Run VAD + two-stage chunked ASR on a decoded 16kHz float32 window array."""
        t_start = time.monotonic()
        vad_out = self.vad.analyze(
            wav_f32,
            window_book_start=window_book_start,
            chapter_book_start=chapter_book_start,
        )
        vad_segments = vad_out["vadSegments"]
        asr_chunks = vad_out["asrChunks"]
        n_chunks = len(asr_chunks)

        all_words: list[dict[str, Any]] = []
        chunk_records: list[dict[str, Any]] = []
        escalated_count = 0
        escalation_reasons_all: list[str] = []
        stages_used: set[str] = set()
        inference_wall_sec = 0.0
        reused_chunks = 0

        for idx, ch in enumerate(asr_chunks):
            s_samp = int(round(ch["windowStart"] * 16000))
            e_samp = int(round(ch["windowEnd"] * 16000))
            sub_wav = wav_f32[s_samp:e_samp]

            # Map VAD segments intersecting this chunk into chunk-relative seconds
            c_vsegs: list[dict[str, Any]] = []
            for vs in vad_segments:
                ov_s = max(ch["windowStart"], vs["windowStart"])
                ov_e = min(ch["windowEnd"], vs["windowEnd"])
                if ov_e - ov_s > 0.02:
                    c_vsegs.append(
                        {
                            "chunkRelStart": round(ov_s - ch["windowStart"], 4),
                            "chunkRelEnd": round(ov_e - ch["windowStart"], 4),
                            "speechProb": vs["speechProb"],
                        }
                    )

            is_edge_critical = (
                (kind == "intro" and (idx <= 2 or ch["chapterStart"] <= 35.0))
                or (kind == "outro" and (idx >= max(0, n_chunks - 3)))
            )

            if force_stage == "paraformer-zh":
                chosen = self._infer_chunk(sub_wav, "paraformer-zh", c_vsegs)
                inference_wall_sec += 0.0 if chosen["reusedFromMemory"] else chosen["wallSeconds"]
                reused_chunks += int(chosen["reusedFromMemory"])
                esc_reasons: list[str] = ["forced-stage2"]
                sv_diag = None
            else:
                sv_res = self._infer_chunk(sub_wav, "sensevoice-small", c_vsegs)
                inference_wall_sec += 0.0 if sv_res["reusedFromMemory"] else sv_res["wallSeconds"]
                reused_chunks += int(sv_res["reusedFromMemory"])
                esc_reasons = (
                    []
                    if force_stage == "sensevoice-small"
                    else self._should_escalate_chunk(sv_res, ch, c_vsegs, is_edge_critical)
                )
                sv_diag = {
                    "text": sv_res["text"],
                    "tags": sv_res["tags"],
                    "alignmentValid": sv_res["alignmentValid"],
                    "wordCount": len(sv_res["words"]),
                }
                chosen = sv_res
                if esc_reasons:
                    pf_res = self._infer_chunk(sub_wav, "paraformer-zh", c_vsegs)
                    inference_wall_sec += 0.0 if pf_res["reusedFromMemory"] else pf_res["wallSeconds"]
                    reused_chunks += int(pf_res["reusedFromMemory"])
                    escalated_count += 1
                    escalation_reasons_all.extend(esc_reasons)
                    # Prefer Paraformer when valid and non-degenerate
                    pf_ok = pf_res["alignmentValid"] and (
                        not sv_res["alignmentValid"]
                        or (len(pf_res["words"]) > 0 and not has_stutter_or_garble(pf_res["text"]))
                    )
                    if pf_ok:
                        chosen = pf_res
                        # Carry over SenseVoice acoustic tags (e.g. BGM/Speech) as diagnostic metadata
                        chosen = {**chosen, "tags": sv_res["tags"]}

            stages_used.add(chosen["stage"])
            chunk_win_start = ch["windowStart"]
            for w in chosen["words"]:
                win_s = round(chunk_win_start + w["chunkStart"], 4)
                win_e = round(chunk_win_start + w["chunkEnd"], 4)
                book_s = round(window_book_start + win_s, 4)
                book_e = round(window_book_start + win_e, 4)
                # Guard cross-chunk strict monotonicity
                if all_words and book_s < all_words[-1]["end"]:
                    book_s = all_words[-1]["end"]
                    win_s = round(book_s - window_book_start, 4)
                    if book_e <= book_s:
                        book_e = round(book_s + 0.015, 4)
                        win_e = round(book_e - window_book_start, 4)
                all_words.append(
                    {
                        "text": w["text"],
                        "start": book_s,
                        "end": book_e,
                        "chapterStart": round(book_s - chapter_book_start, 4),
                        "chapterEnd": round(book_e - chapter_book_start, 4),
                        "windowStart": win_s,
                        "windowEnd": win_e,
                        "stage": chosen["stage"],
                        "chunkIndex": idx,
                    }
                )

            chunk_records.append(
                {
                    **ch,
                    "stageUsed": chosen["stage"],
                    "escalated": bool(esc_reasons),
                    "escalationReasons": esc_reasons,
                    "tags": chosen["tags"],
                    "text": chosen["text"],
                    "wordCount": len(chosen["words"]),
                    "alignmentValid": chosen["alignmentValid"],
                    "clampedLeadingUnits": chosen["clampedLeadingUnits"],
                    "clampedTerminalUnits": chosen["clampedTerminalUnits"],
                    "wallSeconds": chosen["wallSeconds"],
                    "reusedFromMemory": chosen["reusedFromMemory"],
                    "stage1Diagnostic": sv_diag,
                }
            )

        all_chunks_valid = all(c["alignmentValid"] for c in chunk_records)
        if not stages_used:
            stage_summary = "vad-no-speech"
        elif len(stages_used) == 1:
            stage_summary = next(iter(stages_used))
        else:
            stage_summary = "hybrid-sv+pf"

        compact_full = "".join(w["text"] for w in all_words)
        spaced_full = " ".join(w["text"] for w in all_words)
        total_wall = time.monotonic() - t_start

        return {
            "pipelineVersion": PIPELINE_VERSION,
            "realInference": True,
            "pythonNetworkAccessBlocked": True,
            "networkConnectionAttemptsRefused": len(NETWORK_BLOCKER.refused_attempts),
            "stageUsed": stage_summary,
            "escalatedChunks": escalated_count,
            "escalationReasons": escalation_reasons_all,
            "alignmentValid": all_chunks_valid,
            "alignmentComplete": all_chunks_valid,
            "noSpeechDetected": len(all_words) == 0,
            "alignmentReason": None if all_chunks_valid else "chunk-alignment-failed",
            "ctcForcedAlignVetoUsed": False,
            "timestampCoordinateSystem": "book-seconds in start/end, chapter-relative in chapterStart/chapterEnd, window-relative in windowStart/windowEnd",
            "start": round(window_book_start, 4),
            "end": round(window_book_start + vad_out["duration"], 4),
            "duration": vad_out["duration"],
            "text": compact_full,
            "spacedText": spaced_full,
            "words": all_words,
            "vadEngine": vad_out["engine"],
            "totalSpeechSeconds": vad_out["totalSpeechSeconds"],
            "vadSegments": vad_segments,
            "asrChunks": chunk_records,
            "modelIdentities": self.identities,
            "resource": {
                "totalWallSeconds": round(total_wall, 4),
                "asrInferenceWallSeconds": round(inference_wall_sec, 4),
                "reusedChunksFromMemory": reused_chunks,
            },
        }

    @staticmethod
    def _needs_window_expansion(
        window_result: dict[str, Any],
        kind: str,
        horizon_sec: float,
        chapter_start: float,
        chapter_end: float,
    ) -> str | None:
        """Determine whether the interior chapter horizon `horizon_sec` (`30 -> 60 -> 90 -> 160`) must expand."""
        chapter_dur = chapter_end - chapter_start
        if horizon_sec >= min(160.0, chapter_dur - 1e-3):
            return None

        words = window_result["words"]
        if kind == "intro":
            interior_words = [w for w in words if w["chapterStart"] >= -0.05]
            compact = "".join(w["text"] for w in interior_words)
            # 1) Almost no speech in initial 30s -> check up to 60s in case of long opening music
            if len(interior_words) < 6 and horizon_sec < 60.0:
                return "sparse-initial-speech-check-60s"

            has_intro_or_promo = any(k in compact for k in INTRO_CUES) or any(k in compact for k in PROMO_CUES)
            has_promo = any(k in compact for k in PROMO_CUES)
            # Also check cross-chapter words just before chapter_start in case an M4B intro started pre-boundary
            full_compact = window_result["text"]
            if not has_intro_or_promo and any(k in full_compact for k in PROMO_CUES):
                has_intro_or_promo = True
                has_promo = True

            if not has_intro_or_promo:
                return None

            # Find last cue position in chapter-relative seconds
            tail_slice = "".join(
                w["text"] for w in interior_words if w["chapterStart"] >= horizon_sec - 11.0
            )
            tail_has_cue = any(k in tail_slice for k in INTRO_CUES) or any(k in tail_slice for k in PROMO_CUES)
            chapter_match = CHAPTER_RE.search(compact)

            if tail_has_cue:
                if horizon_sec < 60.0:
                    return "intro-or-promo-active-near-30s-edge"
                if has_promo and horizon_sec < 160.0:
                    return f"long-intro-promo-active-near-{int(horizon_sec)}s-edge"

            # General safety rule: if a studio intro appeared in [0..30s] and no chapter/section
            # announcement has been spoken yet (e.g. post-intro character quote or promo), expand to 60s
            if horizon_sec < 60.0 and any(k in compact for k in INTRO_CUES) and not chapter_match:
                return "intro-without-chapter-marker-at-30s"

            # If promo cues appeared (e.g. 番外一百日 ~108s 中宋 promo) and no chapter/title announcement yet
            if has_promo and not chapter_match:
                if horizon_sec < 60.0:
                    return f"intro-promo-without-chapter-transition-at-{int(horizon_sec)}s"
                post_30_slice = "".join(
                    w["text"] for w in interior_words if w["chapterStart"] >= 28.0
                )
                if (
                    not post_30_slice
                    or any(k in post_30_slice for k in PROMO_CUES)
                    or any(k in post_30_slice for k in PROMO_CONTINUATION_CUES)
                ):
                    return f"intro-promo-without-chapter-transition-at-{int(horizon_sec)}s"

            # If chapter marker is right at the very end of the window (< 4s of body after it), expand once to 60s
            if chapter_match and horizon_sec < 60.0:
                # Estimate characters after chapter marker
                after_chars = len(compact) - chapter_match.end()
                if after_chars < 10:
                    return "chapter-marker-near-30s-boundary-confirm-body"

            return None

        # kind == "outro"
        interior_words = [w for w in words if w["start"] <= chapter_end + 0.05]
        compact = "".join(w["text"] for w in interior_words)
        if len(interior_words) < 6 and horizon_sec < 60.0:
            return "sparse-tail-speech-check-60s"

        has_outro = any(k in compact for k in OUTRO_CUES)
        has_promo = any(k in compact for k in PROMO_CUES)
        if not has_outro and not has_promo:
            return None

        head_cutoff = chapter_end - horizon_sec + 12.0
        head_slice = "".join(w["text"] for w in interior_words if w["start"] <= head_cutoff)
        head_has_cue = any(k in head_slice for k in OUTRO_CUES) or any(k in head_slice for k in PROMO_CUES)

        if head_has_cue:
            if horizon_sec < 60.0:
                return "outro-or-promo-active-near-30s-head"
            if has_promo and horizon_sec < 160.0:
                return f"long-outro-promo-active-near-{int(horizon_sec)}s-head"

        # Crucial trailer check (e.g. 深夜书屋 1564 ~103s 中宋 trailer & 大魏 1039 ~70s 不让江山 trailer):
        # If commercial promo cues exist near the tail, ensure we have reached the promo opening cue
        # with clean non-promo story/postscript speech before it!
        if has_promo:
            has_opening = any(k in compact for k in PROMO_OPENING_CUES)
            if not has_opening and horizon_sec < 160.0:
                return f"tail-promo-missing-opening-anchor-at-{int(horizon_sec)}s"
            if has_opening and head_has_cue and horizon_sec < 160.0:
                return f"tail-promo-opening-too-close-to-left-edge-at-{int(horizon_sec)}s"

        return None

    def transcribe_edge(
        self,
        unit: dict[str, Any],
        kind: str,
        book_id: str = "",
        book_title: str = "",
        cross_boundary_pad_sec: float = 30.0,
        horizons: tuple[float, ...] = (30.0, 60.0, 90.0, 160.0),
    ) -> dict[str, Any]:
        """Decode and transcribe an `intro` or `outro` edge with progressive windowing and M4B cross-boundary support."""
        part = unit["parts"][0]
        file_path = part["filePath"]
        track_start = float(part["trackStartOffset"])
        track_dur = float(part["trackDuration"])
        track_end = track_start + track_dur

        ch_start = float(unit["start"]) if "start" in unit else float(unit["chapterStart"])
        ch_end = float(unit["end"]) if "end" in unit else float(unit["chapterEnd"])
        ch_dur = ch_end - ch_start

        is_m4b_shared_track = track_dur > ch_dur + 10.0

        window_history: list[dict[str, Any]] = []
        final_result: dict[str, Any] | None = None
        final_clock: dict[str, Any] | None = None
        cumulative_decode_sec = 0.0
        cumulative_wall_sec = 0.0
        t_edge0 = time.monotonic()

        for h_idx, raw_horizon in enumerate(horizons):
            horizon = min(float(raw_horizon), ch_dur, 180.0)
            if kind == "intro":
                pre_book = max(track_start, ch_start - cross_boundary_pad_sec) if is_m4b_shared_track else ch_start
                post_book = min(ch_end, ch_start + horizon)
            elif kind == "outro":
                pre_book = max(ch_start, ch_end - horizon)
                post_book = min(track_end, ch_end + cross_boundary_pad_sec) if is_m4b_shared_track else ch_end
            else:
                raise ValueError(f"Unsupported edge kind: {kind}")

            # Enforce ffmpeg decode <= 180s
            if post_book - pre_book > 180.0:
                if kind == "intro":
                    post_book = pre_book + 180.0
                else:
                    pre_book = post_book - 180.0

            f_start = pre_book - track_start
            f_end = post_book - track_start

            t_dec = time.monotonic()
            wav_f32, _, clock = decode_source_window(
                file_path=file_path,
                file_start=f_start,
                file_end=f_end,
                book_start=pre_book,
                track_duration=track_dur,
                ffmpeg_bin=self.ffmpeg_bin,
            )
            cumulative_decode_sec += time.monotonic() - t_dec

            win_res = self.transcribe_window_array(
                wav_f32=wav_f32,
                window_book_start=pre_book,
                chapter_book_start=ch_start,
                kind=kind,
            )
            final_result = win_res
            final_clock = clock

            expand_reason = None
            if h_idx + 1 < len(horizons) and horizon < ch_dur - 1e-3:
                expand_reason = self._needs_window_expansion(
                    window_result=win_res,
                    kind=kind,
                    horizon_sec=horizon,
                    chapter_start=ch_start,
                    chapter_end=ch_end,
                )

            window_history.append(
                {
                    "horizonSeconds": round(horizon, 3),
                    "bookRange": [round(pre_book, 4), round(pre_book + clock["duration"], 4)],
                    "duration": clock["duration"],
                    "wordCount": len(win_res["words"]),
                    "stageUsed": win_res["stageUsed"],
                    "escalatedChunks": win_res["escalatedChunks"],
                    "expandReason": expand_reason,
                }
            )
            if not expand_reason:
                break

        assert final_result is not None and final_clock is not None
        cumulative_wall_sec = time.monotonic() - t_edge0
        is_cross = (
            (kind == "intro" and final_result["start"] < ch_start - 0.05)
            or (kind == "outro" and final_result["end"] > ch_end + 0.05)
        )

        return {
            "bookId": book_id or unit.get("bookId", ""),
            "bookTitle": book_title or unit.get("bookTitle", ""),
            "unitId": unit["unitId"],
            "chapterId": unit["chapterId"],
            "chapterIndex": unit.get("index", unit.get("chapterIndex", 0)),
            "title": unit.get("title", ""),
            "kind": kind,
            "chapterStart": round(ch_start, 6),
            "chapterEnd": round(ch_end, 6),
            "chapterDuration": round(ch_dur, 6),
            "isM4bSharedTrack": is_m4b_shared_track,
            "isCrossChapterWindow": is_cross,
            "chapterBoundaryBookSec": round(ch_start if kind == "intro" else ch_end, 6),
            "sourceFile": {
                "fileId": part["fileId"],
                "filename": part["filename"],
                "filePath": part["filePath"],
                "trackStartOffset": part["trackStartOffset"],
                "trackDuration": part["trackDuration"],
            },
            "sourceClock": final_clock,
            "windowHistory": window_history,
            **final_result,
            "edgeResource": {
                "edgeWallSeconds": round(cumulative_wall_sec, 4),
                "ffmpegDecodeWallSeconds": round(cumulative_decode_sec, 4),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain", type=pathlib.Path, default=DEFAULT_TOOLCHAIN_PATH)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--vad-mode", choices=["auto", "silero", "dsp"], default="auto")
    parser.add_argument("--source", type=pathlib.Path, help="Audio file path for single-window CLI run")
    parser.add_argument("--file-start", type=float, default=0.0)
    parser.add_argument("--file-end", type=float, default=30.0)
    parser.add_argument("--book-start", type=float, default=0.0)
    parser.add_argument("--chapter-start", type=float, default=0.0)
    parser.add_argument("--track-duration", type=float, default=1e9)
    parser.add_argument("--kind", choices=["intro", "outro"], default="intro")
    parser.add_argument("--jsonl-worker", action="store_true", help="Run persistent stdin/stdout JSONL worker")
    args = parser.parse_args()

    engine = LocalAsrV2Engine(
        toolchain_path=args.toolchain,
        threads=args.threads,
        vad_mode=args.vad_mode,
    )

    if args.jsonl_worker:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req: dict[str, Any] = {}
            try:
                req = json.loads(line)
                if req.get("op") == "identity":
                    print(
                        json.dumps(
                            {
                                "requestId": req.get("requestId"),
                                "pipelineVersion": PIPELINE_VERSION,
                                "identities": engine.identities,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                    continue
                if "unit" in req:
                    res = engine.transcribe_edge(
                        unit=req["unit"],
                        kind=req["kind"],
                        book_id=req.get("bookId", ""),
                        book_title=req.get("bookTitle", ""),
                    )
                else:
                    wav_f32, _, clock = decode_source_window(
                        file_path=req["filePath"],
                        file_start=float(req["fileStart"]),
                        file_end=float(req["fileEnd"]),
                        book_start=float(req.get("bookStart", req["fileStart"])),
                        track_duration=float(req.get("trackDuration", 1e9)),
                        ffmpeg_bin=engine.ffmpeg_bin,
                    )
                    res = engine.transcribe_window_array(
                        wav_f32=wav_f32,
                        window_book_start=float(req.get("bookStart", req["fileStart"])),
                        chapter_book_start=float(req.get("chapterStart", req.get("bookStart", 0.0))),
                        kind=req.get("kind", "intro"),
                        force_stage=req.get("forceStage"),
                    )
                    res["sourceClock"] = clock
                res["requestId"] = req.get("requestId")
                print(json.dumps(res, ensure_ascii=False), flush=True)
            except Exception as exc:
                print(
                    json.dumps(
                        {"requestId": req.get("requestId"), "error": f"{type(exc).__name__}: {exc}"},
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        return

    if not args.source:
        parser.error("Provide --source or --jsonl-worker")

    wav_f32, _, clock = decode_source_window(
        file_path=args.source,
        file_start=args.file_start,
        file_end=args.file_end,
        book_start=args.book_start,
        track_duration=args.track_duration,
        ffmpeg_bin=engine.ffmpeg_bin,
    )
    out = engine.transcribe_window_array(
        wav_f32=wav_f32,
        window_book_start=args.book_start,
        chapter_book_start=args.chapter_start,
        kind=args.kind,
    )
    out["sourceClock"] = clock
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
