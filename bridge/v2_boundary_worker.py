#!/usr/bin/env python3
"""Low-priority persistent JSON-lines Python worker bridging Node.js ABS Server to v2 Boundary Engine.

Wraps verified Phase 1 `acoustic/`, `asr/`, and `engine/` modules behind clean JSONL operations:
- `ping` / `identity`: Engine/ASR versions, SHA256-verified FunASR model identities, ffmpeg, offline guard.
- `recognize_book`: Full 3-tier pipeline (L1 multi-cluster acoustic -> L2 VAD-segmented ASR -> L3 rules,
  chapter-announcement guard, complete-block promo handler, BGM envelope, M4B drift split, `none` detector)
  storing compact single-file per-book state `{cacheDir}/v2-book-cache-<hash>.json`.
- `assist_chapter`: Cached or on-demand v2 VAD-ASR transcript + book-absolute word timestamps + VAD segments.
- `match_rules`: Fast (`<100ms`) compilation & evaluation of album rules (`syllables`/`han-pattern`/`pinyin`/`text`)
  + instant single-edge human reference propagation (both L3 text + L1 acoustic slice) and withdrawal.
- `induce_prompt`: Builds 1-shot cluster LLM prompt payload & validates LLM-proposed rules offline.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

BRIDGE_DIR = pathlib.Path(__file__).resolve().parent
V2_ROOT = BRIDGE_DIR.parent
for p_str in (str(V2_ROOT), str(V2_ROOT / "asr")):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

BRIDGE_VERSION = "v2-boundary-worker-2.0"
DEFAULT_TOOLCHAIN_PATH = V2_ROOT / "env" / "toolchain.json"
BRIDGE_RUNTIME_DIR = BRIDGE_DIR / ".runtime-cache"
MEL40_SCRATCH_DIR = BRIDGE_RUNTIME_DIR / "mel40"
PHASE1_ASR_EDGES_DIR = V2_ROOT / "asr" / "cache" / "edges"
PHASE1_L1_PATH = V2_ROOT / "acoustic" / "l1-6books.json"


def _setup_environment(
    toolchain: dict[str, Any],
    ffmpeg_override: str | None = None,
    nice_level: int = 10,
) -> str:
    BRIDGE_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    MEL40_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("ms", "hf", "torch", "numba", "xdg"):
        (BRIDGE_RUNTIME_DIR / sub).mkdir(parents=True, exist_ok=True)

    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        MODELSCOPE_CACHE=str(BRIDGE_RUNTIME_DIR / "ms"),
        HF_HOME=str(BRIDGE_RUNTIME_DIR / "hf"),
        TORCH_HOME=str(BRIDGE_RUNTIME_DIR / "torch"),
        NUMBA_CACHE_DIR=str(BRIDGE_RUNTIME_DIR / "numba"),
        XDG_CACHE_HOME=str(BRIDGE_RUNTIME_DIR / "xdg"),
    )

    path_parts: list[str] = []
    if ffmpeg_override:
        ff_dir = str(pathlib.Path(ffmpeg_override).resolve().parent)
        path_parts.append(ff_dir)
    if toolchain.get("recommendedPathPrefix"):
        path_parts.append(str(toolchain["recommendedPathPrefix"]))
    cur_path = os.environ.get("PATH", "")
    os.environ["PATH"] = ":".join([*path_parts, cur_path])

    if hasattr(os, "nice") and nice_level > 0:
        try:
            cur_nice = os.nice(0)
            if cur_nice < nice_level:
                os.nice(nice_level - cur_nice)
        except OSError:
            pass

    ffmpeg_bin = ffmpeg_override or toolchain["binaries"]["ffmpeg"]["path"]
    os.environ["FFMPEG_PATH"] = ffmpeg_bin
    return ffmpeg_bin


def _select_stratified_probe_units(units: list[dict[str, Any]], count: int = 16) -> list[dict[str, Any]]:
    """Deterministically pick `count` chapters spanning the full book (always including first 2, middle & last 2)."""
    n = len(units)
    if n <= count:
        return list(units)
    idxs: set[int] = {0, 1, n // 2, n - 2, n - 1}
    interior_need = max(0, count - len(idxs))
    if interior_need > 0 and n > 5:
        for i in range(1, interior_need + 1):
            pos = int(round(2 + (i * (n - 5)) / (interior_need + 1)))
            pos = max(2, min(n - 3, pos))
            while pos in idxs and pos < n - 3:
                pos += 1
            while pos in idxs and pos > 2:
                pos -= 1
            idxs.add(pos)
    return [units[i] for i in sorted(idxs)]


def _sha256_str(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write_json_0600(path: pathlib.Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{time.monotonic_ns()}")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
    except Exception:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    os.replace(tmp, path)


def _normalize_book_payload(raw_book: dict[str, Any]) -> dict[str, Any]:
    """Normalize ABS Server or benchmark book payload into canonical `book` dict."""
    book_id = str(raw_book.get("bookId") or raw_book.get("id") or "")
    if not book_id:
        raise ValueError("book.bookId is required")
    title = str(raw_book.get("title") or "")
    asset_rev = str(raw_book.get("assetRevision") or "")

    raw_tracks = raw_book.get("tracks") or []
    tracks: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_tracks):
        t_path = t.get("path") or (t.get("metadata") or {}).get("path") or t.get("filePath") or ""
        t_fname = t.get("filename") or (t.get("metadata") or {}).get("filename") or pathlib.Path(t_path).name
        tracks.append(
            {
                "index": int(t.get("index", idx + 1)),
                "ino": str(t.get("ino") or t.get("fileId") or idx + 1),
                "startOffset": float(t.get("startOffset", 0.0)),
                "duration": float(t.get("duration", 0.0)),
                "path": str(t_path),
                "filename": str(t_fname),
            }
        )

    track_by_id = {t["ino"]: t for t in tracks}
    raw_units = raw_book.get("units") or raw_book.get("chapters") or []
    units: list[dict[str, Any]] = []
    for idx, u in enumerate(raw_units):
        uid = str(u.get("unitId") or u.get("id") or "")
        cid = str(u.get("chapterId") or u.get("id") or uid)
        u_start = float(u["start"] if "start" in u else u["chapterStart"])
        u_end = float(u["end"] if "end" in u else u["chapterEnd"])
        u_dur = u_end - u_start
        raw_parts = u.get("parts") or []
        parts: list[dict[str, Any]] = []
        for p in raw_parts:
            fid = str(p.get("fileId") or "")
            tr_obj = p.get("track") or {}
            tr_meta = tr_obj.get("metadata") or {}
            tr_fallback = track_by_id.get(fid, {})
            fpath = str(p.get("filePath") or tr_meta.get("path") or tr_fallback.get("path") or "")
            fname = str(
                p.get("filename")
                or tr_meta.get("filename")
                or tr_fallback.get("filename")
                or pathlib.Path(fpath).name
            )
            p_start = float(p.get("start", u_start))
            p_end = float(p.get("end", u_end))
            f_start = float(p.get("fileStart", 0.0))
            f_end = float(p.get("fileEnd", f_start + (p_end - p_start)))
            t_offset = float(
                p["trackStartOffset"]
                if "trackStartOffset" in p
                else tr_obj.get("startOffset", tr_fallback.get("startOffset", p_start - f_start))
            )
            t_dur = float(
                p["trackDuration"]
                if "trackDuration" in p
                else tr_obj.get("duration", tr_fallback.get("duration", max(f_end, p_end - t_offset)))
            )
            parts.append(
                {
                    "fileId": fid or str(tr_fallback.get("ino") or "1"),
                    "filePath": fpath,
                    "filename": fname,
                    "trackStartOffset": t_offset,
                    "trackDuration": t_dur,
                    "start": p_start,
                    "end": p_end,
                    "fileStart": f_start,
                    "fileEnd": f_end,
                }
            )
        units.append(
            {
                "index": int(u.get("index", u.get("chapterIndex", idx))),
                "unitId": uid,
                "chapterId": cid,
                "version": str(u.get("version") or ""),
                "metadataId": u.get("metadataId", idx),
                "kind": str(u.get("kind") or "chapter"),
                "title": str(u.get("title") or ""),
                "start": u_start,
                "end": u_end,
                "duration": u_dur,
                "eligible": bool(u.get("eligible", u_dur >= 20.0)),
                "parts": parts,
            }
        )

    geom_rev = str(
        raw_book.get("geometryRevision")
        or _sha256_str([[u["unitId"], round(u["start"], 4), round(u["end"], 4)] for u in units])[:32]
    )
    total_dur = float(
        raw_book.get("duration")
        or (max((u["end"] for u in units), default=0.0))
    )
    return {
        "bookId": book_id,
        "title": title,
        "assetRevision": asset_rev,
        "geometryRevision": geom_rev,
        "duration": total_dur,
        "tracks": tracks,
        "units": units,
    }


def _public_rule_dict(rule: Any, version: int = 1) -> dict[str, Any]:
    return {
        "id": rule.id,
        "name": rule.name,
        "kind": rule.kind,
        "mode": rule.mode,
        "expression": rule.expression,
        "maxGapSyllables": rule.max_gap,
        "allowM4bDrift": rule.allow_m4b_drift,
        "isPartialDriftSuffix": rule.is_partial_drift_suffix,
        "priority": rule.priority,
        "version": version,
    }


class BoundaryWorkerV2:
    """Stateful low-priority worker wrapping Phase 1 `acoustic`, `asr`, and `engine`."""

    def __init__(
        self,
        toolchain_path: pathlib.Path = DEFAULT_TOOLCHAIN_PATH,
        models_root_override: pathlib.Path | None = None,
        ffmpeg_override: str | None = None,
        threads: int = 4,
        nice_level: int = 10,
    ) -> None:
        self.toolchain_path = toolchain_path
        self.toolchain = json.loads(toolchain_path.read_text(encoding="utf-8"))
        self.ffmpeg_bin = _setup_environment(self.toolchain, ffmpeg_override, nice_level)
        self.threads = max(1, min(8, int(threads)))

        with contextlib.redirect_stdout(sys.stderr):
            from local_asr_v2 import NETWORK_BLOCKER, PIPELINE_VERSION
            from engine import ENGINE_VERSION

            NETWORK_BLOCKER.install()
            self.network_blocker = NETWORK_BLOCKER
            self.asr_pipeline_version = PIPELINE_VERSION
            self.engine_version = ENGINE_VERSION

        self.models_root = models_root_override or pathlib.Path(self.toolchain["models"]["modelsRoot"])
        self.sv_dir = self.models_root / "FunAudioLLM-SenseVoiceSmall"
        self.pf_dir = self.models_root / "funasr-paraformer-zh"

        self.model_manifests = {
            "sensevoice-small": self._verify_pinned_manifest("sensevoice-small", self.sv_dir),
            "paraformer-zh": self._verify_pinned_manifest("paraformer-zh", self.pf_dir),
        }
        self.combined_model_id = "v2-engine-" + _sha256_str(
            {
                "bridge": BRIDGE_VERSION,
                "engine": self.engine_version,
                "asr": self.asr_pipeline_version,
                "models": self.model_manifests,
            }
        )[:24]

        self._asr_engine: Any = None
        self._phase1_l1_cache: dict[str, Any] | None = None
        self._human_acoustic_mem_cache: dict[str, Any] = {}

    def _verify_pinned_manifest(self, stage: str, model_dir: pathlib.Path) -> dict[str, Any]:
        manifest_file = model_dir / "pinned-files.json"
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        files_meta: dict[str, str] = {}
        for row in manifest["files"]:
            fp = model_dir / row["file"]
            if not fp.is_file() or fp.stat().st_size != row["bytes"]:
                raise ValueError(f"Pinned model size mismatch: {fp}")
            digest = _sha256_file(fp)
            if digest != row["sha256"]:
                raise ValueError(f"Pinned model SHA256 mismatch: {fp}")
            files_meta[row["file"]] = digest
        model_id = stage + "-v2-" + _sha256_str({"repo": manifest["repository"], "rev": manifest["revision"], "files": files_meta})[:16]
        return {
            "stage": stage,
            "modelId": model_id,
            "repository": manifest["repository"],
            "revision": manifest["revision"],
            "sha256Verified": True,
        }

    def _get_asr_engine(self) -> Any:
        if self._asr_engine is None:
            with contextlib.redirect_stdout(sys.stderr):
                from local_asr_v2 import LocalAsrV2Engine

                self._asr_engine = LocalAsrV2Engine(
                    toolchain_path=self.toolchain_path,
                    threads=self.threads,
                    preload_paraformer=False,
                )
        return self._asr_engine

    def _get_phase1_l1(self) -> dict[str, Any]:
        if self._phase1_l1_cache is None:
            if PHASE1_L1_PATH.is_file():
                try:
                    self._phase1_l1_cache = json.loads(PHASE1_L1_PATH.read_text(encoding="utf-8"))
                except Exception:
                    self._phase1_l1_cache = {}
            else:
                self._phase1_l1_cache = {}
        return self._phase1_l1_cache

    @staticmethod
    def _book_cache_path(cache_dir: pathlib.Path, book_id: str) -> pathlib.Path:
        digest = hashlib.sha256(book_id.encode("utf-8")).hexdigest()[:24]
        return cache_dir / f"v2-book-cache-{digest}.json"

    def _load_or_init_book_cache(
        self,
        cache_dir: pathlib.Path,
        book: dict[str, Any],
    ) -> dict[str, Any]:
        cpath = self._book_cache_path(cache_dir, book["bookId"])
        if cpath.is_file():
            try:
                loaded = json.loads(cpath.read_text(encoding="utf-8"))
                if (
                    loaded.get("schemaVersion") == "v2-book-cache-1"
                    and loaded.get("bookId") == book["bookId"]
                    and loaded.get("assetRevision") == book["assetRevision"]
                ):
                    return loaded
            except Exception:
                pass
        from engine.pipeline import is_m4b_book

        return {
            "schemaVersion": "v2-book-cache-1",
            "bookId": book["bookId"],
            "title": book["title"],
            "assetRevision": book["assetRevision"],
            "geometryRevision": book["geometryRevision"],
            "isM4b": is_m4b_book(book),
            "l1": {"templates": {"intro": [], "outro": []}, "edges": {}, "verifiedClusters": {}},
            "asr": {},
            "inducedRules": [],
            "sampledUnitIds": [],
            "tokenEstimate": None,
            "promptPayload": None,
            "updatedAt": "",
        }

    def _try_seed_from_phase1(
        self,
        book: dict[str, Any],
        book_cache: dict[str, Any],
        units: list[dict[str, Any]],
    ) -> int:
        """Hydrate matching `(unitId, kind)` entries from Phase 1 caches if exact geometry matches."""
        seeded_asr = 0
        p1_l1 = self._get_phase1_l1()
        p1_l1_edges = {**(p1_l1.get("edges120") or {}), **(p1_l1.get("holdout40") or {})}
        p1_books = {b["bookId"]: b for b in (p1_l1.get("books") or [])}
        p1_book = p1_books.get(book["bookId"])

        if p1_book and (not book["assetRevision"] or p1_book.get("assetRevision") == book["assetRevision"]):
            if not book_cache["l1"]["templates"]["intro"] and not book_cache["l1"]["templates"]["outro"]:
                tmpls = p1_book.get("templates")
                if isinstance(tmpls, dict):
                    book_cache["l1"]["templates"] = tmpls

        for u in units:
            uid = u["unitId"]
            for kind in ("intro", "outro"):
                ek = f"{uid}:{kind}"
                if ek not in book_cache["l1"]["edges"] and p1_book and ek in p1_l1_edges:
                    cand_l1 = p1_l1_edges[ek]
                    book_cache["l1"]["edges"][ek] = cand_l1

                if ek not in book_cache["asr"]:
                    edge_file = PHASE1_ASR_EDGES_DIR / f"{uid}_{kind}.json"
                    if edge_file.is_file():
                        try:
                            rec = json.loads(edge_file.read_text(encoding="utf-8"))
                            if (
                                rec.get("alignmentValid") is True
                                and abs(float(rec.get("chapterStart", -999)) - u["start"]) <= 0.05
                                and abs(float(rec.get("chapterEnd", -999)) - u["end"]) <= 0.05
                            ):
                                book_cache["asr"][ek] = rec
                                seeded_asr += 1
                        except Exception:
                            pass
        return seeded_asr

    def handle_identity(self) -> dict[str, Any]:
        ff_ver = self.toolchain.get("binaries", {}).get("ffmpeg", {}).get("version", "")
        if not ff_ver:
            with contextlib.suppress(Exception):
                out = subprocess.run([self.ffmpeg_bin, "-version"], capture_output=True, text=True, timeout=5)
                ff_ver = (out.stdout.splitlines() or [""])[0]
        return {
            "bridgeVersion": BRIDGE_VERSION,
            "engineVersion": self.engine_version,
            "asrPipelineVersion": self.asr_pipeline_version,
            "modelId": self.combined_model_id,
            "pythonNetworkAccessBlocked": True,
            "networkConnectionAttemptsRefused": len(self.network_blocker.refused_attempts),
            "ffmpegPath": self.ffmpeg_bin,
            "ffmpegVersion": ff_ver,
            "threads": self.threads,
            "modelsLoaded": self._asr_engine is not None,
            "models": {
                **self.model_manifests,
                "vad": "silero-vad-6.3-jit+speechband-v2",
            },
        }

    def _build_human_reference_artifacts(
        self,
        book: dict[str, Any],
        book_cache: dict[str, Any],
        human_refs: list[dict[str, Any]],
        negative_streams: list[list[Any]],
        target_units: list[dict[str, Any]],
        locked_edges: dict[str, Any],
    ) -> tuple[list[Any], dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """Derive both high-priority L3 rules AND L1 acoustic-slice hits from human chapter edits."""
        from concurrent.futures import ThreadPoolExecutor
        from engine.anchor_dsl import compile_rule, find_rule_occurrences
        from engine.text_norm import normalize_transcript_words, plain_chars
        from acoustic.discovery import AcousticTemplate, best_template_match_in_window, check_diversity_and_voice
        from acoustic.envelope import expand_bgm_envelope, merge_speech_intervals, speech_duration_in_span
        from acoustic.fingerprint import STEP, _window_cache_key, extract_edge_window

        unit_by_id = {u["unitId"]: u for u in book["units"]}
        target_idx_by_uid = {u["unitId"]: i for i, u in enumerate(target_units)}
        l1_edges_map = (book_cache.get("l1") or {}).get("edges") or {}
        verified_absent_map = (book_cache.get("l1") or {}).get("verifiedAbsentKinds") or {}
        derived_rules: list[Any] = []
        derived_l1_hits: dict[str, dict[str, Any]] = {}
        reference_records: list[dict[str, Any]] = []

        for idx, href in enumerate(human_refs):
            uid = str(href.get("unitId") or "")
            kind = str(href.get("kind") or "")
            if kind not in ("intro", "outro") or uid not in unit_by_id:
                continue
            ref_u = unit_by_id[uid]
            h_start = float(href["start"])
            h_end = float(href["end"])
            if h_end <= h_start or h_start < ref_u["start"] - 0.05 or h_end > ref_u["end"] + 0.05:
                continue
            ref_id = str(href.get("id") or ("human-ref-" + _sha256_str([book["bookId"], uid, kind, round(h_start, 3), round(h_end, 3)])[:20]))

            # 1) Try lexical L3 rule derivation from supplied text or cached ASR words
            ref_text = str(href.get("text") or "").strip()
            ek_ref = f"{uid}:{kind}"
            tr_ref = book_cache["asr"].get(ek_ref)
            if not ref_text and tr_ref:
                ws_ref = normalize_transcript_words(tr_ref, ref_u["start"])
                sub_ws = [w for w in ws_ref if w.start >= h_start - 0.22 and w.end <= h_end + 0.22]
                ref_text = "".join(w.text for w in sub_ws)

            reference_records.append(
                {
                    "id": ref_id,
                    "albumId": book["bookId"],
                    "unitId": uid,
                    "kind": kind,
                    "text": ref_text,
                    "start": round(h_start, 4),
                    "end": round(h_end, 4),
                    "duration": round(h_end - h_start, 4),
                    "approved": True,
                    "approval": "human-edge-review",
                }
            )

            if len(plain_chars(ref_text)) >= 4:
                with contextlib.suppress(Exception):
                    c_rule = compile_rule(
                        expression=ref_text,
                        kind=kind,
                        mode="pinyin",
                        album_id=book["bookId"],
                        name=f"human-learned-{kind}-{idx + 1}",
                        rule_id=f"rule-{ref_id}",
                        allow_m4b_drift=bool(book_cache.get("isM4b")),
                        priority=20,
                    )
                    if not any(nw and find_rule_occurrences(c_rule, nw) for nw in negative_streams):
                        derived_rules.append(c_rule)

            # 2) Single-chapter acoustic slice template matching (works even with 0 ASR or synthetic audio!)
            dur = h_end - h_start
            if 2.0 <= dur <= 120.0 and ref_u.get("parts"):
                mem_k = _sha256_str([book["bookId"], book["assetRevision"], uid, kind, round(h_start, 3), round(h_end, 3)])
                ref_win = self._human_acoustic_mem_cache.get(mem_k)
                if ref_win is None:
                    edge_sec = max(45.0, (h_end - ref_u["start"] + 5.0) if kind == "intro" else (ref_u["end"] - h_start + 5.0))
                    edge_sec = min(120.0, edge_sec)
                    ref_win = extract_edge_window(
                        unit_id=uid,
                        chapter_id=ref_u["chapterId"],
                        title=ref_u["title"],
                        kind=kind,
                        chapter_start=ref_u["start"],
                        chapter_end=ref_u["end"],
                        parts=ref_u["parts"],
                        is_m4b=bool(book_cache.get("isM4b")),
                        edge_seconds=edge_sec,
                        cache_dir=MEL40_SCRATCH_DIR,
                    )
                    self._human_acoustic_mem_cache[mem_k] = ref_win

                f0 = max(0, ref_win.time_to_frame(h_start))
                f1 = min(ref_win.num_frames, ref_win.time_to_frame(h_end))
                if f1 - f0 >= 18:
                    sub_feat = ref_win.features[f0:f1]
                    sub_val = ref_win.valid[f0:f1]
                    sub_rms = ref_win.rms_db[f0:f1]
                    active_cnt = int(sub_val.sum())
                    # Require non-silent, non-flat signal so pure silence/hum never propagates
                    if active_cnt >= max(10, int(0.35 * (f1 - f0))):
                        active_feats = sub_feat[sub_val]
                        feat_std = float(active_feats.std()) if len(active_feats) > 1 else 0.0
                        if feat_std >= 0.02:
                            sp_ivs = merge_speech_intervals(ref_win.vad_segments)
                            v_sec = speech_duration_in_span(sp_ivs, h_start, h_end)
                            rel_b0: float | None = None
                            rel_b1: float | None = None
                            ov_ivs = [(max(h_start, a) - h_start, min(h_end, b) - h_start) for a, b in sp_ivs if b > h_start and a < h_end]
                            if ov_ivs:
                                rel_b0 = ov_ivs[0][0]
                                rel_b1 = ov_ivs[-1][1]
                            tmpl = AcousticTemplate(
                                template_id=f"human-acoustic-{ref_id}",
                                kind=kind,
                                tier="primary",
                                cluster_index=90 + idx,
                                features=sub_feat,
                                valid=sub_val,
                                rms_db=sub_rms,
                                duration=(f1 - f0) * STEP,
                                active_frames=active_cnt,
                                voiced_seconds=v_sec,
                                voiced_ratio=v_sec / max(0.1, dur),
                                speech_rel_bounds=(rel_b0, rel_b1),
                                support_unit_ids=[uid],
                                support_count=1,
                                mean_support_similarity=1.0,
                                representative_unit_id=uid,
                                representative_range=(h_start, h_end),
                                is_m4b=bool(book_cache.get("isM4b")),
                            )
                            # Check opposite edge on ref_u (strictly non-overlapping with [h_start, h_end]!)
                            opp_kind = "outro" if kind == "intro" else "intro"
                            opp_edge_sec = min(25.0, max(8.0, 0.4 * (ref_u["end"] - ref_u["start"])))
                            opp_win = extract_edge_window(
                                unit_id=uid,
                                chapter_id=ref_u["chapterId"],
                                title=ref_u["title"],
                                kind=opp_kind,
                                chapter_start=ref_u["start"],
                                chapter_end=ref_u["end"],
                                parts=ref_u["parts"],
                                is_m4b=bool(book_cache.get("isM4b")),
                                edge_seconds=opp_edge_sec,
                                cache_dir=MEL40_SCRATCH_DIR,
                            )
                            opp_hit = None
                            opp_w_start = opp_win.frame_to_time(0)
                            opp_w_end = opp_win.frame_to_time(opp_win.num_frames)
                            if opp_w_start >= h_end + 1.0 or opp_w_end <= h_start - 1.0:
                                opp_hit = best_template_match_in_window(
                                    tmpl, opp_win, 0, max(0, opp_win.num_frames - tmpl.num_frames), min_mean_cos=0.88, max_bad_frac=0.15
                                )
                            if opp_hit is None:
                                ref_l1 = l1_edges_map.get(ek_ref)
                                ref_was_l1_resolved = bool(
                                    ref_l1
                                    and ref_l1.get("hit")
                                    and ref_l1.get("l1Resolved") is True
                                    and not ref_l1.get("mayHavePostIntroPromo", False)
                                    and not book_cache.get("isM4b")
                                )
                                ref_tid = str(ref_l1.get("templateId") or "") if ref_was_l1_resolved else ""
                                ref_pos = target_idx_by_uid.get(uid, -1)
                                ref_span = (
                                    (h_end - ref_u["start"] + 10.0)
                                    if kind == "intro"
                                    else (ref_u["end"] - h_start + 10.0)
                                )
                                absent_meta_k = verified_absent_map.get(kind) if isinstance(verified_absent_map, dict) else None
                                absent_uids_k: set[str] | None = None
                                if isinstance(absent_meta_k, dict) and absent_meta_k.get("confirmed") is True:
                                    raw_au = absent_meta_k.get("absentUnitIds")
                                    absent_uids_k = None if raw_au is None else set(str(x) for x in raw_au)

                                def _tu_edge_sec(tu_obj: dict[str, Any]) -> float:
                                    tu_dur = tu_obj["end"] - tu_obj["start"]
                                    if tu_dur <= 60.0:
                                        return min(45.0, max(12.0, 0.6 * tu_dur))
                                    return min(120.0, max(45.0, ref_span))

                                def _is_window_cached(tu_obj: dict[str, Any], esec: float) -> bool:
                                    cs_t, ce_t = float(tu_obj["start"]), float(tu_obj["end"])
                                    is_m = bool(book_cache.get("isM4b"))
                                    pts = tu_obj["parts"]
                                    p0 = pts[0]
                                    tr_s = float(p0.get("trackStartOffset", p0.get("start", 0.0) - p0.get("fileStart", 0.0)))
                                    pl = pts[-1]
                                    tr_ls = float(pl.get("trackStartOffset", pl.get("start", 0.0) - pl.get("fileStart", 0.0)))
                                    tr_e = tr_ls + float(pl.get("trackDuration", pl.get("duration", pl.get("fileEnd", 0.0))))
                                    if kind == "intro":
                                        ws_t = max(tr_s, cs_t - 28.0) if is_m else cs_t
                                        we_t = min(ce_t, cs_t + esec)
                                    else:
                                        ws_t = max(cs_t, ce_t - esec)
                                        we_t = min(tr_e, ce_t + 28.0) if is_m else ce_t
                                    ck = _window_cache_key(pts, ws_t, we_t)
                                    return (MEL40_SCRATCH_DIR / f"win-{ck}.npz").exists() and (MEL40_SCRATCH_DIR / f"win-{ck}.json").exists()

                                # Filter sibling candidates so saving 1 unresolved chapter on a 1,600-chapter book
                                # NEVER re-decodes 1,589 already-resolved L1 chapters synchronously!
                                candidates: list[tuple[int, bool, dict[str, Any], float]] = []
                                has_l1_book_edges = bool(l1_edges_map)
                                for pos_t, tu in enumerate(target_units):
                                    t_uid = tu["unitId"]
                                    t_ek = f"{t_uid}:{kind}"
                                    if t_uid == uid or t_ek in locked_edges or not tu.get("parts"):
                                        continue
                                    if has_l1_book_edges:
                                        t_l1 = l1_edges_map.get(t_ek)
                                        t_l1_res = bool(
                                            t_l1
                                            and t_l1.get("hit")
                                            and t_l1.get("l1Resolved") is True
                                            and not t_l1.get("mayHavePostIntroPromo", False)
                                            and not book_cache.get("isM4b")
                                        )
                                        if not ref_was_l1_resolved and t_l1_res:
                                            continue
                                        if ref_was_l1_resolved and t_l1_res and str(t_l1.get("templateId") or "") != ref_tid:
                                            continue
                                        # Skip far-away chapters already proven absent unless near the manual edit
                                        if (
                                            absent_meta_k
                                            and absent_meta_k.get("confirmed") is True
                                            and (absent_uids_k is None or t_uid in absent_uids_k)
                                            and (ref_pos < 0 or abs(pos_t - ref_pos) > 30)
                                        ):
                                            continue
                                    esec = _tu_edge_sec(tu)
                                    is_cached = _is_window_cached(tu, esec)
                                    dist = abs(pos_t - ref_pos) if ref_pos >= 0 else pos_t
                                    # Priority: already-cached windows first, then ASR-present/unresolved, then nearest chapters
                                    prio = 0 if is_cached else (1 if t_ek in book_cache["asr"] else 2)
                                    candidates.append((prio, is_cached, tu, esec))

                                # Cap synchronous uncached ffmpeg+VAD decodes to keep single-chapter save < 5-15s
                                MAX_SYNC_UNCACHED = 64
                                selected_cands: list[tuple[dict[str, Any], float]] = []
                                uncached_taken = 0
                                candidates.sort(key=lambda item: (item[0], abs(target_idx_by_uid.get(item[2]["unitId"], 0) - max(0, ref_pos))))
                                for prio, is_cached, tu, esec in candidates:
                                    if is_cached:
                                        selected_cands.append((tu, esec))
                                    elif uncached_taken < MAX_SYNC_UNCACHED:
                                        selected_cands.append((tu, esec))
                                        uncached_taken += 1

                                def _extract_cand(pair: tuple[dict[str, Any], float]) -> tuple[dict[str, Any], Any]:
                                    tu_c, es_c = pair
                                    w_c = extract_edge_window(
                                        unit_id=tu_c["unitId"],
                                        chapter_id=tu_c["chapterId"],
                                        title=tu_c["title"],
                                        kind=kind,
                                        chapter_start=tu_c["start"],
                                        chapter_end=tu_c["end"],
                                        parts=tu_c["parts"],
                                        is_m4b=bool(book_cache.get("isM4b")),
                                        edge_seconds=es_c,
                                        cache_dir=MEL40_SCRATCH_DIR,
                                    )
                                    return tu_c, w_c

                                extracted_pairs: list[tuple[dict[str, Any], Any]] = []
                                if len(selected_cands) <= 1:
                                    extracted_pairs = [_extract_cand(p) for p in selected_cands]
                                else:
                                    prev_th = None
                                    try:
                                        import torch

                                        prev_th = int(torch.get_num_threads())
                                        if prev_th != 1:
                                            torch.set_num_threads(1)
                                    except Exception:
                                        prev_th = None
                                    try:
                                        with ThreadPoolExecutor(max_workers=min(6, self.threads + 2)) as pool:
                                            extracted_pairs = list(pool.map(_extract_cand, selected_cands))
                                    finally:
                                        if prev_th is not None and prev_th != 1:
                                            with contextlib.suppress(Exception):
                                                import torch

                                                torch.set_num_threads(prev_th)

                                for tu, w_t in extracted_pairs:
                                    t_uid = tu["unitId"]
                                    t_ek = f"{t_uid}:{kind}"
                                    max_off = max(0, w_t.num_frames - tmpl.num_frames)
                                    if kind == "intro":
                                        lo_off = max(0, w_t.time_to_frame(tu["start"]) - 5)
                                        hi_off = min(max_off, w_t.time_to_frame(tu["start"] + 8.0))
                                    else:
                                        lo_off = max(0, w_t.time_to_frame(tu["end"] - dur - 8.0))
                                        hi_off = max_off
                                    m_hit = best_template_match_in_window(
                                        tmpl,
                                        w_t,
                                        lo_off,
                                        max(lo_off, hi_off),
                                        min_mean_cos=0.84,
                                        max_bad_frac=0.16,
                                    )
                                    if m_hit is not None:
                                        ms, me = float(m_hit["start"]), float(m_hit["end"])
                                        sb0 = (ms + rel_b0) if rel_b0 is not None else None
                                        sb1 = (ms + rel_b1) if rel_b1 is not None else None
                                        env = expand_bgm_envelope(
                                            kind=kind,
                                            anchor=(ms, me),
                                            chapter_start=tu["start"],
                                            chapter_end=tu["end"],
                                            window=w_t,
                                            template_speech_bounds=(sb0, sb1),
                                        )
                                        derived_l1_hits[t_ek] = {
                                            "hit": True,
                                            "kind": kind,
                                            "matchType": "full",
                                            "l1Resolved": not bool(book_cache.get("isM4b")),
                                            "mayHavePostIntroPromo": False,
                                            "templateId": tmpl.template_id,
                                            "similarity": round(float(m_hit["meanCos"]), 4),
                                            "start": env["start"],
                                            "end": env["end"],
                                            "relativeStart": env["relativeStart"],
                                            "relativeEnd": env["relativeEnd"],
                                            "duration": env["duration"],
                                            "templateRange": [round(ms, 3), round(me, 3)],
                                            "adjacentSpeechBoundary": env["adjacentSpeechBoundary"],
                                            "humanDerived": True,
                                        }

        return derived_rules, derived_l1_hits, reference_records

    def _compile_user_rules(
        self,
        raw_rules: list[dict[str, Any]],
        album_id: str,
        is_m4b: bool,
        negative_streams: list[list[Any]],
    ) -> tuple[list[Any], list[dict[str, str]]]:
        from engine.anchor_dsl import compile_rule, find_rule_occurrences
        from engine.rule_induction import FORBIDDEN_EPISODE_RE

        compiled_list: list[Any] = []
        rejected_list: list[dict[str, str]] = []
        seen_ids: set[str] = set()

        for idx, spec in enumerate(raw_rules):
            rname = str(spec.get("name") or f"rule-{idx + 1}")
            expr = str(spec.get("expression") or "").strip()
            kind = str(spec.get("kind") or "")
            mode = str(spec.get("mode") or "syllables")
            if FORBIDDEN_EPISODE_RE.search(expr):
                rejected_list.append({"name": rname, "reason": "Rule contains forbidden episode number"})
                continue
            try:
                c = compile_rule(
                    expression=expr,
                    kind=kind,
                    mode=mode,
                    album_id=album_id,
                    name=rname,
                    rule_id=spec.get("id"),
                    max_gap=spec.get("maxGapSyllables") if "maxGapSyllables" in spec else spec.get("max_gap"),
                    allow_m4b_drift=bool(spec.get("allowM4bDrift", spec.get("allow_m4b_drift", is_m4b))),
                    is_partial_drift_suffix=bool(spec.get("isPartialDriftSuffix", spec.get("is_partial_drift_suffix", False))),
                    priority=int(spec.get("priority", 12)),
                )
            except Exception as exc:
                rejected_list.append({"name": rname, "reason": str(exc)})
                continue

            if any(nw and find_rule_occurrences(c, nw) for nw in negative_streams):
                rejected_list.append({"name": rname, "reason": "False positive hit on negative body sample"})
                continue

            if c.id not in seen_ids:
                seen_ids.add(c.id)
                compiled_list.append(c)

        return compiled_list, rejected_list

    def _collect_negative_streams(
        self,
        book: dict[str, Any],
        book_cache: dict[str, Any],
        extra_negative_texts: list[str],
    ) -> list[list[Any]]:
        from engine.text_norm import WordSpan, normalize_transcript_words, plain_chars

        streams: list[list[Any]] = []
        unit_by_id = {u["unitId"]: u for u in book["units"]}

        for ek, tr in book_cache["asr"].items():
            uid = ek.split(":")[0]
            u = unit_by_id.get(uid)
            if not u or not tr:
                continue
            ws = normalize_transcript_words(tr, u["start"])
            if ek.endswith(":intro"):
                body = [w for w in ws if w.rel_start >= 36.0]
            else:
                body = [w for w in ws if (u["end"] - w.end) >= 36.0]
            if len(body) >= 20:
                streams.append(body)

        for ntxt in extra_negative_texts:
            pc = plain_chars(ntxt)
            if len(pc) >= 12:
                fake_ws = [
                    WordSpan(
                        index=i,
                        text=ch,
                        start=float(i) * 0.2,
                        end=float(i) * 0.2 + 0.18,
                        rel_start=float(i) * 0.2,
                        rel_end=float(i) * 0.2 + 0.18,
                    )
                    for i, ch in enumerate(pc)
                ]
                streams.append(fake_ws)
        return streams

    def _evaluate_units(
        self,
        book: dict[str, Any],
        book_cache: dict[str, Any],
        target_units: list[dict[str, Any]],
        bundle: Any,
        verified_clusters: dict[str, bool],
        manual_overrides: dict[str, Any],
        derived_l1_hits: dict[str, dict[str, Any]],
        include_l1: bool = True,
        classify_explicit_none: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
        from engine.pipeline import EdgeInputEvidence, evaluate_single_edge

        m4b = bool(book_cache["isM4b"])
        locked_edges: dict[str, Any] = (manual_overrides or {}).get("lockedEdges") or {}
        human_refs_list: list[dict[str, Any]] = list((manual_overrides or {}).get("humanReferences") or [])
        # Map kind -> None (whole book confirmed absent) OR set[str] (confirmed-absent regime unitIds)
        active_absent_scope: dict[str, set[str] | None] = {}
        verified_absent_map = (book_cache.get("l1") or {}).get("verifiedAbsentKinds") or {}
        if classify_explicit_none and include_l1 and not m4b and isinstance(verified_absent_map, dict):
            for k in ("intro", "outro"):
                meta_k = verified_absent_map.get(k)
                if not (isinstance(meta_k, dict) and meta_k.get("confirmed") is True):
                    continue
                absent_uids_raw = meta_k.get("absentUnitIds")
                if absent_uids_raw is None:
                    # Whole-book absence: invalidate if ANY rule/manual-present/derived-L1 exists for this kind
                    if any(r.kind == k for r in bundle.rules):
                        continue
                    if any(str(ref.get("kind") or "") == k for ref in human_refs_list):
                        continue
                    if any(ek_l.endswith(f":{k}") and str(info_l.get("status") or "") == "present" for ek_l, info_l in locked_edges.items()):
                        continue
                    if any(ek_d.endswith(f":{k}") for ek_d in derived_l1_hits):
                        continue
                    active_absent_scope[k] = None
                else:
                    absent_uid_set = set(str(x) for x in absent_uids_raw)
                    # Regime absence: invalidate only if a human mark/ref/derived-L1 lands INSIDE the absent regime
                    if any(str(ref.get("kind") or "") == k and str(ref.get("unitId") or "") in absent_uid_set for ref in human_refs_list):
                        continue
                    if any(
                        ek_l.endswith(f":{k}")
                        and ek_l.split(":")[0] in absent_uid_set
                        and str(info_l.get("status") or "") == "present"
                        for ek_l, info_l in locked_edges.items()
                    ):
                        continue
                    if any(ek_d.endswith(f":{k}") and ek_d.split(":")[0] in absent_uid_set for ek_d in derived_l1_hits):
                        continue
                    if absent_uid_set:
                        active_absent_scope[k] = absent_uid_set
        rows: list[dict[str, Any]] = []
        segments: list[dict[str, Any]] = []
        hits: list[dict[str, Any]] = []
        counts = {"present": 0, "none": 0, "manual": 0, "unresolved": 0, "conflict": 0}

        for u in target_units:
            uid = u["unitId"]
            cid = u["chapterId"]
            u_ver = u.get("version") or book["geometryRevision"]
            for kind in ("intro", "outro"):
                ek = f"{uid}:{kind}"
                edge_hash = _sha256_str([uid, kind])

                # 1) Honor explicit manual lock first
                if ek in locked_edges:
                    lock_info = locked_edges[ek]
                    l_status = str(lock_info.get("status") or "none")
                    l_ranges = lock_info.get("ranges") or []
                    counts["manual"] += 1
                    first_r = l_ranges[0] if l_ranges else None
                    rows.append(
                        {
                            "key": edge_hash,
                            "edgeKey": ek,
                            "bookId": book["bookId"],
                            "unitId": uid,
                            "chapterId": cid,
                            "title": u["title"],
                            "kind": kind,
                            "assetRevision": book["assetRevision"],
                            "chapterStart": round(u["start"], 6),
                            "chapterEnd": round(u["end"], 6),
                            "status": "manual-locked",
                            "manualStatus": l_status,
                            "tier": "manual-chapter-edit",
                            "reason": "manual-locked",
                            "range": {"start": float(first_r["start"]), "end": float(first_r["end"])} if (l_status == "present" and first_r) else None,
                            "start": float(first_r["start"]) if (l_status == "present" and first_r) else None,
                            "end": float(first_r["end"]) if (l_status == "present" and first_r) else None,
                            "match": None,
                            "ruleAttempts": [],
                        }
                    )
                    if l_status == "present":
                        for r_idx, rng in enumerate(l_ranges):
                            rs = max(u["start"], round(float(rng["start"]), 4))
                            re_ = min(u["end"], round(float(rng["end"]), 4))
                            if re_ > rs:
                                segments.append(
                                    {
                                        "id": "chapter-" + _sha256_str([cid, kind, round(rs, 4), round(re_, 4), r_idx])[:32],
                                        "chapterId": cid,
                                        "chapterVersion": u_ver,
                                        "unitId": uid,
                                        "kind": kind,
                                        "start": rs,
                                        "end": re_,
                                        "reviewStatus": "approved",
                                        "evidence": {
                                            "route": "manual-chapter-edit",
                                            "approval": "manual-chapter-edit",
                                            "reviewerId": lock_info.get("reviewerId"),
                                        },
                                    }
                                )
                    continue

                # 2) Human-derived acoustic slice template hit (works on both real & short synthetic test tracks!)
                if ek in derived_l1_hits:
                    hl1 = derived_l1_hits[ek]
                    hs = max(u["start"], round(float(hl1["start"]), 4))
                    he = min(u["end"], round(float(hl1["end"]), 4))
                    if he > hs + 1.0 and (u["end"] - u["start"]) - (he - hs) >= 8.0:
                        counts["present"] += 1
                        rule_id_h = str(hl1.get("templateId") or "human-acoustic")
                        match_h = {
                            "ruleId": rule_id_h,
                            "ruleVersion": 1,
                            "score": float(hl1.get("similarity") or 1.0),
                            "anchor": {"start": hs, "end": he},
                            "range": {"start": hs, "end": he},
                            "extensionReasons": ["human-acoustic-template-match"],
                        }
                        seg_id_h = "v2-seg-" + _sha256_str([book["assetRevision"], uid, kind, round(hs, 4), round(he, 4), rule_id_h])[:32]
                        seg_h = {
                            "id": seg_id_h,
                            "chapterId": cid,
                            "chapterVersion": u_ver,
                            "unitId": uid,
                            "kind": kind,
                            "start": hs,
                            "end": he,
                            "reviewStatus": "approved",
                            "evidence": {
                                "route": "v2-human-acoustic",
                                "tier": "L1-human-template",
                                "reason": "human-edge-acoustic-reuse",
                                "ruleId": rule_id_h,
                                "l1Similarity": hl1.get("similarity"),
                                "approval": "human-template-reuse",
                            },
                        }
                        segments.append(seg_h)
                        hits.append(seg_h)
                        rows.append(
                            {
                                "key": edge_hash,
                                "edgeKey": ek,
                                "bookId": book["bookId"],
                                "unitId": uid,
                                "chapterId": cid,
                                "title": u["title"],
                                "kind": kind,
                                "assetRevision": book["assetRevision"],
                                "chapterStart": round(u["start"], 6),
                                "chapterEnd": round(u["end"], 6),
                                "status": "present",
                                "tier": "L1-human-template",
                                "reason": "human-edge-acoustic-reuse",
                                "range": {"start": hs, "end": he},
                                "start": hs,
                                "end": he,
                                "match": match_h,
                                "ruleAttempts": [{"ruleId": rule_id_h, "version": 1, "ok": True, "reason": None}],
                            }
                        )
                        continue

                # 3) Automatic / Rule evaluation
                l1_e = book_cache["l1"]["edges"].get(ek) if include_l1 else None

                is_true_l1_resolved = bool(
                    include_l1
                    and l1_e
                    and l1_e.get("hit")
                    and l1_e.get("l1Resolved") is True
                    and not l1_e.get("mayHavePostIntroPromo", False)
                    and not m4b
                )
                asr_rec = None if is_true_l1_resolved else book_cache["asr"].get(ek)

                is_unit_verified_absent = False
                if kind in active_absent_scope:
                    scope_uids = active_absent_scope[kind]
                    is_unit_verified_absent = scope_uids is None or uid in scope_uids

                if (
                    is_unit_verified_absent
                    and asr_rec is None
                    and not (l1_e and l1_e.get("hit"))
                ):
                    probe_meta = verified_absent_map.get(kind) or {}
                    counts["none"] += 1
                    rows.append(
                        {
                            "key": edge_hash,
                            "edgeKey": ek,
                            "bookId": book["bookId"],
                            "unitId": uid,
                            "chapterId": cid,
                            "title": u["title"],
                            "kind": kind,
                            "assetRevision": book["assetRevision"],
                            "chapterStart": round(u["start"], 6),
                            "chapterEnd": round(u["end"], 6),
                            "status": "none",
                            "tier": "L3-album-absence-probe",
                            "reason": "album-stratified-absence-confirmed",
                            "range": None,
                            "start": None,
                            "end": None,
                            "match": None,
                            "evidence": {
                                "probeCount": int(probe_meta.get("probeCount") or 0),
                                "regimeScope": str(probe_meta.get("scope") or "full"),
                                "l1TemplateCount": 0,
                            },
                            "ruleAttempts": [],
                        }
                    )
                    continue

                ev = EdgeInputEvidence(
                    book_id=book["bookId"],
                    book_title=book["title"],
                    asset_revision=book["assetRevision"],
                    unit_id=uid,
                    chapter_id=cid,
                    chapter_title=u["title"],
                    chapter_start=u["start"],
                    chapter_end=u["end"],
                    kind=kind,
                    is_m4b=m4b,
                    parts=u["parts"],
                    l1_hit=l1_e,
                    primary_transcript=asr_rec,
                )
                pred = evaluate_single_edge(
                    ev=ev,
                    bundle=bundle,
                    verified_l1_clusters=verified_clusters if include_l1 else {},
                )

                if not classify_explicit_none and pred["status"] == "none":
                    pred = {**pred, "status": "unresolved", "reason": "uncovered-in-rule-only-preview"}

                st = pred["status"]
                if st in counts:
                    counts[st] += 1
                else:
                    counts["unresolved"] += 1

                rule_id_used = (pred.get("evidence") or {}).get("ruleId") or (
                    (l1_e or {}).get("templateId") if st == "present" else None
                )
                match_obj = None
                if st == "present" and pred.get("range"):
                    match_obj = {
                        "ruleId": rule_id_used or pred["tier"],
                        "ruleVersion": 1,
                        "score": float((pred.get("evidence") or {}).get("l1Similarity") or 1.0),
                        "anchor": pred["range"],
                        "range": pred["range"],
                        "extensionReasons": [pred["reason"]],
                    }
                    seg_id = "v2-seg-" + _sha256_str(
                        [book["assetRevision"], uid, kind, pred["start"], pred["end"], pred["tier"]]
                    )[:32]
                    seg_entry = {
                        "id": seg_id,
                        "chapterId": cid,
                        "chapterVersion": u_ver,
                        "unitId": uid,
                        "kind": kind,
                        "start": pred["start"],
                        "end": pred["end"],
                        "reviewStatus": "approved",
                        "evidence": {
                            "route": "v2-recognition",
                            "tier": pred["tier"],
                            "reason": pred["reason"],
                            "ruleId": rule_id_used,
                            "approval": "v2-automatic-safe",
                            **(pred.get("evidence") or {}),
                        },
                    }
                    segments.append(seg_entry)
                    hits.append(seg_entry)

                rows.append(
                    {
                        "key": edge_hash,
                        "edgeKey": ek,
                        **pred,
                        "match": match_obj,
                        "ruleAttempts": (
                            [{"ruleId": rule_id_used, "version": 1, "ok": True, "reason": None}]
                            if match_obj and rule_id_used
                            else []
                        ),
                    }
                )

        segments.sort(key=lambda s: (s["start"], s["end"]))
        total = len(rows)
        completed = counts["present"] + counts["none"] + counts["manual"]
        counts_out = {**counts, "total": total, "completed": completed}
        return rows, segments, hits, counts_out

    def handle_recognize_book(
        self,
        req: dict[str, Any],
        emit_progress_fn: Any = None,
    ) -> dict[str, Any]:
        from acoustic import run_book_l1
        from engine.m4b_drift import verify_m4b_pair_coalescing
        from engine.pipeline import verify_l1_cluster_semantically
        from engine.rule_induction import (
            InducedRuleBundle,
            estimate_llm_tokens_per_book,
            induce_album_rules_local,
        )
        from engine.text_norm import normalize_transcript_words

        t0 = time.monotonic()
        cache_dir = pathlib.Path(req["cacheDir"])
        book = _normalize_book_payload(req["book"])
        allow_seed = bool(req.get("allowPhase1CacheSeed", True))
        force_asr = bool(req.get("forceAsr", False))
        emit_prog = bool(req.get("emitProgress", False)) and emit_progress_fn is not None
        manual_overrides = req.get("manualOverrides") or {}
        active_rules_raw = req.get("activeRules") or []

        scoped_ids = req.get("unitIds")
        if scoped_ids:
            scoped_set = set(str(x) for x in scoped_ids)
            target_units = [u for u in book["units"] if u["unitId"] in scoped_set]
        else:
            target_units = [u for u in book["units"] if u.get("eligible", True)]

        book_cache = self._load_or_init_book_cache(cache_dir, book)
        cache_file = self._book_cache_path(cache_dir, book["bookId"])
        if allow_seed and not force_asr:
            self._try_seed_from_phase1(book, book_cache, book["units"])

        # Step 1: Tier 1 (L1 Acoustic Discovery & Matching)
        missing_l1 = [
            u
            for u in target_units
            if f"{u['unitId']}:intro" not in book_cache["l1"]["edges"]
            or f"{u['unitId']}:outro" not in book_cache["l1"]["edges"]
        ]
        if missing_l1 or force_asr:
            l1_progress_cb = None
            if emit_prog:
                def _on_l1_progress(done: int, total: int, phase: str) -> None:
                    emit_progress_fn(
                        {
                            "type": "progress",
                            "op": "recognize_book",
                            "phase": phase,
                            "completed": int(done),
                            "total": int(total),
                        }
                    )

                l1_progress_cb = _on_l1_progress

            l1_res = run_book_l1(
                book_entry=book,
                target_units=target_units,
                max_workers=min(6, self.threads + 2),
                cache_dir=MEL40_SCRATCH_DIR,
                on_progress=l1_progress_cb,
            )
            book_cache["l1"]["templates"] = l1_res["templates"]
            for ch_r in l1_res["chapters"]:
                c_uid = ch_r["unitId"]
                book_cache["l1"]["edges"][f"{c_uid}:intro"] = ch_r["intro"]
                book_cache["l1"]["edges"][f"{c_uid}:outro"] = ch_r["outro"]
            # Checkpoint L1 results immediately so resumed runs never re-scan L1
            book_cache["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _atomic_write_json_0600(cache_file, book_cache)

        m4b = bool(book_cache["isM4b"])
        edges_total = len(target_units) * 2
        l1_resolved_total = sum(
            1
            for u in target_units
            for k in ("intro", "outro")
            if (
                (e := book_cache["l1"]["edges"].get(f"{u['unitId']}:{k}"))
                and e.get("hit")
                and e.get("l1Resolved") is True
                and not e.get("mayHavePostIntroPromo", False)
                and not m4b
            )
        )

        if emit_prog:
            emit_progress_fn(
                {
                    "type": "progress",
                    "op": "recognize_book",
                    "phase": "l1",
                    "completed": l1_resolved_total,
                    "total": edges_total,
                }
            )

        # Step 2: Select representative sample chapters (up to 3) + edges needing L2 ASR
        eligible_pool = target_units if target_units else [u for u in book["units"] if u.get("eligible", True)]
        if len(eligible_pool) <= 3:
            sample_units = list(eligible_pool)
        else:
            idxs = sorted({0, len(eligible_pool) // 2, len(eligible_pool) - 1})
            sample_units = [eligible_pool[i] for i in idxs]
        sample_uid_set = {u["unitId"] for u in sample_units}

        l2_cached_count = 0
        l2_fresh_count = 0
        l1_zero_asr_count = 0
        absence_probe_skipped_count = 0
        l2_non_l1_done = 0
        last_l2_emit_t = time.monotonic()
        last_ckpt_fresh = 0
        last_ckpt_t = last_l2_emit_t
        extra_rule_sample_units: dict[str, list[dict[str, Any]]] = {"intro": [], "outro": []}
        probed_edges_already_counted: set[str] = set()

        # Step 2a: Stratified Absence + Mid-Book Regime-Change Probe for non-M4B full-book runs where an edge kind
        # has 0 global L1 templates/hits.
        # - Case A (16/16 pure `none` + 0 induced rules): confirms full-book absence.
        # - Case B (contiguous prefix or suffix of >=5 pure-`none` probes followed by an active regime):
        #   binary-searches the exact regime changepoint, confirms the absent zone (with a 12-chapter safety margin),
        #   and runs targeted L1 template discovery + matching on ONLY the active regime!
        # - Case C (scattered/interleaved): fails closed and falls back to full L2 ASR.
        verified_absent_kinds: dict[str, Any] = {}
        locked_edges_pre = manual_overrides.get("lockedEdges") or {}
        human_refs_pre = list(manual_overrides.get("humanReferences") or [])
        if not m4b and not force_asr and not scoped_ids and len(target_units) >= 20:
            from acoustic import select_discovery_chapters
            from engine.bgm_envelope import detect_standalone_tail_promo
            from engine.none_detector import classify_explicit_none

            n_units = len(target_units)
            uid_to_idx = {u["unitId"]: idx for idx, u in enumerate(target_units)}

            def _ensure_probe_asr(pu: dict[str, Any], p_kind: str) -> tuple[dict[str, Any], list[Any], bool]:
                nonlocal l2_cached_count, l2_fresh_count, last_l2_emit_t
                p_uid = pu["unitId"]
                p_ek = f"{p_uid}:{p_kind}"
                probed_edges_already_counted.add(p_ek)
                if p_ek in book_cache["asr"]:
                    l2_cached_count += 1
                else:
                    asr_eng = self._get_asr_engine()
                    rec = asr_eng.transcribe_edge(
                        unit=pu,
                        kind=p_kind,
                        book_id=book["bookId"],
                        book_title=book["title"],
                    )
                    book_cache["asr"][p_ek] = rec
                    l2_fresh_count += 1
                    now = time.monotonic()
                    if emit_prog:
                        last_l2_emit_t = now
                        emit_progress_fn(
                            {
                                "type": "progress",
                                "op": "recognize_book",
                                "phase": "l2_absence_probe",
                                "completed": min(edges_total, l1_resolved_total + l2_fresh_count),
                                "total": edges_total,
                                "unitId": p_uid,
                                "kind": p_kind,
                            }
                        )
                p_rec = book_cache["asr"][p_ek]
                p_ws = normalize_transcript_words(p_rec, pu["start"])
                is_none_ok, _ = classify_explicit_none(
                    kind=p_kind,
                    chapter_title=pu["title"],
                    chapter_start=pu["start"],
                    chapter_end=pu["end"],
                    words=p_ws,
                    book_title=book["title"],
                    l1_max_similarity=0.0,
                    album_has_kind_rules=False,
                )
                if is_none_ok and p_kind == "outro":
                    p_vad = p_rec.get("vadSegments") or p_rec.get("vad_segments") or []
                    tail_promo = detect_standalone_tail_promo(pu["start"], pu["end"], p_ws, vad_segments=p_vad)
                    if tail_promo is not None and tail_promo.ok:
                        is_none_ok = False
                return p_rec, p_ws, is_none_ok

            def _has_zero_induced_rules(words_list: list[list[Any]], sample_uids: list[str], p_kind: str) -> bool:
                pb = induce_album_rules_local(
                    album_id=book["bookId"],
                    book_title=book["title"],
                    sample_intro_words=words_list if p_kind == "intro" else [],
                    sample_outro_words=words_list if p_kind == "outro" else [],
                    sampled_unit_ids=sample_uids,
                    negative_word_streams=[],
                    is_m4b=False,
                    include_user_reference_dsl=True,
                )
                return not any(r.kind == p_kind for r in pb.rules)

            prev_absent_map = (book_cache.get("l1") or {}).get("verifiedAbsentKinds") or {}
            target_uid_set = set(uid_to_idx.keys())
            for probe_kind in ("intro", "outro"):
                prev_meta = prev_absent_map.get(probe_kind) if isinstance(prev_absent_map, dict) else None
                if isinstance(prev_meta, dict) and prev_meta.get("confirmed") is True and prev_meta.get("scope") == "regime":
                    prev_uids = [str(x) for x in (prev_meta.get("absentUnitIds") or []) if str(x) in target_uid_set]
                    prev_uid_set = set(prev_uids)
                    contradicted = (
                        not prev_uids
                        or any((book_cache["l1"]["edges"].get(f"{uid_a}:{probe_kind}") or {}).get("hit") for uid_a in prev_uids)
                        or any(
                            str(ref.get("kind") or "") == probe_kind and str(ref.get("unitId") or "") in prev_uid_set
                            for ref in human_refs_pre
                        )
                        or any(
                            ek_l.endswith(f":{probe_kind}")
                            and str(info_l.get("status") or "") == "present"
                            and ek_l[: -(len(probe_kind) + 1)] in prev_uid_set
                            for ek_l, info_l in locked_edges_pre.items()
                        )
                    )
                    if not contradicted:
                        verified_absent_kinds[probe_kind] = {**prev_meta, "absentUnitIds": prev_uids, "absentCount": len(prev_uids)}
                        continue
                if len((book_cache["l1"]["templates"] or {}).get(probe_kind) or []) > 0:
                    continue
                if any((book_cache["l1"]["edges"].get(f"{u['unitId']}:{probe_kind}") or {}).get("hit") for u in target_units):
                    continue
                if any(str(r.get("kind") or "") == probe_kind for r in active_rules_raw):
                    continue
                if any(str(ref.get("kind") or "") == probe_kind for ref in human_refs_pre):
                    continue
                if any(
                    ek_l.endswith(f":{probe_kind}") and str(info_l.get("status") or "") == "present"
                    for ek_l, info_l in locked_edges_pre.items()
                ):
                    continue

                probe_units = _select_stratified_probe_units(target_units, count=16)
                probe_entries: list[tuple[int, dict[str, Any], list[Any], bool]] = []
                for pu in probe_units:
                    _, p_ws, is_none_ok = _ensure_probe_asr(pu, probe_kind)
                    probe_entries.append((uid_to_idx[pu["unitId"]], pu, p_ws, is_none_ok))

                non_none_positions = [pos for pos, (_, _, _, ok) in enumerate(probe_entries) if not ok]

                # Case A: All 16/16 probes are pure `none`
                if not non_none_positions:
                    all_ws = [ws for _, _, ws, _ in probe_entries]
                    all_uids = [pu["unitId"] for _, pu, _, _ in probe_entries]
                    if _has_zero_induced_rules(all_ws, all_uids, probe_kind):
                        verified_absent_kinds[probe_kind] = {
                            "confirmed": True,
                            "scope": "full",
                            "probeCount": len(probe_entries),
                            "probeUnitIds": all_uids,
                            "confirmedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        }
                    continue

                # Case B: Contiguous prefix-absent OR suffix-absent regime (>=5 consecutive none probes on one side)
                first_pos = non_none_positions[0]
                last_pos = non_none_positions[-1]
                margin = 12
                absent_slice: list[dict[str, Any]] | None = None
                active_slice: list[dict[str, Any]] | None = None
                regime_probe_entries: list[tuple[int, dict[str, Any], list[Any], bool]] = []
                regime_tag = ""

                if first_pos >= 5:
                    # Prefix [0 .. lo] is pure `none`, active tail starts around hi
                    lo = probe_entries[first_pos - 1][0]
                    hi = probe_entries[first_pos][0]
                    while hi - lo > 4:
                        mid = (lo + hi) // 2
                        _, _, mid_none = _ensure_probe_asr(target_units[mid], probe_kind)
                        if mid_none:
                            lo = mid
                        else:
                            hi = mid
                    safe_absent_end = lo - margin
                    if safe_absent_end >= 40:
                        # Extra boundary verification guards inside the absent side near the changepoint
                        guard_idxs = sorted({safe_absent_end, max(0, safe_absent_end - 25)})
                        guards_ok = True
                        guard_entries: list[tuple[int, dict[str, Any], list[Any], bool]] = []
                        for g_idx in guard_idxs:
                            _, g_ws, g_none = _ensure_probe_asr(target_units[g_idx], probe_kind)
                            guard_entries.append((g_idx, target_units[g_idx], g_ws, g_none))
                            if not g_none:
                                guards_ok = False
                                break
                        if guards_ok:
                            regime_probe_entries = [
                                e for e in probe_entries if e[0] <= safe_absent_end
                            ] + guard_entries
                            if _has_zero_induced_rules(
                                [e[2] for e in regime_probe_entries],
                                [e[1]["unitId"] for e in regime_probe_entries],
                                probe_kind,
                            ):
                                absent_slice = target_units[: safe_absent_end + 1]
                                active_slice = target_units[safe_absent_end + 1 :]
                                regime_tag = f"prefix-0..{safe_absent_end}"
                elif (len(probe_entries) - 1 - last_pos) >= 5:
                    # Active prefix [0 .. lo], suffix [hi .. n-1] is pure `none`
                    lo = probe_entries[last_pos][0]
                    hi = probe_entries[last_pos + 1][0]
                    while hi - lo > 4:
                        mid = (lo + hi) // 2
                        _, _, mid_none = _ensure_probe_asr(target_units[mid], probe_kind)
                        if mid_none:
                            hi = mid
                        else:
                            lo = mid
                    safe_absent_start = hi + margin
                    if (n_units - safe_absent_start) >= 40:
                        guard_idxs = sorted({safe_absent_start, min(n_units - 1, safe_absent_start + 25)})
                        guards_ok = True
                        guard_entries = []
                        for g_idx in guard_idxs:
                            _, g_ws, g_none = _ensure_probe_asr(target_units[g_idx], probe_kind)
                            guard_entries.append((g_idx, target_units[g_idx], g_ws, g_none))
                            if not g_none:
                                guards_ok = False
                                break
                        if guards_ok:
                            regime_probe_entries = [
                                e for e in probe_entries if e[0] >= safe_absent_start
                            ] + guard_entries
                            if _has_zero_induced_rules(
                                [e[2] for e in regime_probe_entries],
                                [e[1]["unitId"] for e in regime_probe_entries],
                                probe_kind,
                            ):
                                absent_slice = target_units[safe_absent_start:]
                                active_slice = target_units[:safe_absent_start]
                                regime_tag = f"suffix-{safe_absent_start}..{n_units - 1}"

                if absent_slice and active_slice:
                    absent_uids = [u["unitId"] for u in absent_slice]
                    verified_absent_kinds[probe_kind] = {
                        "confirmed": True,
                        "scope": "regime",
                        "regime": regime_tag,
                        "absentCount": len(absent_uids),
                        "activeCount": len(active_slice),
                        "absentUnitIds": absent_uids,
                        "probeCount": len(regime_probe_entries),
                        "probeUnitIds": list(dict.fromkeys(e[1]["unitId"] for e in regime_probe_entries)),
                        "confirmedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    # Feed up to 3 active-regime non-none probed chapters into L3 rule induction
                    for pos in non_none_positions[:3]:
                        extra_rule_sample_units[probe_kind].append(probe_entries[pos][1])

                    # Run targeted L1 discovery + matching on ONLY the active regime!
                    active_disc = select_discovery_chapters(
                        active_slice, max_sample=min(12, len(active_slice))
                    )
                    if len(active_disc) >= 3:
                        sub_l1_cb = None
                        if emit_prog:
                            def _on_sub_l1(done: int, total: int, phase: str) -> None:
                                emit_progress_fn(
                                    {
                                        "type": "progress",
                                        "op": "recognize_book",
                                        "phase": f"l1_active_{probe_kind}",
                                        "completed": min(edges_total, l1_resolved_total + len(absent_uids) + int(done)),
                                        "total": edges_total,
                                    }
                                )
                            sub_l1_cb = _on_sub_l1
                        sub_l1 = run_book_l1(
                            book_entry=book,
                            target_units=active_slice,
                            discovery_units=active_disc,
                            max_workers=min(6, self.threads + 2),
                            cache_dir=MEL40_SCRATCH_DIR,
                            on_progress=sub_l1_cb,
                            only_kind=probe_kind,
                        )
                        sub_tmpls = (sub_l1.get("templates") or {}).get(probe_kind) or []
                        if sub_tmpls:
                            book_cache["l1"]["templates"][probe_kind] = sub_tmpls
                            for ch_r in sub_l1.get("chapters") or []:
                                book_cache["l1"]["edges"][f"{ch_r['unitId']}:{probe_kind}"] = ch_r[probe_kind]

            if l2_fresh_count > last_ckpt_fresh or verified_absent_kinds:
                book_cache["l1"]["verifiedAbsentKinds"] = verified_absent_kinds
                last_ckpt_fresh = l2_fresh_count
                last_ckpt_t = time.monotonic()
                book_cache["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                _atomic_write_json_0600(cache_file, book_cache)
        elif not scoped_ids:
            book_cache["l1"]["verifiedAbsentKinds"] = {}

        # Compute L1 cluster representatives AFTER Step 2a so newly discovered active-regime clusters
        # also get 1-shot semantic verification transcripts!
        cluster_rep_keys: set[str] = set()
        seen_clusters: set[str] = set()
        for u in target_units:
            for k in ("intro", "outro"):
                ek = f"{u['unitId']}:{k}"
                l1_e = book_cache["l1"]["edges"].get(ek)
                if l1_e and l1_e.get("hit"):
                    cid_str = str(l1_e.get("templateId") or "default")
                    if cid_str not in seen_clusters:
                        seen_clusters.add(cid_str)
                        cluster_rep_keys.add(ek)

        # Recompute l1_resolved_total after any active-regime L1 discovery
        l1_resolved_total = sum(
            1
            for u in target_units
            for k in ("intro", "outro")
            if (
                (e := book_cache["l1"]["edges"].get(f"{u['unitId']}:{k}"))
                and e.get("hit")
                and e.get("l1Resolved") is True
                and not e.get("mayHavePostIntroPromo", False)
                and not m4b
            )
        )

        # Build fast lookup: kind -> None (full book) or set[str] (absent regime unitIds)
        verified_absent_lookup: dict[str, set[str] | None] = {}
        for k, meta_k in verified_absent_kinds.items():
            if meta_k.get("confirmed") is True:
                uids_raw = meta_k.get("absentUnitIds")
                verified_absent_lookup[k] = None if uids_raw is None else set(uids_raw)

        def _is_uid_absent_fast(uid_val: str, kind_val: str) -> bool:
            if kind_val not in verified_absent_lookup:
                return False
            scope_u = verified_absent_lookup[kind_val]
            return scope_u is None or uid_val in scope_u

        absent_fast_total = sum(
            1
            for u in target_units
            for k in verified_absent_lookup
            if _is_uid_absent_fast(u["unitId"], k)
            and not (
                (e := book_cache["l1"]["edges"].get(f"{u['unitId']}:{k}"))
                and e.get("hit")
                and e.get("l1Resolved") is True
                and not e.get("mayHavePostIntroPromo", False)
                and not m4b
            )
        )
        base_resolved_total = min(edges_total, l1_resolved_total + absent_fast_total)
        if emit_prog and base_resolved_total > 0:
            emit_progress_fn(
                {
                    "type": "progress",
                    "op": "recognize_book",
                    "phase": "l2",
                    "completed": base_resolved_total,
                    "total": edges_total,
                }
            )

        for u in target_units:
            uid = u["unitId"]
            for kind in ("intro", "outro"):
                ek = f"{uid}:{kind}"
                l1_e = book_cache["l1"]["edges"].get(ek)
                is_true_l1_resolved = bool(
                    l1_e
                    and l1_e.get("hit")
                    and l1_e.get("l1Resolved") is True
                    and not l1_e.get("mayHavePostIntroPromo", False)
                    and not m4b
                )
                is_absent_fast = bool(
                    _is_uid_absent_fast(uid, kind)
                    and not is_true_l1_resolved
                    and not force_asr
                    and not scoped_ids
                )
                needs_asr = (
                    force_asr
                    or (not is_true_l1_resolved and not is_absent_fast)
                    or uid in sample_uid_set
                    or ek in cluster_rep_keys
                )
                if is_true_l1_resolved:
                    l1_zero_asr_count += 1
                elif is_absent_fast:
                    if not needs_asr and ek not in book_cache["asr"]:
                        absence_probe_skipped_count += 1
                else:
                    l2_non_l1_done += 1

                if not needs_asr:
                    if emit_prog:
                        now = time.monotonic()
                        if now - last_l2_emit_t >= 2.0:
                            last_l2_emit_t = now
                            emit_progress_fn(
                                {
                                    "type": "progress",
                                    "op": "recognize_book",
                                    "phase": "l2",
                                    "completed": min(edges_total, base_resolved_total + l2_non_l1_done),
                                    "total": edges_total,
                                    "unitId": uid,
                                    "kind": kind,
                                }
                            )
                    continue

                if not force_asr and ek in book_cache["asr"]:
                    if ek not in probed_edges_already_counted:
                        l2_cached_count += 1
                    if emit_prog:
                        now = time.monotonic()
                        if now - last_l2_emit_t >= 2.0:
                            last_l2_emit_t = now
                            emit_progress_fn(
                                {
                                    "type": "progress",
                                    "op": "recognize_book",
                                    "phase": "l2",
                                    "completed": min(edges_total, base_resolved_total + l2_non_l1_done),
                                    "total": edges_total,
                                    "unitId": uid,
                                    "kind": kind,
                                }
                            )
                else:
                    asr_eng = self._get_asr_engine()
                    rec = asr_eng.transcribe_edge(
                        unit=u,
                        kind=kind,
                        book_id=book["bookId"],
                        book_title=book["title"],
                    )
                    book_cache["asr"][ek] = rec
                    l2_fresh_count += 1
                    now = time.monotonic()
                    if emit_prog:
                        last_l2_emit_t = now
                        emit_progress_fn(
                            {
                                "type": "progress",
                                "op": "recognize_book",
                                "phase": "l2",
                                "completed": min(edges_total, base_resolved_total + l2_non_l1_done),
                                "total": edges_total,
                                "unitId": uid,
                                "kind": kind,
                            }
                        )
                    # Periodic checkpoint during long L2 runs so already-transcribed edges survive restarts
                    if (l2_fresh_count - last_ckpt_fresh >= 25) or (
                        l2_fresh_count > last_ckpt_fresh and now - last_ckpt_t >= 30.0
                    ):
                        last_ckpt_fresh = l2_fresh_count
                        last_ckpt_t = now
                        book_cache["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                        _atomic_write_json_0600(cache_file, book_cache)

        # Step 3: Induce Album Rules + Verify L1 Clusters + Merge Active & Human Rules
        intro_sample_units = list({u["unitId"]: u for u in [*sample_units, *extra_rule_sample_units["intro"]]}.values())
        outro_sample_units = list({u["unitId"]: u for u in [*sample_units, *extra_rule_sample_units["outro"]]}.values())
        s_intros = [
            normalize_transcript_words(book_cache["asr"][f"{u['unitId']}:intro"], u["start"])
            for u in intro_sample_units
            if f"{u['unitId']}:intro" in book_cache["asr"]
        ]
        s_outros = [
            normalize_transcript_words(book_cache["asr"][f"{u['unitId']}:outro"], u["start"])
            for u in outro_sample_units
            if f"{u['unitId']}:outro" in book_cache["asr"]
        ]
        neg_streams = self._collect_negative_streams(
            book, book_cache, list(manual_overrides.get("negativeTexts") or [])
        )

        induced_bundle = induce_album_rules_local(
            album_id=book["bookId"],
            book_title=book["title"],
            sample_intro_words=s_intros,
            sample_outro_words=s_outros,
            sampled_unit_ids=[u["unitId"] for u in sample_units],
            negative_word_streams=neg_streams,
            is_m4b=m4b,
            include_user_reference_dsl=True,
        )

        user_compiled, _ = self._compile_user_rules(active_rules_raw, book["bookId"], m4b, neg_streams)
        locked_edges = manual_overrides.get("lockedEdges") or {}
        human_rules, derived_l1_hits, human_ref_records = self._build_human_reference_artifacts(
            book=book,
            book_cache=book_cache,
            human_refs=list(manual_overrides.get("humanReferences") or []),
            negative_streams=neg_streams,
            target_units=target_units,
            locked_edges=locked_edges,
        )

        merged_rules_map: dict[str, Any] = {}
        for r in [*human_rules, *user_compiled, *induced_bundle.rules]:
            if r.id not in merged_rules_map:
                merged_rules_map[r.id] = r
        merged_rules = tuple(sorted(merged_rules_map.values(), key=lambda x: (-x.priority, x.id)))

        full_bundle = InducedRuleBundle(
            album_id=induced_bundle.album_id,
            book_title=induced_bundle.book_title,
            rules=merged_rules,
            sampled_unit_ids=induced_bundle.sampled_unit_ids,
            rejected_candidates=induced_bundle.rejected_candidates,
            prompt_payload=induced_bundle.prompt_payload,
            estimated_prompt_tokens=induced_bundle.estimated_prompt_tokens,
            estimated_completion_tokens=induced_bundle.estimated_completion_tokens,
        )

        # Semantically verify each L1 cluster once
        verified_clusters: dict[str, bool] = {}
        for u in target_units:
            uid = u["unitId"]
            for kind in ("intro", "outro"):
                ek = f"{uid}:{kind}"
                l1_e = book_cache["l1"]["edges"].get(ek)
                if not l1_e or not l1_e.get("hit"):
                    continue
                tid = str(l1_e.get("templateId") or "default")
                if tid in verified_clusters:
                    continue
                tr = book_cache["asr"].get(ek)
                rep_ws = normalize_transcript_words(tr, u["start"]) if tr else []
                ok_sem, _ = verify_l1_cluster_semantically(
                    cluster_kind=kind,
                    representative_words=rep_ws,
                    l1_start=float(l1_e["start"]),
                    l1_end=float(l1_e["end"]),
                    album_rules=full_bundle.rules,
                    chapter_title=u["title"],
                    chapter_dur=u["end"] - u["start"],
                )
                verified_clusters[tid] = ok_sem

        book_cache["l1"]["verifiedClusters"] = verified_clusters
        book_cache["sampledUnitIds"] = [u["unitId"] for u in sample_units]
        book_cache["inducedRules"] = [_public_rule_dict(r) for r in induced_bundle.rules]

        n_l1_tmpls = len(book_cache["l1"]["templates"].get("intro", [])) + len(
            book_cache["l1"]["templates"].get("outro", [])
        )
        tok_est = estimate_llm_tokens_per_book(
            full_bundle.prompt_payload,
            num_rules=max(1, len(full_bundle.rules)),
            l1_clusters=max(1, n_l1_tmpls),
        )
        book_cache["tokenEstimate"] = tok_est
        book_cache["promptPayload"] = full_bundle.prompt_payload
        book_cache["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        rows, segments, _, counts = self._evaluate_units(
            book=book,
            book_cache=book_cache,
            target_units=target_units,
            bundle=full_bundle,
            verified_clusters=verified_clusters,
            manual_overrides=manual_overrides,
            derived_l1_hits=derived_l1_hits,
            include_l1=True,
            classify_explicit_none=True,
        )

        # Build representative complete-block `references` from resolved sample chapters + human refs
        references: list[dict[str, Any]] = list(human_ref_records)
        seen_ref_ids = {r["id"] for r in references}
        row_by_ek = {r["edgeKey"]: r for r in rows}
        for u in sample_units:
            uid = u["unitId"]
            for kind in ("intro", "outro"):
                ek = f"{uid}:{kind}"
                pr = row_by_ek.get(ek)
                tr = book_cache["asr"].get(ek)
                if pr and pr["status"] == "present" and pr.get("range") and tr:
                    rs, re_ = float(pr["range"]["start"]), float(pr["range"]["end"])
                    sub_txt = "".join(
                        w["text"]
                        for w in tr.get("words", [])
                        if float(w["start"]) >= rs - 0.20 and float(w["end"]) <= re_ + 0.20
                    )
                    if len(sub_txt) >= 6:
                        rid = "ref-" + _sha256_str([book["bookId"], uid, kind, round(rs, 3), round(re_, 3)])[:20]
                        if rid not in seen_ref_ids:
                            seen_ref_ids.add(rid)
                            references.append(
                                {
                                    "id": rid,
                                    "albumId": book["bookId"],
                                    "unitId": uid,
                                    "kind": kind,
                                    "text": sub_txt,
                                    "start": round(rs, 4),
                                    "end": round(re_, 4),
                                    "duration": round(re_ - rs, 4),
                                    "approved": True,
                                    "approval": "v2-representative-sample",
                                }
                            )

        # Verify M4B adjacent pair coalescing
        coalesced_pairs: list[dict[str, Any]] = []
        if m4b and len(target_units) >= 2:
            sorted_u = sorted(target_units, key=lambda x: x["start"])
            for i in range(len(sorted_u) - 1):
                u_prev, u_next = sorted_u[i], sorted_u[i + 1]
                if abs(u_next["start"] - u_prev["end"]) <= 0.05:
                    r_out = row_by_ek.get(f"{u_prev['unitId']}:outro")
                    r_in = row_by_ek.get(f"{u_next['unitId']}:intro")
                    if r_out and r_in and r_out["status"] == "present" and r_in["status"] == "present":
                        coalesced_pairs.append(
                            verify_m4b_pair_coalescing(
                                outro_range=r_out["range"],
                                next_intro_range=r_in["range"],
                            )
                        )

        cache_file = self._book_cache_path(cache_dir, book["bookId"])
        _atomic_write_json_0600(cache_file, book_cache)

        wall_sec = round(time.monotonic() - t0, 4)
        return {
            "bookId": book["bookId"],
            "assetRevision": book["assetRevision"],
            "geometryRevision": book["geometryRevision"],
            "cacheFile": str(cache_file),
            "isM4b": m4b,
            "rules": [_public_rule_dict(r) for r in full_bundle.rules if not r.name.startswith("human-learned-")],
            "references": references,
            "rows": rows,
            "segments": segments,
            "counts": counts,
            "coalescedPairs": coalesced_pairs,
            "tokenEstimate": tok_est,
            "promptPayload": full_bundle.prompt_payload,
            "stats": {
                "wallSeconds": wall_sec,
                "l1ResolvedEdges": l1_zero_asr_count,
                "l2CachedEdges": l2_cached_count,
                "l2FreshEdges": l2_fresh_count,
                "absenceProbeSkippedEdges": absence_probe_skipped_count,
                "verifiedAbsentKinds": sorted(verified_absent_lookup.keys()),
            },
        }

    def handle_assist_chapter(self, req: dict[str, Any]) -> dict[str, Any]:
        cache_dir = pathlib.Path(req["cacheDir"])
        book = _normalize_book_payload(req["book"])
        allow_seed = bool(req.get("allowPhase1CacheSeed", True))
        transcribe_if_missing = bool(req.get("transcribeIfMissing", False))
        target_cid = req.get("chapterId")
        target_uid = req.get("unitId")

        unit = next(
            (
                u
                for u in book["units"]
                if (target_cid and u["chapterId"] == target_cid) or (target_uid and u["unitId"] == target_uid)
            ),
            None,
        )
        if unit is None:
            raise ValueError("Requested chapterId/unitId not found in book")

        book_cache = self._load_or_init_book_cache(cache_dir, book)
        if allow_seed:
            self._try_seed_from_phase1(book, book_cache, [unit])

        uid = unit["unitId"]
        dirty = False
        transcripts_out: list[dict[str, Any]] = []

        for kind in ("intro", "outro"):
            ek = f"{uid}:{kind}"
            rec = book_cache["asr"].get(ek)
            if rec is None and transcribe_if_missing:
                asr_eng = self._get_asr_engine()
                rec = asr_eng.transcribe_edge(
                    unit=unit,
                    kind=kind,
                    book_id=book["bookId"],
                    book_title=book["title"],
                )
                book_cache["asr"][ek] = rec
                dirty = True

            if rec is not None:
                stage_used = str(rec.get("stageUsed") or "sensevoice-small")
                transcripts_out.append(
                    {
                        "id": str(rec.get("cacheId") or f"v2-asr-{_sha256_str([uid, kind, rec.get('start'), rec.get('end')])[:20]}"),
                        "unitId": uid,
                        "chapterId": unit["chapterId"],
                        "kind": kind,
                        "start": float(rec["start"]),
                        "end": float(rec["end"]),
                        "duration": float(rec["duration"]),
                        "text": str(rec.get("text") or ""),
                        "spacedText": str(rec.get("spacedText") or ""),
                        "provider": f"{stage_used}-v2-local",
                        "modelId": self.combined_model_id,
                        "alignmentValid": bool(rec.get("alignmentValid", True)),
                        "reason": f"v2 VAD-segmented ASR ({stage_used}, {len(rec.get('vadSegments', []))} speech segments)",
                        "words": rec.get("words") or [],
                        "vadSegments": rec.get("vadSegments") or [],
                    }
                )

        if dirty:
            book_cache["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _atomic_write_json_0600(self._book_cache_path(cache_dir, book["bookId"]), book_cache)

        pred_rows_map: dict[str, Any] = {"intro": None, "outro": None}
        with contextlib.suppress(Exception):
            from engine.rule_induction import InducedRuleBundle

            raw_rules = book_cache.get("inducedRules") or []
            compiled_r, _ = self._compile_user_rules(raw_rules, book["bookId"], bool(book_cache["isM4b"]), [])
            tmp_bundle = InducedRuleBundle(
                album_id=book["bookId"],
                book_title=book["title"],
                rules=tuple(compiled_r),
                sampled_unit_ids=tuple(book_cache.get("sampledUnitIds") or []),
                rejected_candidates=(),
                prompt_payload={},
                estimated_prompt_tokens=0,
                estimated_completion_tokens=0,
            )
            p_rows, _, _, _ = self._evaluate_units(
                book=book,
                book_cache=book_cache,
                target_units=[unit],
                bundle=tmp_bundle,
                verified_clusters=book_cache["l1"].get("verifiedClusters") or {},
                manual_overrides={},
                derived_l1_hits={},
                include_l1=True,
                classify_explicit_none=True,
            )
            for pr in p_rows:
                pred_rows_map[pr["kind"]] = pr

        return {
            "chapterId": unit["chapterId"],
            "unitId": uid,
            "chapterVersion": unit.get("version") or book["geometryRevision"],
            "assetRevision": book["assetRevision"],
            "transcripts": transcripts_out,
            "l1Edges": {
                "intro": book_cache["l1"]["edges"].get(f"{uid}:intro"),
                "outro": book_cache["l1"]["edges"].get(f"{uid}:outro"),
            },
            "predictionRows": pred_rows_map,
        }

    def handle_match_rules(self, req: dict[str, Any]) -> dict[str, Any]:
        from engine.rule_induction import InducedRuleBundle

        t0 = time.monotonic()
        cache_dir = pathlib.Path(req["cacheDir"])
        book = _normalize_book_payload(req["book"])
        allow_seed = bool(req.get("allowPhase1CacheSeed", True))
        include_l1 = bool(req.get("includeL1", True))
        classify_none = bool(req.get("classifyExplicitNone", True))
        manual_overrides = req.get("manualOverrides") or {}
        raw_rules = req.get("rules")

        book_cache = self._load_or_init_book_cache(cache_dir, book)
        if allow_seed:
            self._try_seed_from_phase1(book, book_cache, book["units"])

        m4b = bool(book_cache["isM4b"])
        neg_streams = self._collect_negative_streams(
            book, book_cache, list(manual_overrides.get("negativeTexts") or [])
        )

        if raw_rules is None:
            raw_rules = book_cache.get("inducedRules") or []

        user_compiled, rejected_rules = self._compile_user_rules(raw_rules, book["bookId"], m4b, neg_streams)
        locked_edges = manual_overrides.get("lockedEdges") or {}
        target_units = [u for u in book["units"] if u.get("eligible", True)]

        human_rules, derived_l1_hits, human_ref_records = self._build_human_reference_artifacts(
            book=book,
            book_cache=book_cache,
            human_refs=list(manual_overrides.get("humanReferences") or []),
            negative_streams=neg_streams,
            target_units=target_units,
            locked_edges=locked_edges,
        )

        merged_map: dict[str, Any] = {}
        for r in [*human_rules, *user_compiled]:
            if r.id not in merged_map:
                merged_map[r.id] = r
        merged_rules = tuple(sorted(merged_map.values(), key=lambda x: (-x.priority, x.id)))

        bundle = InducedRuleBundle(
            album_id=book["bookId"],
            book_title=book["title"],
            rules=merged_rules,
            sampled_unit_ids=tuple(book_cache.get("sampledUnitIds") or []),
            rejected_candidates=tuple(x["reason"] for x in rejected_rules),
            prompt_payload=book_cache.get("promptPayload") or {},
            estimated_prompt_tokens=0,
            estimated_completion_tokens=0,
        )

        rows, segments, hits, counts = self._evaluate_units(
            book=book,
            book_cache=book_cache,
            target_units=target_units,
            bundle=bundle,
            verified_clusters=book_cache["l1"].get("verifiedClusters") or {},
            manual_overrides=manual_overrides,
            derived_l1_hits=derived_l1_hits,
            include_l1=include_l1,
            classify_explicit_none=classify_none,
        )

        counts_compat = {
            "matched": counts["present"],
            "present": counts["present"],
            "none": counts["none"],
            "manual": counts["manual"],
            "uncovered": counts["unresolved"],
            "unresolved": counts["unresolved"],
            "conflicts": counts["conflict"],
            "total": counts["total"],
            "completed": counts["completed"],
        }

        return {
            "bookId": book["bookId"],
            "assetRevision": book["assetRevision"],
            "geometryRevision": book["geometryRevision"],
            "compiledRules": [_public_rule_dict(r) for r in user_compiled],
            "rejectedRules": rejected_rules,
            "references": human_ref_records,
            "rows": rows,
            "hits": hits,
            "segments": segments,
            "counts": counts_compat,
            "wallSeconds": round(time.monotonic() - t0, 4),
        }

    def handle_induce_prompt(self, req: dict[str, Any]) -> dict[str, Any]:
        from engine.rule_induction import (
            build_album_rule_induction_prompt,
            estimate_llm_tokens_per_book,
            validate_induced_rule_specs,
        )
        from engine.text_norm import normalize_transcript_words

        cache_dir = pathlib.Path(req["cacheDir"])
        book = _normalize_book_payload(req["book"])
        book_cache = self._load_or_init_book_cache(cache_dir, book)
        if req.get("allowPhase1CacheSeed", True):
            self._try_seed_from_phase1(book, book_cache, book["units"])

        eligible_pool = [u for u in book["units"] if u.get("eligible", True)]
        sample_units = (
            eligible_pool
            if len(eligible_pool) <= 3
            else [eligible_pool[0], eligible_pool[len(eligible_pool) // 2], eligible_pool[-1]]
        )
        intro_txts = [
            book_cache["asr"][f"{u['unitId']}:intro"]["text"]
            for u in sample_units
            if f"{u['unitId']}:intro" in book_cache["asr"]
        ]
        outro_txts = [
            book_cache["asr"][f"{u['unitId']}:outro"]["text"]
            for u in sample_units
            if f"{u['unitId']}:outro" in book_cache["asr"]
        ]
        neg_streams = self._collect_negative_streams(book, book_cache, [])
        neg_txts = ["".join(w.text for w in nw[:80]) for nw in neg_streams[:3]]

        prompt_payload = build_album_rule_induction_prompt(
            album_id=book["bookId"],
            book_title=book["title"],
            intro_samples=intro_txts,
            outro_samples=outro_txts,
            negative_samples=neg_txts,
            is_m4b=bool(book_cache["isM4b"]),
        )
        tok_est = estimate_llm_tokens_per_book(prompt_payload)
        out: dict[str, Any] = {
            "promptPayload": prompt_payload,
            "tokenEstimate": tok_est,
        }

        cand_rules = req.get("candidateRules")
        if isinstance(cand_rules, list):
            norm_specs = [
                {
                    **r,
                    "max_gap": r.get("maxGapSyllables", r.get("max_gap")),
                    "allow_m4b_drift": r.get("allowM4bDrift", r.get("allow_m4b_drift", bool(book_cache["isM4b"]))),
                }
                for r in cand_rules
            ]
            valid_c, rej_c = validate_induced_rule_specs(norm_specs, book["bookId"], neg_streams)
            out["validatedRules"] = [_public_rule_dict(r) for r in valid_c]
            out["rejectedRules"] = rej_c
        return out

    def dispatch(self, req: dict[str, Any], emit_progress_fn: Any = None) -> dict[str, Any]:
        op = str(req.get("op") or "")
        if op in ("ping", "identity"):
            res = self.handle_identity()
        elif op == "recognize_book":
            res = self.handle_recognize_book(req, emit_progress_fn=emit_progress_fn)
        elif op == "assist_chapter":
            res = self.handle_assist_chapter(req)
        elif op == "match_rules":
            res = self.handle_match_rules(req)
        elif op == "induce_prompt":
            res = self.handle_induce_prompt(req)
        else:
            raise ValueError(f"Unsupported operation: {op!r}")
        return {
            "requestId": req.get("requestId"),
            "type": "result",
            "ok": True,
            "op": op,
            **res,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain", type=pathlib.Path, default=DEFAULT_TOOLCHAIN_PATH)
    parser.add_argument("--models-root", type=pathlib.Path, default=None)
    parser.add_argument("--ffmpeg", type=str, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--nice", type=int, default=10)
    args = parser.parse_args()

    real_stdout = sys.stdout
    # Redirect global sys.stdout to stderr so third-party libraries can NEVER pollute JSONL stream!
    sys.stdout = sys.stderr

    def write_jsonl(payload: dict[str, Any]) -> None:
        real_stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        real_stdout.flush()

    worker = BoundaryWorkerV2(
        toolchain_path=args.toolchain,
        models_root_override=args.models_root,
        ffmpeg_override=args.ffmpeg,
        threads=args.threads,
        nice_level=args.nice,
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req: dict[str, Any] = {}
        try:
            if len(line) > 32 * 1024 * 1024:
                raise ValueError("JSONL request exceeds 32MiB bound")
            req = json.loads(line)
            req_id = req.get("requestId")

            def emit_prog(ev: dict[str, Any]) -> None:
                write_jsonl({"requestId": req_id, **ev})

            reply = worker.dispatch(req, emit_progress_fn=emit_prog)
            write_jsonl(reply)
        except Exception as exc:
            write_jsonl(
                {
                    "requestId": req.get("requestId") if isinstance(req, dict) else None,
                    "type": "result",
                    "ok": False,
                    "op": req.get("op") if isinstance(req, dict) else None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )


if __name__ == "__main__":
    main()
