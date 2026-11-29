#!/usr/bin/env python3
"""
Independent Raw-Audio + Energy + Offline-ASR Spot-Checker for gold-120 & gold-holdout-40.
Decodes 16kHz PCM directly from private-formal-abs/sample-library/stage31/ via env/bin/ffmpeg
with network socket blocked. Verifies >= 3 chapters per book (28 chapters = 56 edges total).
"""
from __future__ import annotations
import json
import math
import os
import pathlib
import socket
import subprocess
import time
import numpy as np

# Block any external network calls strictly
def _blocked_connect(*args, **kwargs):
    raise RuntimeError("External network calls are strictly prohibited in verifier!")
socket.socket.connect = _blocked_connect  # type: ignore

ROOT = pathlib.Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124")
FFMPEG = str(ROOT / "env/bin/ffmpeg")
SENSEVOICE_DIR = str(ROOT / "env/models/FunAudioLLM-SenseVoiceSmall")
VERIF_DIR = ROOT / "verification"


def load_unit_file_map():
    bs = json.load(open(ROOT / "env/book-sources.json"))
    hc = json.load(open(ROOT / "env/holdout-chapters-20.json"))
    unit_map = {}
    for bid, b in bs.items():
        for u in b["units"]:
            unit_map[u["unitId"]] = u["parts"][0]
    for ch in hc["chapters"]:
        unit_map[ch["unitId"]] = ch["parts"][0]
    return unit_map


def decode_pcm16k(file_path: str, start_s: float, dur_s: float) -> np.ndarray:
    start_s = max(0.0, start_s)
    dur_s = max(0.05, dur_s)
    cmd = [
        FFMPEG, "-v", "error", "-nostdin",
        "-ss", f"{start_s:.4f}", "-t", f"{dur_s:.4f}",
        "-i", file_path,
        "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"
    ]
    res = subprocess.run(cmd, capture_output=True, check=True, timeout=60)
    pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm


def rms_dbfs(samples: np.ndarray) -> float:
    if len(samples) == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms < 1e-6:
        return -120.0
    return round(20.0 * math.log10(rms), 2)


def window_rms(pcm: np.ndarray, t0: float, t1: float, sr: int = 16000) -> float:
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(pcm), int(round(t1 * sr)))
    return rms_dbfs(pcm[i0:i1])


def clean_sv_text(raw: str) -> str:
    import re
    return re.sub(r"<\|[^|>]+\|>", "", raw).strip()


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"
    from funasr import AutoModel

    t0 = time.monotonic()
    sv_model = AutoModel(
        model=SENSEVOICE_DIR,
        device="cpu",
        ncpu=4,
        disable_update=True,
        disable_pbar=True,
        disable_log=True,
    )
    print(f"Loaded local SenseVoiceSmall in {time.monotonic() - t0:.2f}s (offline).")

    def asr_clip(pcm_slice: np.ndarray) -> str:
        if len(pcm_slice) < 1600:
            return ""
        # Split into <=20s chunks so SenseVoice never hallucinates
        texts = []
        step = 18 * 16000
        for off in range(0, len(pcm_slice), step):
            seg = pcm_slice[off:off + 20 * 16000]
            if len(seg) < 1600:
                continue
            out = sv_model.generate(input=seg, cache={}, language="zh", use_itn=False)
            if out and isinstance(out, list) and "text" in out[0]:
                texts.append(clean_sv_text(out[0]["text"]))
        return " | ".join(t for t in texts if t)

    unit_map = load_unit_file_map()
    g120 = json.load(open(ROOT / "gold/gold-120.json"))["edges"]
    gh40 = json.load(open(ROOT / "gold/gold-holdout-40.json"))["edges"]
    all_edges = [("gold-120", e) for e in g120] + [("gold-holdout-40", e) for e in gh40]

    # Select 28 chapters (56 edges): >= 4 chapters per book including all named hard cases
    SPOTLIGHT_CHAPTERS = [
        # 大魏读书人 (4 chapters = 8 edges)
        ("大魏读书人", "第1集"),
        ("大魏读书人", "第260集"),
        ("大魏读书人", "第520集"),
        ("大魏读书人", "第1039集"),
        # 宿命之环 (5 chapters = 10 edges)
        ("宿命之环", "001-483587"),
        ("宿命之环", "002-483277"),
        ("宿命之环", "003-482906"),
        ("宿命之环", "004-483475"),
        ("宿命之环", "009-483574"),
        # 不让江山 (4 chapters = 8 edges)
        ("不让江山", "000（楔子）"),
        ("不让江山", "001恰逢乱世"),
        ("不让江山", "1768火腿和狼烟"),
        ("不让江山", "2357后记"),
        # 异常生物见闻录 (4 chapters = 8 edges)
        ("异常生物见闻录", "0001-异常生物见闻录"),
        ("异常生物见闻录", "0433-异常生物见闻录"),
        ("异常生物见闻录", "0865-异常生物见闻录"),
        ("异常生物见闻录", "1728-异常生物见闻录"),
        # 诡秘之主 (6 chapters = 12 edges, spanning gold-120 & holdout-40)
        ("诡秘之主", "诡秘之主0001-绯红"),
        ("诡秘之主", "诡秘之主0104-最好的选择"),
        ("诡秘之主", "诡秘之主0156-令人震惊的苏茜"),
        ("诡秘之主", "诡秘之主1963"),
        ("诡秘之主", "诡秘之主0000-转运仪式"),
        ("诡秘之主", "诡秘之主2047-去面对"),
        # 深夜书屋 (7 chapters = 14 edges, spanning gold-120 & holdout-40)
        ("深夜书屋", "番外一百日"),
        ("深夜书屋", "第0049集"),
        ("深夜书屋", "第0149集"),
        ("深夜书屋", "第1399集"),
        ("深夜书屋", "第1564集"),
        ("深夜书屋", "第0024集"),
        ("深夜书屋", "第0025集"),
        ("深夜书屋", "第0174集"),
    ]

    selected_edges = []
    for ds_name, e in all_edges:
        for b_sub, t_sub in SPOTLIGHT_CHAPTERS:
            if b_sub in e["bookTitle"] and t_sub in e["title"]:
                selected_edges.append((ds_name, e))
                break

    print(f"Spot-checking {len(selected_edges)} edges ({len(selected_edges)//2} chapters) directly from stage31 audio...")

    audit_records = []
    anomalies = []

    for idx, (ds_name, e) in enumerate(selected_edges, 1):
        part = unit_map[e["unitId"]]
        fpath = part["filePath"]
        f_start = float(part["fileStart"])
        dur = float(e["chapterEnd"] - e["chapterStart"])
        kind = e["kind"]
        truth = e["truthStatus"]
        cr = e.get("coreRangeRel")
        fr = e.get("fullRangeRel")
        ann = e.get("chapterAnnouncementSpanRel")
        bz = e.get("bodyProtectedZoneRel")

        rec = {
            "dataset": ds_name,
            "bookTitle": e["bookTitle"],
            "title": e["title"],
            "kind": kind,
            "truthStatus": truth,
            "chapterDuration": round(dur, 3),
            "coreRangeRel": cr,
            "fullRangeRel": fr,
            "chapterAnnouncementSpanRel": ann,
            "bodyProtectedZoneRel": bz,
        }

        if kind == "intro":
            # Decode head window covering core/full + announcement + 6s of body (or first 25s if none)
            max_rel = 25.0
            if cr:
                max_rel = max(max_rel, cr[1] + 8.0)
            if fr:
                max_rel = max(max_rel, fr[1] + 8.0)
            max_rel = min(dur, max_rel)
            # For very long promos (e.g. 番外一百日 129s), decode [0..30s] AND [fr[1]-15s .. fr[1]+10s]
            if max_rel <= 55.0:
                pcm = decode_pcm16k(fpath, f_start, max_rel)
                rec["headFirst2sDbfs"] = window_rms(pcm, 0.0, min(2.0, max_rel))
                if truth == "present" and cr:
                    rec["coreInsideDbfs"] = window_rms(pcm, cr[0], cr[1])
                    rec["coreEndBoundaryDipDbfs"] = window_rms(pcm, max(0.0, cr[1] - 0.12), min(max_rel, cr[1] + 0.12))
                    rec["coreAsrText"] = asr_clip(pcm[int(cr[0]*16000):int(cr[1]*16000)])
                    if fr:
                        rec["extraBlockAsrText"] = asr_clip(pcm[int(cr[1]*16000):int(fr[1]*16000)])
                        rec["fullEndBoundaryDipDbfs"] = window_rms(pcm, max(0.0, fr[1] - 0.12), min(max_rel, fr[1] + 0.12))
                        after_s = fr[1]
                    else:
                        after_s = cr[1]
                    rec["postIntroSpeechAsrText"] = asr_clip(pcm[int(after_s*16000):int(min(max_rel, after_s + 8.0)*16000)])
                    rec["postIntroDbfs"] = window_rms(pcm, after_s + 0.15, min(max_rel, after_s + 3.0))
                else:
                    rec["noneHeadAsrText"] = asr_clip(pcm[:int(min(max_rel, 18.0)*16000)])
                    rec["noneHeadDbfs"] = window_rms(pcm, 0.0, min(max_rel, 10.0))
            else:
                # Long intro (e.g. 番外一百日 129s)
                pcm_head = decode_pcm16k(fpath, f_start, 28.0)
                t_tail0 = max(0.0, fr[1] - 15.0)
                pcm_tran = decode_pcm16k(fpath, f_start + t_tail0, min(dur - t_tail0, 25.0))
                rec["coreAsrText"] = asr_clip(pcm_head[:int(cr[1]*16000)])
                rec["promoTailAsrText"] = asr_clip(pcm_tran[:int((fr[1] - t_tail0)*16000)])
                rec["postIntroSpeechAsrText"] = asr_clip(pcm_tran[int((fr[1] - t_tail0)*16000):])
                rec["fullEndBoundaryDipDbfs"] = window_rms(pcm_tran, fr[1] - t_tail0 - 0.12, fr[1] - t_tail0 + 0.12)
        else:
            # Outro: decode around body_end / core_start / chapter_end
            if truth == "present" and cr:
                span_dur = dur - cr[0]
                if span_dur <= 50.0:
                    w0 = max(0.0, cr[0] - 8.0)
                    pcm = decode_pcm16k(fpath, f_start + w0, dur - w0)
                    rec["preOutroBodyTailAsrText"] = asr_clip(pcm[:int((cr[0] - w0)*16000)])
                    rec["coreOutroAsrText"] = asr_clip(pcm[int((cr[0] - w0)*16000):int((cr[1] - w0)*16000)])
                    rec["coreStartDipDbfs"] = window_rms(pcm, cr[0] - w0 - 0.15, cr[0] - w0 + 0.10)
                    rec["last2sDbfs"] = window_rms(pcm, max(0.0, dur - w0 - 2.0), dur - w0)
                    if cr[1] < dur - 0.2:
                        rec["afterOutroBeforeChEndAsrText"] = asr_clip(pcm[int((cr[1] - w0)*16000):])
                else:
                    # Long outro (e.g. 大魏 1039 promo 69s, 深夜书屋 1564 wrapup+promo 319s)
                    w0 = max(0.0, (fr[0] if fr else cr[0]) - 8.0)
                    pcm_head = decode_pcm16k(fpath, f_start + w0, 26.0)
                    w_core0 = max(0.0, cr[0] - 5.0)
                    pcm_core = decode_pcm16k(fpath, f_start + w_core0, min(28.0, dur - w_core0))
                    pcm_end = decode_pcm16k(fpath, f_start + max(0.0, dur - 15.0), min(15.0, dur))
                    rec["aroundFullStartAsrText"] = asr_clip(pcm_head)
                    rec["aroundCoreStartAsrText"] = asr_clip(pcm_core)
                    rec["tailEndAsrText"] = asr_clip(pcm_end)
                    rec["last2sDbfs"] = window_rms(pcm_end, max(0.0, len(pcm_end)/16000 - 2.0), len(pcm_end)/16000)
            else:
                # truth == none outro: check last 18s of chapter
                w0 = max(0.0, dur - 18.0)
                pcm = decode_pcm16k(fpath, f_start + w0, dur - w0)
                rec["noneTailAsrText"] = asr_clip(pcm)
                rec["last2sDbfs"] = window_rms(pcm, max(0.0, dur - w0 - 2.0), dur - w0)

        audit_records.append(rec)
        print(
            f"[{idx:02d}/{len(selected_edges)}] {e['bookTitle'][:10]} | {e['title'][:18]:<18} | {kind:<5} | {truth:<7} | "
            f"core={cr} full={fr} -> {json.dumps({k: v for k, v in rec.items() if 'AsrText' in k or 'Dbfs' in k}, ensure_ascii=False)[:190]}",
            flush=True,
        )

    out_path = VERIF_DIR / "gold_spotcheck_60edges.json"
    out_path.write_text(json.dumps({
        "spotCheckedEdgeCount": len(audit_records),
        "spotCheckedChapterCount": len(audit_records) // 2,
        "records": audit_records,
    }, ensure_ascii=False, indent=2) + "\n")
    print(f"\nSaved independent audio spot-check report to {out_path}")


if __name__ == "__main__":
    main()
