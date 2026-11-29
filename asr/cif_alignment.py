"""Idempotent FunASR 1.4.14 Paraformer CIF argument-order fix for v2 ASR.

FunASR 1.4.14 Paraformer.inference calls:
    ts_prediction_lfr6_standard(timestamp_pre_peak_index, timestamp_alphas, ...)
whereas ts_prediction_lfr6_standard is declared:
    def ts_prediction_lfr6_standard(us_alphas, us_peaks, char_list, ...)

This module verifies the exact signature and AST call site before installing an
idempotent wrapper that swaps (peaks, alphas) -> (alphas, peaks) on cloned
tensors without mutating site-packages.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any

VERSION = "paraformer-cif-argument-order-v2"


def install(module: Any, toolkit_version: str, collect_comparison: bool = False) -> list[dict[str, Any]]:
    """Install the Paraformer CIF timestamp argument-order fix idempotently."""
    if getattr(module, "_abs_cif_fix_installed", False):
        obs = getattr(module, "_abs_cif_observations", None)
        if isinstance(obs, list):
            return obs
        obs = []
        module._abs_cif_observations = obs
        return obs

    if toolkit_version != "1.4.14":
        raise ValueError(f"Unverified FunASR CIF compatibility version: {toolkit_version}")

    original = module.ts_prediction_lfr6_standard
    params = list(inspect.signature(original).parameters)[:2]
    if params != ["us_alphas", "us_peaks"]:
        raise ValueError(f"Unverified CIF timestamp signature: {params}")

    tree = ast.parse(textwrap.dedent(inspect.getsource(module.Paraformer.inference)))
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "ts_prediction_lfr6_standard"
    ]
    if (
        len(calls) != 1
        or len(calls[0].args) < 2
        or [getattr(n, "id", None) for n in calls[0].args[:2]]
        != ["timestamp_pre_peak_index", "timestamp_alphas"]
    ):
        raise ValueError("Unverified Paraformer CIF call site")

    observations: list[dict[str, Any]] = []

    def corrected(peaks: Any, alphas: Any, tokens: Any, **kwargs: Any) -> Any:
        weights = alphas.detach().clone()
        fires = peaks.detach().clone()
        result = original(weights, fires, tokens, **kwargs)
        observation: dict[str, Any] = {
            "policy": VERSION,
            "frames": int(peaks.shape[-1]),
            "rawPeakCount": int((peaks >= 1.0 - 1e-4).sum().item()),
            "alphaThresholdCount": int((alphas >= 1.0 - 1e-4).sum().item()),
            "alphaSum": float(alphas.sum().item()),
            "decodedTokens": len(tokens),
            "zeroWeightFrames": int((alphas == 0).sum().item()),
            "upsampleRate": kwargs.get("upsample_rate", 3),
            "vadOffsetMilliseconds": kwargs.get("vad_offset", 0),
        }
        if collect_comparison:
            wrong = original(peaks.detach().clone(), alphas.detach().clone(), list(tokens), **kwargs)
            observation.update(
                tokens=list(tokens),
                wrongTimestampMilliseconds=wrong[1],
                correctedTimestampMilliseconds=result[1],
            )
        observations.append(observation)
        return result

    module.ts_prediction_lfr6_standard = corrected
    module._abs_cif_fix_installed = True
    module._abs_cif_observations = observations
    return observations
