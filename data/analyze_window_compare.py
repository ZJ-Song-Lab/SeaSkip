"""Aggregate direct and counterfactual timing for the native-window comparison.

Expected local layout under runs/window_compare:
  {320,640}/runs/{detonly,full,skip}_r{1..5}.csv[.json]
  {320,640}/runs/{detonly,full,skip}_r{1..5}.csv.run_audit.json
  audit/{size}_{mode}_r{round}_{before,after}.log

Direct wall-clock comparisons are kept separate from same-run counterfactual
stage estimates. No replay/projection timing is produced by this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from scipy.stats import ttest_rel

N_SCENES = 1962
MODES = ("detonly", "full", "skip")
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
       7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def describe(values: list[float]) -> dict:
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    half_width = T95.get(len(values), 1.96) * sd / math.sqrt(len(values))
    return {
        "n": len(values), "mean": mean, "sample_sd": sd,
        "min": min(values), "max": max(values),
        "ci95_half_width": half_width,
        "ci95": [mean - half_width, mean + half_width],
        "values": values,
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def paired_p(a: list[float], b: list[float]) -> float | None:
    p = float(ttest_rel(a, b).pvalue)
    return p if math.isfinite(p) else None


def per_scene_stage_costs(path: Path, size: int) -> list[float]:
    windows_per_scene = 4 if size == 640 else 9
    costs = [0.0] * N_SCENES
    with path.open(newline="", encoding="utf-8") as f:
        for expected_idx, row in enumerate(csv.DictReader(f)):
            assert int(row["idx"]) == expected_idx
            scene_idx = expected_idx // windows_per_scene
            costs[scene_idx] += sum(float(row[k]) for k in (
                "decode_ms", "gprep_ms", "gate_ms", "prep_ms", "det_ms"))
    return costs


def load_run(size: int, mode: str, round_idx: int, root: Path) -> dict:
    stem = root / str(size) / "runs" / f"{mode}_r{round_idx}.csv"
    sidecar = load_json(Path(str(stem) + ".json"))
    audit = load_json(Path(str(stem) + ".run_audit.json"))
    assert sidecar["mode"] == mode and sidecar["patch_size"] == size
    assert sidecar["n_patches"] == (7848 if size == 640 else 17658)
    assert audit["return_code"] == 0
    before = root / "audit" / f"{size}_{mode}_r{round_idx}_before.log"
    after = root / "audit" / f"{size}_{mode}_r{round_idx}_after.log"
    assert before.is_file() and after.is_file()
    before_lines = before.read_text(encoding="utf-8", errors="replace").splitlines()
    sidecar.update({
        "csv": str(stem), "round": round_idx,
        "external_wall_ms": audit["external_wall_ms"],
        "loadavg_before": before_lines[2] if len(before_lines) > 2 else None,
        "audit_before": str(before), "audit_after": str(after),
        "per_scene_stage_ms": per_scene_stage_costs(stem, size),
    })
    return sidecar


def output_signature(path: Path, mode: str) -> str:
    fields = ["n_det", "boxes"]
    if mode == "skip":
        fields = ["gate_pred", "p_empty", "p_simple", "p_complex", "ran_det"] + fields
    digest = hashlib.sha256()
    with path.open(newline="", encoding="utf-8") as f:
        for expected_idx, row in enumerate(csv.DictReader(f)):
            assert int(row["idx"]) == expected_idx
            for field in fields:
                digest.update(row[field].encode("utf-8"))
                digest.update(b"\0")
    return digest.hexdigest()


def compare_detections(full_path: Path, other_path: Path,
                       conditional: bool) -> dict:
    mismatches = []
    compared = 0
    with full_path.open(newline="", encoding="utf-8") as ff, \
            other_path.open(newline="", encoding="utf-8") as of:
        for fr, orow in zip(csv.DictReader(ff), csv.DictReader(of), strict=True):
            assert fr["idx"] == orow["idx"]
            if conditional and orow["ran_det"] != "1":
                continue
            compared += 1
            if fr["n_det"] != orow["n_det"] or fr["boxes"] != orow["boxes"]:
                mismatches.append(int(fr["idx"]))
    return {"n_compared": compared, "n_mismatch": len(mismatches),
            "mismatch_indices_first50": mismatches[:50]}


def counterfactual(full: dict, skip: dict) -> dict:
    n = full["n_patches"]
    stages = full["stage_total_ms"]
    run_rate = skip["n_detector_executed"] / n
    decode = stages["decode"] / n
    gprep = stages["gprep"] / n
    gate = stages["gate"] / n
    prep = stages["prep"] / n
    det = stages["det"] / n
    baseline = decode + prep + det
    seaskip = decode + gprep + gate + run_rate * (prep + det)
    return {
        "run_rate": run_rate,
        "baseline_stage_ms_per_patch": baseline,
        "seaskip_stage_ms_per_patch": seaskip,
        "save_fraction": (baseline - seaskip) / baseline,
        "break_even_skip_rate": (gprep + gate) / (prep + det),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path(__file__).parent / "runs" / "window_compare")
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    root = args.root
    rounds = list(range(1, args.rounds + 1))
    runs = {(size, mode, r): load_run(size, mode, r, root)
            for size in (320, 640) for mode in MODES for r in rounds}
    result = {
        "protocol": {
            "rounds": args.rounds, "size_order": "alternating by round",
            "mode_order": "rotating by round", "warmups_excluded": True,
            "direct": "measured whole-stream wall time from each run sidecar",
            "counterfactual": "full-run stage means plus paired skip-run execution rate",
            "scene_stage_sum_analysis": "per-patch measured stages summed by scene and averaged over rounds; paired t-tests across scenes; separate from whole-stream wall time",
            "n_scenes": N_SCENES,
        },
        "artifact_sha256": (root / "audit" / "artifact_sha256.txt").read_text(
            encoding="utf-8").splitlines(),
        "sizes": {},
    }
    scene_stage_mean = {}
    for size in (320, 640):
        pairs = []
        repeat_signatures = {mode: [] for mode in MODES}
        consistency = []
        for r in rounds:
            direct = {mode: runs[size, mode, r] for mode in MODES}
            detonly, full, skip = (direct[m] for m in MODES)
            det_wall = detonly["stream_wall_ms"]
            full_wall = full["stream_wall_ms"]
            skip_wall = skip["stream_wall_ms"]
            pairs.append({
                "round": r,
                "direct": {
                    "detonly_wall_ms": det_wall, "full_wall_ms": full_wall,
                    "skip_wall_ms": skip_wall,
                    "detonly_ms_per_scene": det_wall / N_SCENES,
                    "full_ms_per_scene": full_wall / N_SCENES,
                    "skip_ms_per_scene": skip_wall / N_SCENES,
                    "skip_save_vs_detonly": (det_wall - skip_wall) / det_wall,
                    "skip_save_vs_full": (full_wall - skip_wall) / full_wall,
                    "full_overhead_vs_detonly": (full_wall - det_wall) / det_wall,
                    "skip_rate": skip["n_skipped"] / skip["n_patches"],
                    "detonly_wall_stage_residual_ms_per_scene": (
                        det_wall - sum(detonly["stage_total_ms"].values())) / N_SCENES,
                    "full_wall_stage_residual_ms_per_scene": (
                        full_wall - sum(full["stage_total_ms"].values())) / N_SCENES,
                    "skip_wall_stage_residual_ms_per_scene": (
                        skip_wall - sum(skip["stage_total_ms"].values())) / N_SCENES,
                },
                "counterfactual_full_skip": counterfactual(full, skip),
                "external_wall_ms": {m: direct[m]["external_wall_ms"] for m in MODES},
                "loadavg_before": {m: direct[m]["loadavg_before"] for m in MODES},
            })
            for mode in MODES:
                repeat_signatures[mode].append(output_signature(Path(direct[mode]["csv"]), mode))
            consistency.append({
                "round": r,
                "full_vs_detonly": compare_detections(Path(full["csv"]), Path(detonly["csv"]), False),
                "full_vs_skip_on_executed": compare_detections(Path(full["csv"]), Path(skip["csv"]), True),
            })
        for mode in MODES:
            scene_stage_mean[size, mode] = [
                statistics.fmean(values) for values in zip(
                    *(runs[size, mode, r]["per_scene_stage_ms"] for r in rounds),
                    strict=True)
            ]
        det_scenes = scene_stage_mean[size, "detonly"]
        full_scenes = scene_stage_mean[size, "full"]
        skip_scenes = scene_stage_mean[size, "skip"]
        scene_stage_analysis = {
            "n_scenes": N_SCENES,
            "mean_ms_per_scene": {
                mode: statistics.fmean(scene_stage_mean[size, mode]) for mode in MODES
            },
            "skip_saving_vs_detonly_ms_per_scene": statistics.fmean(
                a - b for a, b in zip(det_scenes, skip_scenes, strict=True)),
            "skip_saving_vs_detonly_paired_ttest_p": paired_p(det_scenes, skip_scenes),
            "full_overhead_vs_detonly_ms_per_scene": statistics.fmean(
                a - b for a, b in zip(full_scenes, det_scenes, strict=True)),
            "full_vs_detonly_paired_ttest_p": paired_p(det_scenes, full_scenes),
        }
        direct_keys = [
            "detonly_wall_ms", "full_wall_ms", "skip_wall_ms",
            "detonly_ms_per_scene", "full_ms_per_scene", "skip_ms_per_scene",
            "skip_save_vs_detonly", "skip_save_vs_full", "full_overhead_vs_detonly",
            "skip_rate", "detonly_wall_stage_residual_ms_per_scene",
            "full_wall_stage_residual_ms_per_scene", "skip_wall_stage_residual_ms_per_scene",
        ]
        counter_keys = ["run_rate", "baseline_stage_ms_per_patch",
                        "seaskip_stage_ms_per_patch", "save_fraction",
                        "break_even_skip_rate"]
        size_report = {
            "direct_summary": {k: describe([p["direct"][k] for p in pairs]) for k in direct_keys},
            "whole_stream_paired_tests": {
                "n_independent_stream_runs": args.rounds,
                "skip_saving_vs_detonly_ms": describe([
                    p["direct"]["detonly_wall_ms"] - p["direct"]["skip_wall_ms"]
                    for p in pairs]),
                "skip_saving_vs_detonly_paired_ttest_p": paired_p(
                    [p["direct"]["detonly_wall_ms"] for p in pairs],
                    [p["direct"]["skip_wall_ms"] for p in pairs]),
                "full_overhead_vs_detonly_ms": describe([
                    p["direct"]["full_wall_ms"] - p["direct"]["detonly_wall_ms"]
                    for p in pairs]),
                "full_vs_detonly_paired_ttest_p": paired_p(
                    [p["direct"]["full_wall_ms"] for p in pairs],
                    [p["direct"]["detonly_wall_ms"] for p in pairs]),
            },
            "counterfactual_summary": {k: describe([p["counterfactual_full_skip"][k] for p in pairs])
                                       for k in counter_keys},
            "repeat_output_determinism": {m: len(set(sigs)) == 1
                                           for m, sigs in repeat_signatures.items()},
            "detection_consistency": consistency,
            "scene_stage_sum_analysis": scene_stage_analysis,
            "per_round": pairs,
        }
        size_report["status"] = "pass" if all(
            all(c[k]["n_mismatch"] == 0 for k in ("full_vs_detonly", "full_vs_skip_on_executed"))
            for c in consistency) and all(size_report["repeat_output_determinism"].values()) else "fail"
        result["sizes"][str(size)] = size_report
    result["cross_size_direct"] = {}
    for mode in MODES:
        v320 = result["sizes"]["320"]["direct_summary"][f"{mode}_ms_per_scene"]["mean"]
        v640 = result["sizes"]["640"]["direct_summary"][f"{mode}_ms_per_scene"]["mean"]
        result["cross_size_direct"][mode] = {
            "ms_per_scene_320": v320, "ms_per_scene_640": v640,
            "relative_change_320_vs_640": (v320 - v640) / v640,
            "scene_stage_sum_mean_ms_per_scene_320": statistics.fmean(
                scene_stage_mean[320, mode]),
            "scene_stage_sum_mean_ms_per_scene_640": statistics.fmean(
                scene_stage_mean[640, mode]),
            "scene_stage_sum_paired_ttest_p": paired_p(
                scene_stage_mean[320, mode], scene_stage_mean[640, mode]),
        }
    result["status"] = "pass" if all(result["sizes"][s]["status"] == "pass"
                                      for s in ("320", "640")) else "fail"
    out = root / "window_timing.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "cross_size_direct": result["cross_size_direct"],
                      "direct_summary": {s: result["sizes"][s]["direct_summary"]
                                         for s in ("320", "640")}}, indent=2))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
