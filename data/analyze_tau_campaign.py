#!/usr/bin/env python
"""Validate and analyze a frozen-threshold detonly/skip board campaign.

Five paired whole-stream runs are the independent timing units. Scenes are
used for accuracy and secondary stage-residual analyses, not as substitutes
for independent timing runs. Existing argmax campaign outputs are not read or
modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from analyze_window_compare import describe
from calibrate_scene_threshold import verify
from eval_skip_ap_roc import evaluate_scene_level, load_csv_boxes

PROJECT = Path(__file__).resolve().parents[1]
SIZES = (320, 640)
GATE_FIELDS = ("gate_pred", "p_empty", "p_simple", "p_complex")
DET_FIELDS = ("ran_det", "n_det", "boxes")
OUTPUT_FIELDS = ("idx", "file") + GATE_FIELDS + DET_FIELDS
STAGES = ("decode", "gprep", "gate", "prep", "det")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_ready(value):
    """Convert NumPy values and undefined statistics to strict JSON values."""
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def verify_artifact_manifests(artifact_text: str, manifests: dict[str, Path]) -> dict:
    entries = []
    for line in artifact_text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            entries.append((parts[0], parts[1].lstrip("*")))
    checks = {}
    for label, path in manifests.items():
        digest = sha256(path)
        matches = [remote for remote_digest, remote in entries
                   if remote_digest == digest and Path(remote).name == path.name]
        assert matches, f"local {label} file is absent from the board artifact hash list"
        checks[label] = {"file": str(path.resolve()), "sha256": digest,
                         "artifact_entries": matches}
    return checks


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def output_signature(rows: list[dict[str, str]], fields=OUTPUT_FIELDS) -> str:
    payload = [[row[field] for field in fields] for row in rows]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def mismatch_indices(a, b, fields, mask=None) -> list[int]:
    out = []
    for idx, (ra, rb) in enumerate(zip(a, b, strict=True)):
        if mask is not None and not mask(ra, rb):
            continue
        if any(ra[field] != rb[field] for field in fields):
            out.append(idx)
    return out


def mismatch_report(a, b, fields, mask=None) -> dict:
    indices = mismatch_indices(a, b, fields, mask)
    return {"n_mismatch": len(indices), "mismatch_indices": indices[:50]}


def default_manifest(dataset: str, size: int) -> Path:
    if dataset == "rsdd":
        return PROJECT / f"data/board/rsdd/{size}/patch_stream_rsdd_test.json"
    if size == 320:
        return PROJECT / "data/runs/window_compare/320/board/patch_stream_hrsid_test.json"
    return PROJECT / "data/runs/window_compare/640/board/patch_stream_hrsid_test.json"


def load_run(runs_dir: Path, name: str, mode: str, size: int, n: int, tau: float):
    csv_path = runs_dir / f"{name}.csv"
    sidecar_path = Path(str(csv_path) + ".json")
    audit_path = Path(str(csv_path) + ".run_audit.json")
    rows = read_rows(csv_path)
    sidecar = load_json(sidecar_path)
    audit = load_json(audit_path)
    assert len(rows) == sidecar["n_patches"] == n
    assert sidecar["status"] == "complete"
    assert sidecar["mode"] == mode and sidecar["patch_size"] == size
    assert sidecar["n_detector_executed"] + sidecar["n_skipped"] == n
    assert audit["return_code"] == 0 and audit["external_wall_ms"] > 0
    assert sidecar["stream_wall_ms"] > 0
    for stage in STAGES:
        assert np.isfinite(sidecar["stage_total_ms"][stage])
    if mode == "skip":
        assert sidecar["threshold_policy"] == "p_empty_gt_threshold"
        assert np.float32(sidecar["empty_threshold"]) == np.float32(tau)
        assert sidecar["n_skipped"] == sum(row["ran_det"] == "0" for row in rows)
    else:
        assert sidecar["n_detector_executed"] == n and sidecar["n_skipped"] == 0
        assert all(row["ran_det"] == "1" for row in rows)
    audit_dir = runs_dir.parent.parent / "audit"
    before_path = audit_dir / f"{size}_{name}_before.log"
    after_path = audit_dir / f"{size}_{name}_after.log"
    assert before_path.is_file() and after_path.is_file()
    return {"csv": csv_path, "rows": rows, "sidecar": sidecar, "audit": audit,
            "before_load": before_path.read_text(encoding="utf-8").strip(),
            "after_load": after_path.read_text(encoding="utf-8").strip()}


def validate_rows(rows, patches) -> None:
    for idx, (row, patch) in enumerate(zip(rows, patches, strict=True)):
        assert int(row["idx"]) == idx == patch["idx"]
        if "file" in patch:
            assert Path(row["file"]).name == Path(patch["file"]).name
        n_det = int(row["n_det"])
        n_boxes = 0 if row["boxes"] in ("", "-") else len(row["boxes"].split("|"))
        assert n_det == n_boxes
        if row["ran_det"] == "0":
            assert n_det == 0


def describe_rounds(runs: list[dict], value_fn) -> dict:
    return describe([value_fn(run) for run in runs])


def residual_ms_per_scene(run: dict, n_scenes: int) -> float:
    sidecar = run["sidecar"]
    stage_sum = sum(sidecar["stage_total_ms"][stage] for stage in STAGES)
    return (sidecar["stream_wall_ms"] - stage_sum) / n_scenes


def external_overhead_ms_per_scene(run: dict, n_scenes: int) -> float:
    return (run["audit"]["external_wall_ms"] - run["sidecar"]["stream_wall_ms"]) / n_scenes


def paired_summary(detonly: list[dict], skip: list[dict]) -> dict:
    det_wall = np.array([run["audit"]["external_wall_ms"] for run in detonly], dtype=float)
    skip_wall = np.array([run["audit"]["external_wall_ms"] for run in skip], dtype=float)
    det_stream = np.array([run["sidecar"]["stream_wall_ms"] for run in detonly], dtype=float)
    skip_stream = np.array([run["sidecar"]["stream_wall_ms"] for run in skip], dtype=float)
    saving = det_wall - skip_wall
    fraction = 1.0 - skip_wall / det_wall
    stream_saving = det_stream - skip_stream
    return {
        "n": len(det_wall),
        "unit": "independent paired whole-stream runs",
        "external_wall_saving_ms": dict(describe(saving.tolist()),
            p_value_paired_t=float(stats.ttest_rel(det_wall, skip_wall).pvalue)),
        "external_wall_saving_fraction": describe(fraction.tolist()),
        "internal_stream_wall_saving_ms": dict(describe(stream_saving.tolist()),
            p_value_paired_t=float(stats.ttest_rel(det_stream, skip_stream).pvalue)),
        "internal_stream_wall_saving_fraction": describe((stream_saving / det_stream).tolist()),
    }


def per_round_timing(detonly: list[dict], skip: list[dict], n_scenes: int) -> list[dict]:
    out = []
    for d, s in zip(detonly, skip, strict=True):
        dw = d["audit"]["external_wall_ms"]
        sw = s["audit"]["external_wall_ms"]
        out.append({
            "round": len(out) + 1,
            "detonly_external_wall_ms": dw,
            "skip_external_wall_ms": sw,
            "external_wall_saving_ms": dw - sw,
            "external_wall_saving_fraction": 1.0 - sw / dw,
            "detonly_stream_wall_ms": d["sidecar"]["stream_wall_ms"],
            "skip_stream_wall_ms": s["sidecar"]["stream_wall_ms"],
            "detonly_residual_ms_per_scene": residual_ms_per_scene(d, n_scenes),
            "skip_residual_ms_per_scene": residual_ms_per_scene(s, n_scenes),
            "detonly_external_overhead_ms_per_scene": external_overhead_ms_per_scene(d, n_scenes),
            "skip_external_overhead_ms_per_scene": external_overhead_ms_per_scene(s, n_scenes),
            "detonly_before_load": d["before_load"],
            "detonly_after_load": d["after_load"],
            "skip_before_load": s["before_load"],
            "skip_after_load": s["after_load"],
        })
    return out


def direct_summary(detonly: list[dict], skip: list[dict], full: dict, n_scenes: int) -> dict:
    out = {}
    for mode, runs in (("detonly", detonly), ("skip", skip)):
        out[f"{mode}_wall_ms"] = describe_rounds(runs, lambda r: r["audit"]["external_wall_ms"])
        out[f"{mode}_stream_wall_ms"] = describe_rounds(runs, lambda r: r["sidecar"]["stream_wall_ms"])
        out[f"{mode}_ms_per_scene"] = describe_rounds(
            runs, lambda r: r["audit"]["external_wall_ms"] / n_scenes)
        out[f"{mode}_ms_per_patch"] = describe_rounds(runs, lambda r: r["sidecar"]["wall_ms_per_patch"])
        out[f"{mode}_wall_stage_residual_ms_per_scene"] = describe_rounds(
            runs, lambda r: residual_ms_per_scene(r, n_scenes))
        out[f"{mode}_external_overhead_ms_per_scene"] = describe_rounds(
            runs, lambda r: external_overhead_ms_per_scene(r, n_scenes))
    fractions = [1.0 - s["audit"]["external_wall_ms"] / d["audit"]["external_wall_ms"]
                 for d, s in zip(detonly, skip, strict=True)]
    out["skip_save_vs_detonly"] = describe(fractions)
    out["skip_rate"] = describe([run["sidecar"]["skip_rate"] for run in skip])
    out["full_reference"] = {
        "external_wall_ms": full["audit"]["external_wall_ms"],
        "stream_wall_ms": full["sidecar"]["stream_wall_ms"],
        "wall_stage_residual_ms_per_scene": residual_ms_per_scene(full, n_scenes),
        "note": "accuracy reference only; excluded from five-round paired timing tests",
    }
    return out


def scene_stage_analysis(patches, detonly: list[dict], skip: list[dict]) -> dict:
    patch_scenes = [patch["scene_id"] for patch in patches]
    scenes = list(dict.fromkeys(patch_scenes))
    result = {"n_scenes": len(scenes),
              "unit": "scene means after averaging five runs; secondary analysis"}
    for mode, runs in (("detonly", detonly), ("skip", skip)):
        per_scene = defaultdict(list)
        for run in runs:
            per_round = defaultdict(list)
            for patch, row in zip(patches, run["rows"], strict=True):
                stage_sum = sum(float(row[field]) for field in
                                ("decode_ms", "gprep_ms", "gate_ms", "prep_ms", "det_ms"))
                per_round[patch["scene_id"]].append(stage_sum)
            for scene in scenes:
                per_scene[scene].append(float(np.mean(per_round[scene])))
        result[mode] = {scene: float(np.mean(values)) for scene, values in per_scene.items()}
    a = np.array([result["detonly"][scene] for scene in scenes])
    b = np.array([result["skip"][scene] for scene in scenes])
    result["detonly_describe"] = describe(a.tolist())
    result["skip_describe"] = describe(b.tolist())
    result["paired_skip_minus_detonly"] = dict(describe((b - a).tolist()),
        p_value_paired_t=float(stats.ttest_rel(b, a).pvalue))
    return result


def compact_accuracy(report: dict) -> dict:
    full = report["metrics"]["full"]
    skip = report["metrics"]["skip"]
    safety = report["skip_safety"]
    return {
        "full": full,
        "skip": skip,
        "ap50_drop_vs_full": full["ap50"] - skip["ap50"],
        "recall_change_vs_full": report["skip_minus_full"]["recall_at_output"],
        "n_unique_gt": report["n_unique_gt"],
        "n_unique_gt_lost_vs_full": safety["n_unique_gt_lost_vs_full"],
        "unique_gt_lost_vs_full": safety["unique_gt_lost_vs_full"],
        "skip_safety": safety,
        "stratified_safety": report.get("stratified_safety", {}),
    }


def analyze_size(size: int, args, frozen: dict, protocol: dict) -> dict:
    manifest_path = (args.manifest_320 if size == 320 else args.manifest_640) or default_manifest(args.dataset, size)
    stream = load_json(manifest_path)
    patches = stream["patches"]
    meta = stream["meta"]
    n = len(patches)
    assert meta["dataset"] == args.dataset and meta["split"] == "test"
    assert meta["patch"] == size and meta["n_patches"] == n
    n_scenes = meta["n_scenes"]
    assert len({patch["scene_id"] for patch in patches}) == n_scenes

    selection_path = Path(frozen[str(size)]["selection_json"])
    assert sha256(selection_path) == frozen[str(size)]["selection_sha256"]
    selection = load_json(selection_path)
    assert selection["protocol_sha256"] == sha256(PROJECT / "data/runs/tau_calib/selection_protocol.json")
    tau = float(frozen[str(size)]["tau"])
    assert float(selection["selected"]["tau"]) == tau

    runs_dir = args.root / str(size) / "runs"
    full_warmup = load_run(runs_dir, "full_rwarmup", "full", size, n, tau)
    full = load_run(runs_dir, "full_r0", "full", size, n, tau)
    detonly = [load_run(runs_dir, f"detonly_r{r}", "detonly", size, n, tau)
               for r in range(1, args.rounds + 1)]
    skip = [load_run(runs_dir, f"skip_r{r}", "skip", size, n, tau)
             for r in range(1, args.rounds + 1)]
    for run in [full_warmup, full] + detonly + skip:
        validate_rows(run["rows"], patches)

    eval_dir = args.root / str(size) / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    verification = []
    for idx, run in enumerate(skip, 1):
        out = eval_dir / f"verify_skip_r{idx}.json"
        verify(argparse.Namespace(manifest=manifest_path, full=full["csv"], skip=run["csv"],
                                  threshold=tau, out=out))
        report = load_json(out)
        assert report["passed"]
        verification.append({"round": idx, "report": str(out.resolve()),
                             "n_expected_skipped": report["n_expected_skipped"],
                             "n_actual_skipped": report["n_actual_skipped"], "passed": True})

    repeatability = {}
    for mode, runs in (("detonly", detonly), ("skip", skip)):
        signatures = [output_signature(run["rows"]) for run in runs]
        repeatability[mode] = {"identical_across_rounds": len(set(signatures)) == 1,
                               "output_sha256": signatures}
        assert len(set(signatures)) == 1
    warmup_fields_match = mismatch_report(full_warmup["rows"], full["rows"], OUTPUT_FIELDS)
    assert warmup_fields_match["n_mismatch"] == 0
    repeatability["full_rwarmup_vs_full_r0"] = warmup_fields_match

    detonly_consistency = []
    skip_consistency = []
    for d, s in zip(detonly, skip, strict=True):
        # detonly bypasses the gate and writes gate_pred=-1 with zero probabilities.
        # Its controlled comparison with full is therefore detector-output equality.
        det_mismatch = mismatch_report(
            full["rows"], d["rows"], ("idx", "file") + DET_FIELDS)
        assert det_mismatch["n_mismatch"] == 0
        detonly_consistency.append(det_mismatch)
        gate_mismatch = mismatch_report(full["rows"], s["rows"], ("idx", "file") + GATE_FIELDS)
        executed_mismatch = mismatch_report(full["rows"], s["rows"], DET_FIELDS,
            mask=lambda f, _: f["ran_det"] == "1" and _["ran_det"] == "1")
        skipped_nonempty = [idx for idx, row in enumerate(s["rows"])
                            if row["ran_det"] == "0" and (row["n_det"] != "0" or row["boxes"] not in ("", "-"))]
        assert gate_mismatch["n_mismatch"] == executed_mismatch["n_mismatch"] == 0
        assert not skipped_nonempty
        skip_consistency.append({"gate_fields": gate_mismatch,
                                 "executed_detection_fields": executed_mismatch,
                                 "skipped_with_detections_indices": skipped_nonempty})

    scene_stats = PROJECT / "data/scene_stats.csv" if args.dataset == "hrsid" else None
    accuracy = evaluate_scene_level(
        patches,
        {"full": load_csv_boxes(full["csv"]), "skip": load_csv_boxes(skip[0]["csv"])},
        0.45, 0.5, scene_stats)
    accuracy_path = eval_dir / "scene_accuracy.json"
    accuracy_path.write_text(json.dumps(json_ready({
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "frozen_tau": tau,
        "full_csv": str(full["csv"].resolve()),
        "skip_csv": str(skip[0]["csv"].resolve()),
        "skip_output_identical_across_rounds": True,
        "annotation_format": meta.get("annotation_format"),
        "evaluation": accuracy,
    }), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    return {
        "status": "pass",
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "dataset": args.dataset,
        "split": "test",
        "patch_size": size,
        "n_scenes": n_scenes,
        "n_patches": n,
        "n_unique_gt": accuracy["n_unique_gt"],
        "tau": tau,
        "selection_file": str(selection_path),
        "selection_sha256": sha256(selection_path),
        "selection_protocol_sha256": selection["protocol_sha256"],
        "selection_protocol": protocol["decision_rule"],
        "manifest_meta": meta,
        "verification": verification,
        "repeatability": repeatability,
        "detonly_vs_full_per_round": detonly_consistency,
        "skip_vs_full_per_round": skip_consistency,
        "scene_accuracy_file": str(accuracy_path.resolve()),
        "scene_accuracy": compact_accuracy(accuracy),
        "mode_order": verify_mode_order(detonly, skip, size),
        "per_round_timing": per_round_timing(detonly, skip, n_scenes),
        "direct_summary": direct_summary(detonly, skip, full, n_scenes),
        "whole_stream_paired_tests": paired_summary(detonly, skip),
        "scene_stage_sum_analysis": scene_stage_analysis(patches, detonly, skip),
    }


def verify_mode_order(detonly: list[dict], skip: list[dict], size: int) -> dict:
    # Both sizes alternate mode order by round parity in run_tau_campaign.sh.
    records = []
    assert len(detonly) == len(skip)
    for r, (det_run, skip_run) in enumerate(zip(detonly, skip, strict=True), 1):
        expected = "detonly_then_skip" if r % 2 else "skip_then_detonly"
        det_time = det_run["audit"]["external_start_ms"]
        skip_time = skip_run["audit"]["external_start_ms"]
        observed = "detonly_then_skip" if det_time < skip_time else "skip_then_detonly"
        assert det_time != skip_time and observed == expected, (
            f"Unexpected mode order for size={size} round={r}: "
            f"detonly={det_time}, skip={skip_time}")
        records.append({"round": r, "detonly_external_start_ms": det_time,
                        "skip_external_start_ms": skip_time, "observed": observed})
    return {"all_rounds_match": True, "rounds": records,
            "limitation": "deterministic parity-alternating order within each size; not randomized"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("hrsid", "rsdd"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5, help="frozen protocol requires exactly five")
    parser.add_argument("--frozen", type=Path,
                        default=PROJECT / "data/runs/tau_calib/frozen_workpoints.json")
    parser.add_argument("--manifest-320", type=Path)
    parser.add_argument("--manifest-640", type=Path)
    args = parser.parse_args()
    assert args.rounds == 5, "frozen protocol requires exactly five paired rounds"

    frozen_path = args.frozen.resolve()
    frozen = load_json(frozen_path)["workpoints"]
    protocol_path = PROJECT / "data/runs/tau_calib/selection_protocol.json"
    protocol = load_json(protocol_path)
    artifact_path = args.root / "audit" / "artifact_sha256.txt"
    assert artifact_path.is_file()
    manifests = {
        str(size): (args.manifest_320 if size == 320 else args.manifest_640)
                   or default_manifest(args.dataset, size)
        for size in SIZES
    }
    artifact_checks = verify_artifact_manifests(
        artifact_path.read_text(encoding="utf-8"), manifests)
    result = {
        "status": "pass",
        "dataset": args.dataset,
        "split": "test",
        "campaign_root": str(args.root.resolve()),
        "frozen_workpoints_file": str(frozen_path),
        "frozen_workpoints_sha256": sha256(frozen_path),
        "selection_protocol_sha256": sha256(protocol_path),
        "artifact_sha256_file": str(artifact_path.resolve()),
        "artifact_sha256_file_sha256": sha256(artifact_path),
        "artifact_manifest_verification": artifact_checks,
        "rounds": args.rounds,
        "timing_unit": "whole-stream independent run",
        "accuracy_unit": "scene / deduplicated ground-truth ship",
        "timing_note": "external wall includes process launch/teardown and result writing; internal stream wall and stage residuals are reported separately",
        "accuracy_note": "scene AP50 uses cross-window NMS IoU 0.45 and matching IoU 0.50; skipped patches are safety evidence, not direct missed-ship measurements",
    }
    if args.dataset == "hrsid":
        result["validation_boundary"] = "thresholds frozen on HRSID val, which was also used for checkpoint selection; these are held-out test results"
    else:
        result["validation_boundary"] = "HRSID-trained weights and HRSID-val-frozen thresholds applied without RSDD retuning; rotated XML boxes converted to axis-aligned envelopes"
    for size in SIZES:
        result[str(size)] = analyze_size(size, args, frozen, protocol)
    out = args.root / "tau_campaign_analysis.json"
    out.write_text(json.dumps(json_ready(result), ensure_ascii=False, indent=2,
                              allow_nan=False), encoding="utf-8")
    print(f"[tau campaign analysis] {out}")


if __name__ == "__main__":
    main()
