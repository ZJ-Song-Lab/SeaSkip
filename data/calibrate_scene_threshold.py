"""按预注册协议校准 p_empty > tau，并核验板端冻结阈值运行。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
from pathlib import Path

from eval_skip_ap_roc import evaluate_scene_level, load_csv_boxes


def f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_stream(path: Path) -> tuple[dict, list[dict]]:
    stream = json.loads(path.read_text(encoding="utf-8"))
    return stream, stream["patches"]


def replay_rows(full: dict[int, dict], threshold: float | None) -> dict[int, dict]:
    rows = {}
    tau32 = f32(threshold) if threshold is not None else None
    for idx, source in full.items():
        row = dict(source)
        skip = (f32(row["p_empty"]) > tau32 if tau32 is not None
                else row["gate_pred"] == 0)
        if skip:
            row.update(ran_det=0, boxes=[], prep_ms=0.0, det_ms=0.0)
        else:
            row["ran_det"] = 1
        rows[idx] = row
    return rows


def compact_report(report: dict, threshold: float | None, n_patches: int,
                   boundary_count: int) -> dict:
    full = report["metrics"]["full"]
    skip = report["metrics"]["skip"]
    safety = report["skip_safety"]
    return {
        "tau": threshold,
        "policy": "p_empty_gt_tau" if threshold is not None else "argmax",
        "skipped_patches": safety["n_skipped_patches"],
        "skipped_patch_fraction": safety["n_skipped_patches"] / n_patches,
        "n_false_skip_patches": safety["n_false_skip_patches"],
        "n_false_skip_gt_associations": safety["n_false_skip_gt_associations"],
        "n_unique_gt_lost_vs_full": safety["n_unique_gt_lost_vs_full"],
        "n_unique_gt_gained_vs_full": safety["n_unique_gt_gained_vs_full"],
        "full_ap50": full["ap50"],
        "skip_ap50": skip["ap50"],
        "ap50_drop_vs_full": full["ap50"] - skip["ap50"],
        "full_recall_at_output": full["recall_at_output"],
        "skip_recall_at_output": skip["recall_at_output"],
        "recall_at_output": skip["recall_at_output"],
        "n_probability_within_0.0001_of_tau": boundary_count,
    }


def calibrate(args: argparse.Namespace) -> None:
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    assert protocol["locked_before_val_evaluation"] is True
    assert protocol["decision_rule"].startswith("skip iff float32(p_empty) >")
    lo, hi, step = protocol["candidate_grid"]["two_decimal_range"]
    candidates = [i / 100 for i in range(round(lo * 100), round(hi * 100) + 1,
                                         round(step * 100))]
    candidates.extend(protocol["candidate_grid"]["extra"])
    assert len(candidates) == len(set(candidates))

    stream, patches = load_stream(args.manifest)
    full = load_csv_boxes(args.full)
    assert set(full) == set(range(len(patches)))
    sidecar = json.loads(Path(str(args.full) + ".json").read_text(encoding="utf-8"))
    assert sidecar["mode"] == "full"
    assert sidecar["n_patches"] == len(patches)
    assert sidecar["patch_size"] == stream["meta"]["patch"]
    assert all(row["ran_det"] == 1 for row in full.values())

    results = []
    for tau in candidates:
        skip = replay_rows(full, tau)
        report = evaluate_scene_level(patches, {"full": full, "skip": skip}, 0.45, 0.5)
        boundary = sum(abs(row["p_empty"] - tau) <= 0.0001 for row in full.values())
        row = compact_report(report, tau, len(patches), boundary)
        row["eligible"] = (
            row["n_unique_gt_lost_vs_full"]
            == protocol["eligibility"]["n_unique_gt_lost_vs_full"]
            and row["ap50_drop_vs_full"]
            <= protocol["eligibility"]["maximum_ap50_drop_vs_full"] + 1e-12)
        results.append(row)
        print(f"tau={tau:.4f} skip={row['skipped_patch_fraction']:.4%} "
              f"lost={row['n_unique_gt_lost_vs_full']} "
              f"dAP={row['ap50_drop_vs_full']:+.6f} eligible={row['eligible']}")

    eligible = [row for row in results if row["eligible"]]
    assert eligible, "tau=1.0 should always provide an eligible no-skip fallback"
    selected = min(eligible, key=lambda row: (
        -row["skipped_patch_fraction"], row["ap50_drop_vs_full"],
        -row["recall_at_output"], -row["tau"]))
    argmax_report = evaluate_scene_level(
        patches, {"full": full, "skip": replay_rows(full, None)}, 0.45, 0.5)
    output = {
        "protocol": protocol,
        "protocol_sha256": sha256(protocol_path),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "full_csv": str(args.full.resolve()),
        "full_csv_sha256": sha256(args.full),
        "full_sidecar": sidecar,
        "dataset": stream["meta"]["dataset"],
        "split": stream["meta"]["split"],
        "patch_size": stream["meta"]["patch"],
        "n_scenes": stream["meta"]["n_scenes"],
        "n_patches": len(patches),
        "n_unique_gt": argmax_report["n_unique_gt"],
        "full_metrics": argmax_report["metrics"]["full"],
        "argmax_reference": compact_report(argmax_report, None, len(patches), 0),
        "candidates": results,
        "selected": selected,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SELECTED " + json.dumps(selected, ensure_ascii=False))
    print(f"[calibration] {args.out}")


def verify(args: argparse.Namespace) -> None:
    stream, patches = load_stream(args.manifest)
    n = len(patches)
    with args.full.open(newline="", encoding="utf-8") as f:
        full_rows = list(csv.DictReader(f))
    with args.skip.open(newline="", encoding="utf-8") as f:
        skip_rows = list(csv.DictReader(f))
    assert len(full_rows) == len(skip_rows) == n
    full_sidecar = json.loads(Path(str(args.full) + ".json").read_text(encoding="utf-8"))
    skip_sidecar = json.loads(Path(str(args.skip) + ".json").read_text(encoding="utf-8"))
    assert full_sidecar["mode"] == "full" and skip_sidecar["mode"] == "skip"
    assert full_sidecar["patch_size"] == skip_sidecar["patch_size"] == stream["meta"]["patch"]
    assert full_sidecar["n_patches"] == skip_sidecar["n_patches"] == n
    assert skip_sidecar["threshold_policy"] == "p_empty_gt_threshold"
    assert f32(skip_sidecar["empty_threshold"]) == f32(args.threshold)

    decision_mismatch, executed_mismatch, skipped_with_detections = [], [], []
    probability_mismatch, precision_errors = [], []
    tau32 = f32(args.threshold)
    for idx, (full, skip, patch) in enumerate(zip(full_rows, skip_rows, patches, strict=True)):
        assert int(full["idx"]) == int(skip["idx"]) == idx == patch["idx"]
        assert full["file"] == skip["file"]
        if "file" in patch and Path(full["file"]).name != Path(patch["file"]).name:
            raise AssertionError(f"CSV/manifest file mismatch at row {idx}")
        if full["ran_det"] != "1":
            raise AssertionError(f"full row {idx} did not execute detector")
        for mode, row in (("full", full), ("skip", skip)):
            for field in ("p_empty", "p_simple", "p_complex"):
                decimals = len(row[field].partition(".")[2])
                if decimals != 9:
                    precision_errors.append({"mode": mode, "idx": idx,
                                             "field": field, "value": row[field]})
        expected_ran = int(not (f32(float(full["p_empty"])) > tau32))
        if int(skip["ran_det"]) != expected_ran:
            decision_mismatch.append(idx)
        if any(full[field] != skip[field]
               for field in ("gate_pred", "p_empty", "p_simple", "p_complex")):
            probability_mismatch.append(idx)
        if skip["ran_det"] == "1":
            if full["n_det"] != skip["n_det"] or full["boxes"] != skip["boxes"]:
                executed_mismatch.append(idx)
        elif skip["n_det"] != "0" or skip["boxes"] not in ("", "-"):
            skipped_with_detections.append(idx)

    report = {
        "policy": "skip iff float32(p_empty) > float32(tau)",
        "tau": args.threshold,
        "tau_float32": tau32,
        "manifest": str(args.manifest.resolve()),
        "full_csv": str(args.full.resolve()),
        "skip_csv": str(args.skip.resolve()),
        "full_csv_sha256": sha256(args.full),
        "skip_csv_sha256": sha256(args.skip),
        "n_patches": n,
        "n_expected_skipped": sum(
            f32(float(row["p_empty"])) > tau32 for row in full_rows),
        "n_actual_skipped": sum(row["ran_det"] == "0" for row in skip_rows),
        "decision_mismatch_indices": decision_mismatch,
        "executed_detection_mismatch_indices": executed_mismatch,
        "skipped_with_detections_indices": skipped_with_detections,
        "gate_probability_mismatch_indices": probability_mismatch,
        "probability_precision_errors": precision_errors[:50],
        "n_probability_precision_errors": len(precision_errors),
        "skip_sidecar": skip_sidecar,
    }
    report["passed"] = not any((decision_mismatch, executed_mismatch,
                                skipped_with_detections, probability_mismatch,
                                precision_errors))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items()
                      if not k.endswith("indices") and k != "skip_sidecar"}, indent=2))
    if not report["passed"]:
        raise SystemExit("frozen-threshold board verification failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--manifest", required=True, type=Path)
    cal.add_argument("--full", required=True, type=Path)
    cal.add_argument("--protocol", required=True, type=Path)
    cal.add_argument("--out", required=True, type=Path)
    cal.set_defaults(func=calibrate)
    ver = sub.add_parser("verify")
    ver.add_argument("--manifest", required=True, type=Path)
    ver.add_argument("--full", required=True, type=Path)
    ver.add_argument("--skip", required=True, type=Path)
    ver.add_argument("--threshold", required=True, type=float)
    ver.add_argument("--out", required=True, type=Path)
    ver.set_defaults(func=verify)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
