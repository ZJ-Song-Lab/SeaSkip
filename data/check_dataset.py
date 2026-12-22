"""数据管线完整性门控 + 分布统计 + 可视化抽查(对应 02 文档 §7.4 与论文附录 B).

用法(在 data/ 目录下执行):
    python check_dataset.py --visualize 20

检查项:
  [1] 图像-标签配对与文件存在性(逐 split)
  [2] YOLO 标签数值合法性(归一化范围/类别 id 恒为 0/退化框)
  [3] gate 清单路径存在且类别索引合法, 与 gate_distribution.json 交叉核对
  [4] --visualize N: 抽样画 GT 框 + gate 类别输出到 check_vis/
任一硬错误 -> 退出码 1 (可挂在管线末端做门控).
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import List

from common import (GATE_CLASSES, GATE_ROOT, PROCESSED_ROOT, ensure_dir,
                   open_image, read_json, utf8_console)


def check_processed(processed_root: Path) -> bool:
    ok = True
    ds_dirs = sorted(p for p in processed_root.iterdir()
                     if p.is_dir() and (p / f"{p.name}_meta.json").exists())
    if not ds_dirs:
        print(f"[错误] {processed_root} 下无已转换数据集(先运行 voc2yolo/coco2yolo)")
        return False
    for ds in ds_dirs:
        meta = read_json(ds / f"{ds.name}_meta.json")
        n_bad_pair, n_bad_label, n_degen = 0, 0, 0
        n_boxes = 0
        for e in meta["images"]:
            if not (ds / e["file"]).is_file():
                n_bad_pair += 1
                continue
            if e.get("n_boxes") is None:  # 全景图等无 GT 条目
                continue
            lbl = ds / "labels" / e["split"] / f"{e['id']}.txt"
            if not lbl.exists():
                n_bad_pair += 1
                continue
            for ln in lbl.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) < 5:
                    n_bad_label += 1
                    continue
                cls, vals = int(float(parts[0])), [float(v) for v in parts[1:5]]
                if cls != 0 or any(v < -1e-6 or v > 1 + 1e-6 for v in vals) \
                        or vals[2] <= 0 or vals[3] <= 0:
                    n_bad_label += 1
            n_boxes += e["n_boxes"]
        status = "OK" if (n_bad_pair == 0 and n_bad_label == 0) else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"[{status}] {ds.name}: {len(meta['images'])} 张 | 框 {n_boxes} | "
              f"配对异常 {n_bad_pair} | 标签异常 {n_bad_label}")
    return ok


def check_gate(gate_root: Path) -> bool:
    ok = True
    dist = gate_root / "gate_distribution.json"
    ref = read_json(dist) if dist.exists() else None
    for name in ("gate_train.txt", "gate_val.txt"):
        p = gate_root / name
        if not p.exists():
            continue
        cnt: Counter = Counter()
        n_missing = 0
        for ln in p.read_text(encoding="utf-8").splitlines():
            parts = ln.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            rel, cls_txt = parts
            try:
                cls = int(cls_txt)
            except ValueError:
                continue
            if cls not in (0, 1, 2):
                ok = False
                print(f"[错误] {name} 非法类别索引: {ln}")
                continue
            if not (gate_root / rel).is_file():
                n_missing += 1
            cnt[cls] += 1
        total = sum(cnt.values())
        print(f"{'OK ' if n_missing == 0 else 'FAIL'} {name}: {total} 条 | " +
              " ".join(f"{GATE_CLASSES[i]}={cnt[i]}({cnt[i]/total:.1%})"
                       for i in range(3) if total) +
              f" | 缺图 {n_missing}")
        if n_missing:
            ok = False
        if ref and "counts" in ref:
            key = "train" if "train" in name else "val"
            ref_total = sum(sum(c.values()) for ds_sp, c in ref["counts"].items()
                            if ds_sp.endswith("/" + key))
            if ref_total and ref_total != total:
                print(f"[警告] {name} 条数 {total} 与分布报告 {key} 合计 {ref_total} "
                      f"不一致(曾启用 --cap-per-class?)")
    if ref and ref.get("empty_ratio_train") is not None \
            and ref["empty_ratio_train"] < 0.15:
        print(f"[R1 预警] train 空 patch 比例 {ref['empty_ratio_train']:.1%} < 15%")
    return ok


def visualize(processed_root: Path, gate_root: Path, n: int, out_dir: Path) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("[提示] 未安装 Pillow, 跳过可视化")
        return
    rng = random.Random(0)
    vis = ensure_dir(out_dir)
    for ds in sorted(p for p in processed_root.iterdir() if p.is_dir()
                     and (p / f"{p.name}_meta.json").exists()):
        meta = read_json(ds / f"{ds.name}_meta.json")
        imgs = [e for e in meta["images"] if e.get("n_boxes")]
        for e in rng.sample(imgs, min(n // 2 + 1, len(imgs))):
            img = open_image(ds / e["file"])
            dr = ImageDraw.Draw(img)
            lbl = ds / "labels" / e["split"] / f"{e['id']}.txt"
            for ln in lbl.read_text(encoding="utf-8").splitlines():
                p_ = ln.split()
                if len(p_) < 5:
                    continue
                cx, cy, w, h = (float(v) for v in p_[1:5])
                x0 = (cx - w / 2) * img.width
                y0 = (cy - h / 2) * img.height
                dr.rectangle([x0, y0, x0 + w * img.width, y0 + h * img.height],
                             outline=(0, 255, 0), width=2)
            img.save(vis / f"{ds.name}_{e['id']}.jpg", quality=90)
    # gate 抽样
    for cls in range(3):
        pool: List[str] = []
        p = gate_root / "gate_train.txt"
        if p.exists():
            pool = [ln.rsplit(" ", 1)[0] for ln in
                    p.read_text(encoding="utf-8").splitlines()
                    if ln.rsplit(" ", 1)[1] == str(cls)]
        for rel in rng.sample(pool, min(max(n // 6, 1), len(pool))):
            src = gate_root / rel
            if src.is_file():
                dst = vis / f"gate_{GATE_CLASSES[cls]}_{src.stem}.jpg"
                open_image(src).save(dst, quality=90)
    print(f"[可视化] 抽样输出 -> {vis}")


def main() -> None:
    utf8_console()
    ap = argparse.ArgumentParser(description="数据管线完整性门控")
    ap.add_argument("--processed-root", default=str(PROCESSED_ROOT))
    ap.add_argument("--gate-root", default=str(GATE_ROOT))
    ap.add_argument("--visualize", type=int, default=0, help="抽样可视化数量(0 关闭)")
    ap.add_argument("--vis-out", default=str(Path("check_vis")))
    args = ap.parse_args()

    processed_root = Path(args.processed_root)
    gate_root = Path(args.gate_root)
    ok = True
    if processed_root.is_dir():
        ok &= check_processed(processed_root)
    else:
        print(f"[警告] processed 目录不存在: {processed_root}")
    if gate_root.is_dir():
        ok &= check_gate(gate_root)
    else:
        print(f"[警告] gate 目录不存在: {gate_root}")
    if args.visualize > 0:
        visualize(processed_root, gate_root, args.visualize, Path(args.vis_out))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
