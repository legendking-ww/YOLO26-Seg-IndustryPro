#!/usr/bin/env python3
"""校验 YOLO 分割数据集目录：图-标一一对应、标签行格式、坐标范围、与 data.yaml 一致性。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/Kolektor"), help="数据集根目录")
    return p.parse_args()


def splits_from_disk(root: Path) -> list[str]:
    img_root = root / "images"
    if not img_root.is_dir():
        return []
    return sorted(d.name for d in img_root.iterdir() if d.is_dir())


def validate_split(root: Path, split: str, nc: int) -> dict:
    img_dir = root / "images" / split
    lab_dir = root / "labels" / split
    stats = {
        "split": split,
        "n_img": 0,
        "n_lab": 0,
        "missing_label": [],
        "missing_image": [],
        "empty_labels": 0,
        "non_empty_labels": 0,
        "line_errors": [],
        "max_errors_shown": 20,
    }
    if not img_dir.is_dir() or not lab_dir.is_dir():
        stats["error"] = "目录不存在"
        return stats

    imgs = {p.stem for p in img_dir.glob("*.png")}
    labs = {p.stem for p in lab_dir.glob("*.txt")}
    stats["n_img"] = len(imgs)
    stats["n_lab"] = len(labs)
    stats["missing_label"] = sorted(imgs - labs)
    stats["missing_image"] = sorted(labs - imgs)

    err_count = 0
    for stem in sorted(imgs & labs):
        p = lab_dir / f"{stem}.txt"
        text = p.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            stats["empty_labels"] += 1
            continue
        stats["non_empty_labels"] += 1
        for li, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 7:
                stats["line_errors"].append(f"{stem}.txt L{li}: 字段过少(需 class + >=6个坐标)")
                err_count += 1
                continue
            try:
                cls = int(float(parts[0]))
            except ValueError:
                stats["line_errors"].append(f"{stem}.txt L{li}: 类别非整数")
                err_count += 1
                continue
            if cls < 0 or cls >= nc:
                stats["line_errors"].append(f"{stem}.txt L{li}: 类别 {cls} 超出 nc={nc}")
                err_count += 1
            coords = parts[1:]
            if len(coords) % 2 != 0:
                stats["line_errors"].append(f"{stem}.txt L{li}: 坐标个数须为偶数")
                err_count += 1
                continue
            try:
                vals = [float(x) for x in coords]
            except ValueError:
                stats["line_errors"].append(f"{stem}.txt L{li}: 坐标含非数字")
                err_count += 1
                continue
            if any(v < -1e-6 or v > 1.0 + 1e-6 for v in vals):
                stats["line_errors"].append(f"{stem}.txt L{li}: 坐标超出 [0,1]")
                err_count += 1
    stats["line_errors"] = stats["line_errors"][: stats["max_errors_shown"]]
    stats["line_error_total"] = err_count
    return stats


def load_yaml_safe(path: Path) -> dict:
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text) or {}
    except Exception:
        cfg: dict = {}
        for line in text.splitlines():
            s = line.split("#", 1)[0].strip()
            if not s or ":" not in s:
                continue
            k, _, v = s.partition(":")
            k, v = k.strip(), v.strip()
            if k in ("train", "val", "test", "path"):
                cfg[k] = v
            if k == "nc":
                m = re.match(r"(\d+)", v)
                if m:
                    cfg["nc"] = int(m.group(1))
            if k == "names":
                cfg["names"] = v
        return cfg


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        print(f"[FAIL] 根目录不存在: {root}", file=sys.stderr)
        sys.exit(1)

    data_yaml = root / "data.yaml"
    cfg = load_yaml_safe(data_yaml)
    nc = int(cfg.get("nc", 1))

    disk_splits = splits_from_disk(root)
    yaml_splits = []
    for key in ("train", "val", "test"):
        rel = cfg.get(key)
        if rel:
            yaml_splits.append((key, rel))

    print(f"根目录: {root}")
    print(f"磁盘上的 images 子目录: {disk_splits}")
    print(f"data.yaml 中的 train/val/test: {[(k, v) for k, v in yaml_splits]}")
    print(f"nc={nc}, names={cfg.get('names')}")
    print()

    ok = True
    for key, rel in yaml_splits:
        sub = rel.replace("\\", "/").strip("/").split("/")[-1]
        if sub not in disk_splits:
            print(f"[WARN] yaml 的 {key} 指向 {rel}，但磁盘上无 images/{sub}/")

    for sp in disk_splits:
        st = validate_split(root, sp, nc)
        print(f"--- split: {sp} ---")
        if "error" in st:
            print(f"  {st['error']}")
            ok = False
            continue
        print(f"  图像数: {st['n_img']}  标签数: {st['n_lab']}")
        print(f"  空标签(无实例): {st['empty_labels']}  非空标签: {st['non_empty_labels']}")
        if st["missing_label"]:
            print(f"  [FAIL] 有图无标: {len(st['missing_label'])} 例 {st['missing_label'][:5]}")
            ok = False
        if st["missing_image"]:
            print(f"  [FAIL] 有标无图: {len(st['missing_image'])} 例 {st['missing_image'][:5]}")
            ok = False
        if st.get("line_error_total", 0):
            print(f"  [FAIL] 标签行错误数: {st['line_error_total']}（仅显示前几条）")
            for e in st["line_errors"]:
                print(f"    - {e}")
            ok = False
        elif st["line_errors"]:
            for e in st["line_errors"]:
                print(f"    - {e}")

    # 与 Kolektor 官方规模对照（仅提示）
    total = sum(
        validate_split(root, sp, nc)["n_img"]
        for sp in disk_splits
        if (root / "images" / sp).is_dir()
    )
    train_n = validate_split(root, "train", nc)["n_img"] if (root / "images" / "train").is_dir() else 0
    test_n = validate_split(root, "test", nc)["n_img"] if (root / "images" / "test").is_dir() else 0
    print()
    print("--- 与 Kolektor 官方规模对照（仅供参考）---")
    print(f"  当前 train 图像数: {train_n} （官方 train 应为 2331）")
    print(f"  当前 test 图像数: {test_n} （官方 test 应为 1004）")
    if train_n == 2331 and test_n == 1004 and "val" not in disk_splits:
        print("  与官方「仅 train+test 目录」一致。")
    elif train_n == 2331 and test_n == 1004 and (root / "images" / "val").is_dir():
        print("  若使用官方 txt 划分，通常不应再保留随机 val 目录；请确认是否重新导出。")
    elif train_n != 2331:
        print("  当前为随机划分或子集：若论文要对齐官方，请用 --train-split-file / --test-split-file 重新转换。")

    print()
    if ok:
        print("[OK] 校验通过：图标成对且抽样规则下标签格式正常。")
        sys.exit(0)
    print("[FAIL] 存在问题，见上文。", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
