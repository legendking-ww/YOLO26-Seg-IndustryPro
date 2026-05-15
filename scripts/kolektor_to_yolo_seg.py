#!/usr/bin/env python3
"""
将 Kolektor 风格「原图 + *_GT.png mask 同目录混放」转为 YOLOv8-seg 目录与标签。

输出结构（默认根目录 datasets/Kolektor）：
  images/train, images/val  — 原图 .png（随机划分时才有 val）
  labels/train, labels/val  — 每图同名 .txt，每行: class_id x1 y1 x2 y2 ...（归一化多边形）

官方划分（--train-split-file + --test-split-file）：
  仅生成 images/train、images/test 与对应 labels；data.yaml 中 val 指向官方 test
  （因 Kolektor 无单独 val；若需训练时完全不看 test，可自行从 train 再划一小份 val）。

依赖: pip install opencv-python-headless numpy pillow
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

# Windows 控制台默认编码下中文 print 可能报错
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        default=Path("data/train"),
        help="含 xxxxx.png 与 xxxxx_GT.png 的源目录",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/Kolektor"),
        help="YOLO 数据集根目录（将创建 images/* 与 labels/*）",
    )
    p.add_argument(
        "--train-split-file",
        type=Path,
        default=None,
        help="官方 train_set.txt：每行一个文件名（如 10000.jpg / 10000.png），与 --test-split-file 同时给出则启用官方划分",
    )
    p.add_argument(
        "--test-split-file",
        type=Path,
        default=None,
        help="官方 test_set.txt；需同时提供 --test-source 指向测试原图与 GT 所在目录",
    )
    p.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例（仅随机划分；与官方 txt 互斥）")
    p.add_argument("--seed", type=int, default=42, help="随机划分种子")
    p.add_argument("--class-id", type=int, default=0, help="缺陷类别 id（单类为 0）")
    p.add_argument(
        "--move",
        action="store_true",
        help="从源目录移动文件；默认复制，避免误删原始数据",
    )
    p.add_argument(
        "--test-source",
        type=Path,
        default=None,
        help="若指定（如 data/test），整集复制到 images/test 与 labels/test，不做划分",
    )
    p.add_argument(
        "--export-masks",
        action="store_true",
        help="同时将 GT 复制到 output/masks/<split>/ 便于抽查",
    )
    p.add_argument(
        "--approx-epsilon",
        type=float,
        default=0.002,
        help="cv2.approxPolyDP 的 epsilon = 该系数 × 轮廓周长；0 表示不简化",
    )
    p.add_argument("--dry-run", action="store_true", help="只打印统计，不写盘")
    return p.parse_args()


def stem_from_split_line(line: str) -> str | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    base = Path(line.replace("\\", "/")).name
    lower = base.lower()
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"):
        if lower.endswith(ext):
            return base[: -len(ext)]
    return base


def load_split_names(txt_path: Path) -> list[str]:
    """读取官方划分文件，返回去重后的 stem 列表（保持首次出现顺序）。"""
    txt_path = txt_path.resolve()
    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    stems: list[str] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        stem = stem_from_split_line(line)
        if stem is None:
            continue
        if stem not in seen:
            seen.add(stem)
            stems.append(stem)
    return stems


def pair_index_from_dir(src: Path) -> dict[str, tuple[Path, Path, str]]:
    out: dict[str, tuple[Path, Path, str]] = {}
    for img_p, gt_p, stem in list_pairs(src):
        out[stem] = (img_p, gt_p, stem)
    return out


def pairs_from_stems(stems: list[str], index: dict[str, tuple[Path, Path, str]], label: str) -> tuple[list[tuple[Path, Path, str]], list[str]]:
    """按列表顺序取成对样本；返回 (items, missing_stems)。"""
    items: list[tuple[Path, Path, str]] = []
    missing: list[str] = []
    for s in stems:
        if s in index:
            items.append(index[s])
        else:
            missing.append(s)
    if missing:
        print(f"[WARN] {label} 列表中有 {len(missing)} 个 stem 在目录中找不到成对 png+GT，示例: {missing[:5]}", file=sys.stderr)
    return items, missing


def list_pairs(src: Path) -> list[tuple[Path, Path, str]]:
    """返回 (原图路径, GT路径, 不含后缀的 stem，如 10000)。"""
    pairs: list[tuple[Path, Path, str]] = []
    for gt in sorted(src.glob("*_GT.png")):
        stem = gt.stem.replace("_GT", "")
        img = src / f"{stem}.png"
        if not img.is_file():
            print(f"[WARN] 有 GT 无原图，跳过: {gt.name}", file=sys.stderr)
            continue
        pairs.append((img, gt, stem))
    return pairs


def mask_to_yolo_lines(
    mask_bgr_or_gray: np.ndarray,
    class_id: int,
    approx_epsilon: float,
) -> list[str]:
    """二值 mask -> YOLO 分割多边形行（已归一化）。"""
    if mask_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(mask_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = mask_bgr_or_gray
    h, w = gray.shape[:2]
    bin_mask = (gray > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines: list[str] = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        if approx_epsilon > 0:
            peri = cv2.arcLength(cnt, True)
            cnt = cv2.approxPolyDP(cnt, approx_epsilon * peri, True)
        if len(cnt) < 3:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float32)
        pts[:, 0] = np.clip(pts[:, 0] / float(w), 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] / float(h), 0.0, 1.0)
        flat = pts.flatten()
        coord_str = " ".join(f"{c:.6f}" for c in flat)
        lines.append(f"{class_id} {coord_str}")
    return lines


def ensure_dirs(root: Path, splits: list[str]) -> None:
    for sp in splits:
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sp).mkdir(parents=True, exist_ok=True)


def transfer_image(src_img: Path, dst_dir: Path, stem: str, do_move: bool) -> None:
    dst = dst_dir / f"{stem}.png"
    if do_move:
        shutil.move(str(src_img), str(dst))
    else:
        shutil.copy2(src_img, dst)


def write_label(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def process_split(
    root: Path,
    split: str,
    items: list[tuple[Path, Path, str]],
    class_id: int,
    approx_epsilon: float,
    do_move: bool,
    export_masks: bool,
    dry_run: bool,
) -> tuple[int, int]:
    """返回 (成功样本数, 空标签数)。"""
    img_dir = root / "images" / split
    lab_dir = root / "labels" / split
    mask_dir = root / "masks" / split
    if export_masks and not dry_run:
        mask_dir.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    n_empty = 0
    for img_p, gt_p, stem in items:
        mask = cv2.imread(str(gt_p), cv2.IMREAD_UNCHANGED)
        if mask is None:
            print(f"[WARN] 无法读取 GT: {gt_p}", file=sys.stderr)
            continue
        lines = mask_to_yolo_lines(mask, class_id, approx_epsilon)
        if not lines:
            n_empty += 1

        if dry_run:
            n_ok += 1
            continue

        transfer_image(img_p, img_dir, stem, do_move)
        write_label(lab_dir / f"{stem}.txt", lines)
        if export_masks:
            dst_m = mask_dir / f"{stem}_GT.png"
            if do_move:
                shutil.move(str(gt_p), str(dst_m))
            else:
                shutil.copy2(gt_p, dst_m)
        elif do_move:
            gt_p.unlink(missing_ok=True)

        n_ok += 1
    return n_ok, n_empty


def write_dataset_yaml(
    out_root: Path, *, val_split_relpath: str, test_split_relpath: str | None, yaml_header_note: str | None = None
) -> None:
    path_abs = out_root.resolve().as_posix()
    note = f"# {yaml_header_note}\n" if yaml_header_note else ""
    text = f"""{note}# 由 scripts/kolektor_to_yolo_seg.py 生成
path: {path_abs}
train: images/train
val: {val_split_relpath}
"""
    if test_split_relpath:
        text += f"test: {test_split_relpath}\n"
    text += """
names:
  0: defect
nc: 1
"""
    (out_root / "data.yaml").write_text(text.lstrip(), encoding="utf-8")


def main() -> None:
    args = parse_args()
    src = args.source.resolve()
    out = args.output.resolve()
    if not src.is_dir():
        print(f"[ERR] 源目录不存在: {src}", file=sys.stderr)
        sys.exit(1)

    official = args.train_split_file is not None and args.test_split_file is not None
    one_txt = (args.train_split_file is None) ^ (args.test_split_file is None)
    if one_txt:
        print("[ERR] 请同时提供 --train-split-file 与 --test-split-file，或两者都不提供（使用随机划分）", file=sys.stderr)
        sys.exit(1)

    train_items: list[tuple[Path, Path, str]]
    val_items: list[tuple[Path, Path, str]]
    test_items: list[tuple[Path, Path, str]]
    val_yaml_relpath: str
    test_yaml_relpath: str | None

    if official:
        tr_txt = args.train_split_file.resolve()
        te_txt = args.test_split_file.resolve()
        if not tr_txt.is_file() or not te_txt.is_file():
            print(f"[ERR] 划分文件不存在: {tr_txt} / {te_txt}", file=sys.stderr)
            sys.exit(1)
        if not args.test_source:
            print("[ERR] 官方划分模式下必须指定 --test-source（测试集图像与 GT 所在目录，如 data/test）", file=sys.stderr)
            sys.exit(1)
        ts = Path(args.test_source).resolve()
        if not ts.is_dir():
            print(f"[ERR] --test-source 不是目录: {ts}", file=sys.stderr)
            sys.exit(1)

        train_stems = load_split_names(tr_txt)
        test_stems = load_split_names(te_txt)
        tr_index = pair_index_from_dir(src)
        te_index = pair_index_from_dir(ts)
        train_items, tr_miss = pairs_from_stems(train_stems, tr_index, "train_set.txt")
        test_items, te_miss = pairs_from_stems(test_stems, te_index, "test_set.txt")
        val_items = []
        # Ultralytics 训练需要 val：无官方 val 时与常见基线一致，令 val 指向官方 test
        val_yaml_relpath = "images/test"
        test_yaml_relpath = "images/test"
        print(f"官方划分: train 列表 {len(train_stems)} 行 -> 命中 {len(train_items)} 对; test 列表 {len(test_stems)} 行 -> 命中 {len(test_items)} 对")
        if tr_miss or te_miss:
            print(f"[WARN] 未命中 train={len(tr_miss)} test={len(te_miss)}", file=sys.stderr)
    else:
        pairs = list_pairs(src)
        if not pairs:
            print(f"[ERR] 在 {src} 未找到任何 xxxxx.png + xxxxx_GT.png 成对文件", file=sys.stderr)
            sys.exit(1)
        random.seed(args.seed)
        idx = list(range(len(pairs)))
        random.shuffle(idx)
        n_val = int(round(len(pairs) * args.val_ratio))
        val_idx = set(idx[:n_val])
        train_items = [pairs[i] for i in range(len(pairs)) if i not in val_idx]
        val_items = [pairs[i] for i in range(len(pairs)) if i in val_idx]
        test_items = []
        if args.test_source:
            tdir = Path(args.test_source).resolve()
            if tdir.is_dir():
                test_items = list_pairs(tdir)
            else:
                print(f"[WARN] --test-source 不是目录，忽略: {tdir}", file=sys.stderr)
        val_yaml_relpath = "images/val"
        test_yaml_relpath = "images/test" if test_items else None

        print(f"源目录: {src}  成对样本数: {len(pairs)}")
        print(f"随机划分: train={len(train_items)}  val={len(val_items)}  (val_ratio={args.val_ratio}, seed={args.seed})")
        if test_items:
            print(f"测试集（整目录）: {len(test_items)} 来自 {args.test_source}")

    if args.dry_run:
        print("[dry-run] 不写盘")
        sys.exit(0)

    out.mkdir(parents=True, exist_ok=True)
    if official:
        ensure_dirs(out, ["train", "test"])
    else:
        ensure_dirs(out, ["train", "val"])
        if test_items:
            ensure_dirs(out, ["test"])

    tr_ok, tr_empty = process_split(
        out, "train", train_items, args.class_id, args.approx_epsilon, args.move, args.export_masks, False
    )
    print(f"train: 写入 {tr_ok} 条标签，其中空标签 {tr_empty}")

    if official:
        te_ok, te_empty = process_split(
            out, "test", test_items, args.class_id, args.approx_epsilon, args.move, args.export_masks, False
        )
        print(f"test:  写入 {te_ok} 条标签，其中空标签 {te_empty}")
    else:
        va_ok, va_empty = process_split(
            out, "val", val_items, args.class_id, args.approx_epsilon, args.move, args.export_masks, False
        )
        print(f"val:   写入 {va_ok} 条标签，其中空标签 {va_empty}")
        if test_items:
            te_ok, te_empty = process_split(
                out, "test", test_items, args.class_id, args.approx_epsilon, args.move, args.export_masks, False
            )
            print(f"test:  写入 {te_ok} 条标签，其中空标签 {te_empty}")

    write_dataset_yaml(
        out,
        val_split_relpath=val_yaml_relpath,
        test_split_relpath=test_yaml_relpath,
        yaml_header_note=(
            "官方划分：无独立验证集，val 与 test 均指向 images/test（与 Ultralytics 训练接口对齐；论文中可说明评估集为官方 test）"
            if official
            else None
        ),
    )
    print(f"已写入 {out / 'data.yaml'} (val -> {val_yaml_relpath})")


if __name__ == "__main__":
    main()
