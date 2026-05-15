#!/usr/bin/env python3
"""
将 NEU 目录下 YOLO 检测标注（每行: class cx cy w h）转为 YOLOv8-seg 多边形行
（每行: class x1 y1 x2 y2 x3 y3 x4 y4，由水平框四角得到）。

说明：这是「框即掩码」的弱分割监督；若有 NEU-SEG 真掩码，应改用掩码轮廓而非本脚本。

用法：
    python scripts/neu_det_xywh_to_yolo_seg.py --root datasets/NEU --splits train val --backup

会在各 split 下生成 labels_detect_xywh_backup/ 备份原 txt，再原地覆盖 labels/*.txt。
完成后请删除各 split 下的 labels.cache（若存在）以便 Ultralytics 重建缓存。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def _utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def xywh_to_polygon_row(cls: int, xc: float, yc: float, w: float, h: float) -> str:
    x1, y1 = xc - w / 2, yc - h / 2
    x2, y2 = xc + w / 2, yc - h / 2
    x3, y3 = xc + w / 2, yc + h / 2
    x4, y4 = xc - w / 2, yc + h / 2
    return f"{cls} {x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x3:.6f} {y3:.6f} {x4:.6f} {y4:.6f}"


def convert_file(path: Path) -> None:
    lines_out: list[str] = []
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        path.write_text("", encoding="utf-8")
        return
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            raise ValueError(f"{path}: 期望 5 列 (cls cx cy w h)，得到 {len(parts)} 列: {line!r}")
        cls = int(float(parts[0]))
        xc, yc, w, h = map(float, parts[1:])
        lines_out.append(xywh_to_polygon_row(cls, xc, yc, w, h))
    path.write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")


def main() -> None:
    _utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="datasets/NEU")
    ap.add_argument("--splits", nargs="+", default=["train", "val"], help="子目录名，如 train val")
    ap.add_argument("--backup", action="store_true", help="先备份到 labels_detect_xywh_backup/")
    args = ap.parse_args()

    root: Path = args.root.resolve()
    for sp in args.splits:
        lb_dir = root / sp / "labels"
        if not lb_dir.is_dir():
            print(f"跳过（无目录）: {lb_dir}")
            continue
        if args.backup:
            bak = root / sp / "labels_detect_xywh_backup"
            if bak.exists():
                shutil.rmtree(bak)
            shutil.copytree(lb_dir, bak)
            print(f"已备份: {bak}")
        n = 0
        for txt in sorted(lb_dir.glob("*.txt")):
            convert_file(txt)
            n += 1
        print(f"已转换 {n} 个标签: {lb_dir}")


if __name__ == "__main__":
    main()
