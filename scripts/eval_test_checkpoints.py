"""Evaluate segment checkpoints on Kolektor test split; print TSV for paper table."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_UL = _ROOT / "ultralytics"
if _UL.is_dir():
    sys.path.insert(0, str(_UL))

from ultralytics import YOLO

DATA = _ROOT / "datasets" / "Kolektor" / "data.yaml"
VAL_KW = dict(data=str(DATA), split="test", imgsz=640, batch=4, device="cpu", verbose=False)


def row(name: str, weights: Path) -> None:
    m = YOLO(str(weights))
    r = m.val(**VAL_KW)
    seg, box = r.seg, r.box
    print(
        f"{name}\t{weights.name}\t{seg.map50:.5f}\t{seg.map:.5f}\t{box.map50:.5f}",
        flush=True,
    )


def main() -> None:
    deg = _ROOT / "runs" / "segment" / "yolov8n_spd_pconv_deg" / "weights"
    checks = [
        ("DEG_best", deg / "best.pt"),
        ("DEG_epoch170_near169", deg / "epoch170.pt"),
        ("DEG_epoch190", deg / "epoch190.pt"),
        ("DEG_last_end200", deg / "last.pt"),
    ]
    print("label\tfile\tMask_mAP50\tMask_mAP50-95\tBox_mAP50", flush=True)
    for name, w in checks:
        if not w.is_file():
            print(f"{name}\tMISSING\t-\t-\t-", flush=True)
            continue
        row(name, w)


if __name__ == "__main__":
    main()
