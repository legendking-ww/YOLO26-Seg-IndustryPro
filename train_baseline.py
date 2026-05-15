"""
YOLO26-Seg-IndustryPro 基线训练脚本
使用方式：
    python train_baseline.py
    python train_baseline.py --model yolov8s-seg.pt --name yolov8s_baseline --epochs 300

从已有权重微调：python train_baseline.py --model runs/.../best.pt --name ... --lr0 0.005 --warmup_epochs 5 --freeze 10 --patience 20

FAA yaml + 迁移权重：python train_baseline.py --model yolov8n-seg-spd-pconv-faa.yaml --pretrained runs/segment/yolov8n_spd_pconv_finetune/weights/best.pt --name yolov8n_spd_pconv_faa --epochs 200 --lr0 0.005 --warmup_epochs 5 --patience 30

NEU 跨数据集（DEG yaml + Kolektor best，头按 nc 重初始化）：--model ultralytics/ultralytics/cfg/models/v8/yolov8-seg-spd-pconv-deg.yaml --pretrained 或 --weights runs/segment/yolov8n_spd_pconv_deg/weights/best.pt --data datasets/NEU/data.yaml --name neu_deg

FAA 稳定短训（关 AMP、冻结 backbone、单类）：python train_baseline.py --model yolov8n-seg-spd-pconv-faa.yaml --pretrained runs/segment/.../best.pt --name yolov8n_spd_pconv_faa_v3 --epochs 80 --lr0 0.001 --freeze 12 --patience 20 --no-amp --single-cls
"""

import sys
from pathlib import Path

# 从项目根运行时，避免把外层目录 ultralytics/ 当成包（无顶层 __init__.py）
_UL_REPO = Path(__file__).resolve().parent / "ultralytics"
if _UL_REPO.is_dir():
    sys.path.insert(0, str(_UL_REPO))

import argparse
import os
from ultralytics import YOLO

# ================== 默认配置（4060 笔记本优化） ==================
DEFAULT_DATA   = r"D:\project_DL\YOLO26-Seg-IndustryPro\datasets\Kolektor\data.yaml"
DEFAULT_MODEL  = "yolov8n-seg.pt"          # 可选 yolov8n/s/m/l-seg.pt
DEFAULT_EPOCHS = 300
DEFAULT_IMGSZ  = 640
DEFAULT_BATCH  = 8                         # 8GB 显存安全值，OOM 改 4
DEFAULT_WORKERS = 4
DEFAULT_DEVICE  = 0                        # 0=独显，cpu

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 工业缺陷分割训练")
    parser.add_argument("--data", default=DEFAULT_DATA, help="数据配置文件路径")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="模型文件或yaml")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="设备号，0 或 0,1 或 cpu")
    parser.add_argument("--name", default=None, help="输出文件夹名称，不写则自动生成")
    parser.add_argument("--resume", action="store_true", help="续训")
    parser.add_argument("--lr0", type=float, default=0.01, help="初始学习率，微调可试 0.005~0.008")
    parser.add_argument("--lrf", type=float, default=0.01, help="最终 lr = lr0 * lrf（余弦/线性末端）")
    parser.add_argument("--warmup_epochs", type=float, default=3.0, help="warmup 轮数，微调建议 5")
    parser.add_argument("--patience", type=int, default=30, help="早停 patience（无提升则停）")
    parser.add_argument(
        "--freeze",
        type=int,
        default=None,
        metavar="N",
        help="冻结 model.0 .. model.N-1（Ultralytics 原生）；不传则不冻结。微调可先 8~12",
    )
    parser.add_argument("--seed", type=int, default=None, help="随机种子，不传则用 Ultralytics 默认")
    parser.add_argument(
        "--pretrained",
        "--weights",
        type=str,
        default=None,
        metavar="PATH",
        help="与 yaml 组合：从该 .pt 做部分权重迁移（层名匹配则加载；--weights 与 --pretrained 等价）",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="关闭混合精度 AMP；频域/FFT 或训练不稳时可减轻数值问题（略增显存）",
    )
    parser.add_argument(
        "--single-cls",
        action="store_true",
        dest="single_cls",
        help="按单类训练（Ultralytics single_cls）；Kolektor 仅 defect 一类时可开",
    )
    args = parser.parse_args()

    # 自动生成实验名：模型名_时间戳
    if args.name is None:
        model_stem = os.path.splitext(os.path.basename(args.model))[0]
        from datetime import datetime
        time_str = datetime.now().strftime("%m%d_%H%M")
        args.name = f"{model_stem}_{time_str}"

    # 初始化模型
    if args.model.endswith(".pt"):
        model = YOLO(args.model)   # 加载预训练权重
    else:
        model = YOLO(args.model)   # 从头搭建（如 yolov8n-seg.yaml）

    # 开始训练（Kolektor + 4060 笔记本细化超参）
    train_kw = dict(
        data=args.data,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        name=args.name,
        exist_ok=True,
        amp=not args.no_amp,
        resume=args.resume,
        save=True,
        save_period=10,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=args.warmup_epochs,
        warmup_momentum=0.8,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
    )
    if args.freeze is not None:
        train_kw["freeze"] = args.freeze
    if args.seed is not None:
        train_kw["seed"] = args.seed
    if args.pretrained:
        train_kw["pretrained"] = args.pretrained
    if args.single_cls:
        train_kw["single_cls"] = True

    results = model.train(**train_kw)

    print(f"\n✅ 训练完成！结果保存在：{results.save_dir}")

if __name__ == "__main__":
    main()