# YOLO26-Seg-IndustryPro

工业缺陷实例分割（YOLOv8-seg + SPD / PConv\_Att / DEG 等改进）与 KolektorSDD2、NEU 实验脚本。

## 克隆后需要自行准备的内容

以下内容已被 `.gitignore` 排除，**不会出现在仓库中**：

- `runs/`：训练输出与权重（`best.pt` 等）
- 所有 `*.pt` / `*.onnx` 等模型文件
- 仓库根目录 `data/`：本地测试图像等（见 `.gitignore`）
- `datasets/**/images/` 及常见图像格式、`.npy`、标签缓存（保留 `labels/*.txt` 与 `data.yaml` 等小文件便于复现目录结构）

请从官方渠道下载 [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/)、NEU 等数据，并按各 `datasets/*/data.yaml` 中的路径放置。

## 环境与训练

```bash
pip install -e ultralytics/
python train_baseline.py --help
```

更细的 NEU 流程与命令见 `reports/NEU_cross_dataset_workflow.tex`；论文草稿见 `reports/paper_industrial_defect_seg_ieee.tex`。
