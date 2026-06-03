<h1 align="center">Drone Detection and Tracking using YOLOv11x</h1>

<p align="center">
  <img src="https://images.pexels.com/photos/724921/pexels-photo-724921.jpeg" height="450" width="900" alt="Drone in sky"/>
</p>

<p align="center">
  <em>Image Source: <a href="https://www.pexels.com/@pok-rie-33563/">Pok Rie</a> via Pexels</em>
</p>

<br>

## Abstract

Unmanned aerial vehicles (UAVs), commonly known as drones, are increasingly used in sectors ranging from surveillance and delivery to agriculture. While offering significant benefits, their proliferation also raises concerns about security, privacy, and airspace safety. This project presents a robust, real-time drone detection and tracking system based on **YOLOv11x**, the latest iteration of the YOLO (You Only Look Once) object detection family. Leveraging architectural innovations like **C3k2 blocks**, **SPPF**, and **C2PSA spatial attention**, the model excels at detecting small, fast-moving aerial targets in diverse and complex environments.

<br>

## Table of Contents

- [Requirements](#requirements)
- [Project Structure](#project-structure)
- [Introduction](#1-introduction)
- [Data Preprocessing](#2-data-preprocessing)
- [Training](#3-training)
- [Results](#4-results)
- [Inference and Tracking](#5-inference-and-tracking)
- [Heatmap Visualization](#6-heatmap-visualization)
- [Conclusion](#7-conclusion)
- [References](#8-references)

<br>

## Requirements

- Python 3.8+
- PyTorch 2.6.0+cu124
- OpenCV
- Ultralytics YOLOv11
- CUDA-compatible GPU

Install dependencies:

```bash
pip install ultralytics opencv-python torch torchvision
```

<br>

## Project Structure

```
├── assets/                        # Training curves, visualizations, and demo GIFs
│   ├── results.png
│   ├── confusion_matrix.png
│   ├── BoxF1_curve.png
│   ├── BoxPR_curve.png
│   ├── heatmap_output.gif
│   └── ...
├── weights/                       # Trained model weights
│   └── best.pt
├── Drone_Detection_YOLOv11x.ipynb # Full training and inference notebook
├── data.yaml                      # Dataset configuration
└── README.md
```

<br>

## 1. Introduction

Drone detection poses unique challenges due to factors like small object size, rapid motion, and varying visual appearances under different environmental conditions. YOLO, introduced in 2015 by Redmon et al., revolutionized object detection by enabling single-pass, real-time inference. YOLOv11x, unveiled at YOLO Vision 2024, builds on this legacy with enhanced feature extraction, efficient backbone-neck design, and advanced attention mechanisms.

This project employs YOLOv11x's extra-large configuration to achieve maximum accuracy for drone detection, supplemented with tracking and heatmap visualization capabilities.

<br>

## 2. Data Preprocessing

The dataset was split into two subsets:

- **Training set**: 1,012 images with 1,012 YOLO-format annotation TXT files.
- **Validation set**: 347 images with 348 annotation TXT files.

Each annotation file used YOLO's normalized format, containing the class ID and bounding box coordinates.

A `data.yaml` configuration file defined the dataset structure:

```yaml
train: ../drone_dataset/train
val: ../drone_dataset/valid
nc: 1
names: ['drone']
```

Images were resized to **640×640 pixels** with letterboxing to preserve aspect ratios. Data augmentation included mosaic augmentation, random scaling, and HSV color jitter to improve generalization.

<br>

## 3. Training

Training was conducted on Google Colab Pro+ with **Torch 2.6.0+cu124** and NVIDIA L4 GPU acceleration.

```python
from ultralytics import YOLO

model = YOLO("yolo11x.pt")

results = model.train(
    batch=16,
    data="data.yaml",
    epochs=32,
    imgsz=640,
    lr0=0.001,
    optimizer='AdamW'
)
```

**Parameter breakdown:**

| Parameter | Value | Description |
|-----------|-------|-------------|
| `model` | `yolo11x.pt` | Pre-trained YOLOv11x weights |
| `data` | `data.yaml` | Path to dataset configuration |
| `imgsz` | `640` | Higher resolution for better small-object detection |
| `epochs` | `32` | Number of training cycles |
| `batch` | `16` | Images per batch |
| `lr0` | `0.001` | Initial learning rate |
| `optimizer` | `AdamW` | Training optimization algorithm |

**Training Summary:**

- **Model**: YOLOv11x (fused) — 190 layers, 56,828,179 parameters, 194.4 GFLOPs
- **mAP50**: 0.905 | **mAP50-95**: 0.546
- **Speed**: ~8.9 ms inference per image

Results saved to `runs/detect/train`.

<br>

## 4. Results

Comprehensive evaluation of the drone detection model's performance on both training and validation datasets. The evaluation metrics include precision, recall, and F1-score.

<p align="center">
  <img src="assets/results.png" width="900" alt="Training results"/>
</p>

**Validation Set Performance (347 images / 369 instances):**

| Metric | Value |
|--------|-------|
| Precision | 0.922 |
| Recall | 0.831 |
| mAP@50 | 0.905 |
| mAP@50-95 | 0.546 |

**Processing Speed:**

| Stage | Time per Image |
|-------|---------------|
| Preprocessing | 0.1 ms |
| Inference | 8.9 ms |
| Postprocessing (NMS) | 1.0 ms |

The model demonstrates highly efficient processing across all pipeline stages, making it suitable for real-time drone detection applications.

<br>

## 5. Inference and Tracking

After training, the YOLOv11x model was used for real-time detection and tracking of drones in video streams. The tracking module integrates YOLO detection outputs with a multi-object tracking (MOT) algorithm, such as ByteTrack or DeepSORT, to maintain object identities across frames, even under partial occlusion or rapid movement.

```python
model = YOLO("weights/best.pt")

result = model.track(
    source="video.mp4",
    conf=0.3,
    iou=0.5,
    show=True
)
```

| Parameter | Value | Description |
|-----------|-------|-------------|
| `conf` | `0.3` | Confidence threshold |
| `iou` | `0.5` | IoU threshold for NMS |
| `show` | `True` | Display annotated frames in real time |

<p align="center">
  <img src="assets/pexels-joseph-redfield-8459631 (1080p).gif" width="800" alt="Drone tracking demo"/>
</p>

<p align="center">
  <em>Real-time drone detection and tracking using YOLOv11x. Video footage by Nino Souza, sourced from <a href="https://www.pexels.com/">Pexels</a>.</em>
</p>

<br>

## 6. Heatmap Visualization

To derive deeper insights into spatial and temporal patterns of drone activity, heatmap visualization is integrated into the analysis pipeline. This technique aggregates drone detections across video frames, producing a visual representation of detection frequency and concentration. Areas with high detection density are rendered with warmer colors, making it easy to identify operational hotspots, flight corridors, or zones of repeated drone activity — crucial for surveillance and airspace monitoring.

```python
import cv2
from ultralytics import solutions

cap = cv2.VideoCapture("video.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter("heatmap_output.mp4", fourcc, fps, (width, height))

heatmap = solutions.Heatmap(
    colormap=cv2.COLORMAP_PARULA,
    show=False,
    model="weights/best.pt"
)
```

<p align="center">
  <img src="assets/heatmap_output.gif" width="800" alt="Heatmap visualization"/>
</p>

<p align="center">
  <em>Heatmap visualization of drone activity density. Video footage by Nino Souza, sourced from <a href="https://www.pexels.com/">Pexels</a>.</em>
</p>

This visualization supports post-hoc analysis of drone flight behavior and enhances situational awareness in live monitoring systems by revealing zones of concentrated aerial activity.

<br>

## 7. Conclusion

This project demonstrates the effectiveness of YOLOv11x for real-time drone detection and tracking. The model achieves strong performance metrics (**mAP@50: 0.905**, **Precision: 0.922**) while maintaining fast inference speeds (~8.9 ms per image), making it viable for deployment in real-time surveillance and airspace monitoring systems. The integration of heatmap visualization provides additional analytical capabilities for understanding drone movement patterns and identifying high-activity zones.

<br>

## 8. References

1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. *You Only Look Once: Unified, Real-Time Object Detection*, 2016.

2. Khanam, R., & Hussain, M. *YOLOv11: An Overview of the Key Architectural Enhancements*, 2024.

3. [Ultralytics YOLOv11 Documentation](https://docs.ultralytics.com/models/yolo11/)

<br>

## License

This project is intended for academic and research purposes.
