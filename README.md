# 🚗 Indian Vehicle Detection using YOLOv8

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![mAP50](https://img.shields.io/badge/mAP50-~1.00-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**A custom-trained YOLOv8 model for detecting Indian vehicles (Auto-rickshaws & Trucks), fused with COCO pretrained detection for comprehensive, real-world Indian traffic understanding.**

</div>

---

## 📋 Overview

This project implements a **dual-model vehicle detection system** specifically designed for Indian road scenarios. It combines:

- 🟢 **Custom YOLOv8s Model** — Fine-tuned on Indian-specific vehicles: **Auto-rickshaws** and **Trucks**
- 🔵 **COCO Pretrained Model** — Detects common vehicles: Cars, Motorcycles, Buses, Bicycles
- ⚡ **IoU-based Fusion** — Smart de-duplication (IoU threshold = 0.6) merges both model outputs without duplicate bounding boxes

---

## 🖼️ Sample Output Images

### 🏙️ Real-world Indian Traffic
![Real Traffic Detection](merged_predictions/vehi1.jpg)

*Dense Indian traffic scene — Buses, Trucks, Cars, Motorcycles, and Persons all detected with confidence scores*

---

### 🛺 Auto-rickshaw Detection (Custom Model)
![Auto-rickshaw Detection](merged_predictions/iamge.jpg)

*Custom-trained model detecting Auto-rickshaws (class: Auto) with green bounding boxes*

---

### 🚛 Truck & Car Detection
![Truck and Car Detection](merged_predictions/vl.jpg)

*Dual-model fusion — Car (blue, COCO model 0.91) + Truck (green, custom model 0.59) detected simultaneously*

---

### 🚚 Multi-Truck Indian Roads
![Lorry Detection](merged_predictions/lor.jpg)

*Multiple Indian trucks/lorries detected in a single frame — green boxes from custom model, blue from COCO*

---

### 🚌 Indian Traffic Scene — Motorcycle & Truck Detection
![Mixed Traffic Detection](merged_predictions/at.jpg)

*Mixed traffic: Motorcycle (COCO), Auto-rickshaw (custom), Truck (custom) detected together*

---

### 📊 Multi-class Detection Grid
![Multi-class Detection](merged_predictions/totvehi.png)

*Grid view showcasing detection across all supported classes: Auto, Car, Bus, Truck, Motorcycle, Bicycle, Person*

---

### 📈 Training Results (50 Epochs)

<table>
<tr>
<td align="center"><b>Training & Validation Curves</b></td>
</tr>
<tr>
<td>

The model achieved excellent convergence after 50 epochs:

| Metric | Value |
|--------|-------|
| **mAP@50** | ~1.00 |
| **mAP@50-95** | ~0.85 |
| **Precision** | ~1.00 |
| **Recall** | ~0.98 |

</td>
</tr>
</table>

> 📊 Training charts (loss curves, P/R curves, confusion matrix) are available in [`runs/detect/yolov8s_indian_vehicles_gpu123/`](runs/detect/yolov8s_indian_vehicles_gpu123/)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 Custom Indian Vehicle Detection | Specialized Auto-rickshaw & Truck detection |
| 🔄 Dual Model Architecture | Combines custom + COCO models |
| 📊 IoU-based Fusion | De-duplication at IoU ≥ 0.6 |
| 🎥 Video Processing | Real-time video inference |
| 🖼️ Image Inference | Single-image annotated output |
| ⚡ GPU Accelerated | CUDA support via Ultralytics |
| 🎨 Color-coded Boxes | Green = custom model, Blue = COCO model |

---

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for real-time inference)

### Setup

```bash
# Clone the repository
git clone https://github.com/navaneethakrishnanms/Indian-vehicle-detection-YOLOv8.git
cd Indian-vehicle-detection-YOLOv8

# Install dependencies
pip install -r requirements.txt
```

---

## 📦 Dependencies

```
ultralytics
torch
torchvision
opencv-python
numpy
tqdm
```

---

## 🏃 Usage

### 1. Training the Model

Download the dataset (see [Dataset](#-dataset)) and place it at `merged_vehicle_dataset/`.

```bash
python train.py
```

Trains YOLOv8s for 50 epochs:
- Image size: `640×640`
- Batch size: `16`
- Device: GPU (CUDA)
- Output: `runs/detect/yolov8s_indian_vehicles_gpu123/weights/best.pt`

---

### 2. Image Inference (Dual Model)

```bash
python model.py
```

Runs both models on a single image and saves annotated output to `merged_predictions/`.

---

### 3. Video Inference with IoU Fusion

```bash
python merge.py
```

Processes a video file frame-by-frame, merges predictions from both models using IoU de-duplication, and saves output to `video_output_iou/`.

---

## 📁 Project Structure

```
Indian-vehicle-detection-YOLOv8/
├── 📄 train.py                         # YOLOv8 training script
├── 📄 model.py                         # Image inference — dual model
├── 📄 model1.py                        # Alternate image inference script
├── 📄 merge.py                         # Video inference with IoU fusion
├── 📄 data.yaml                        # YOLO dataset configuration
├── 📄 requirements.txt                 # Python dependencies
├── 📁 merged_predictions/              # ✅ Sample output images (tracked)
│   ├── vehi1.jpg                       # Real traffic detection
│   ├── iamge.jpg                       # Auto-rickshaw detection
│   ├── vl.jpg                          # Truck + Car detection
│   ├── lor.jpg                         # Multi-truck detection
│   ├── at.jpg                          # Mixed traffic scene
│   └── totvehi.png                     # Multi-class detection grid
├── 📁 runs/detect/yolov8s_.../         # ✅ Training metrics (tracked)
│   ├── results.png                     # Loss + mAP curves
│   ├── confusion_matrix.png            # Confusion matrix
│   ├── BoxF1_curve.png                 # F1 score curve
│   └── val_batch*.jpg                  # Validation batch samples
│
│  (Not tracked — add locally after download)
├── 📁 merged_vehicle_dataset/          # ❌ Training dataset (gitignored)
│   ├── train/images/
│   ├── train/labels/
│   ├── valid/images/
│   └── valid/labels/
├── 📄 yolov8s.pt                       # ❌ Base COCO model (gitignored)
└── 📁 video_output*/                   # ❌ Output videos (gitignored)
```

---

## 🎨 Detection Classes & Colors

### 🟢 Custom Model (Indian-Specific)
| Class | Color | Description |
|-------|-------|-------------|
| `Auto` | 🟢 Green | Three-wheeled auto-rickshaw |
| `Truck` | 🟢 Green | Indian trucks / lorries |

### 🔵 COCO Pretrained Model
| Class | Color | Description |
|-------|-------|-------------|
| `car` | 🔵 Blue | Passenger cars |
| `motorcycle` | 🔵 Blue | Two-wheelers |
| `bus` | 🔵 Blue | Public transport buses |
| `bicycle` | 🔵 Blue | Bicycles |
| `truck` | 🔵 Blue | COCO truck class (de-duped with custom) |

---

## ⚙️ Technical Details

### IoU-based De-duplication Algorithm

```
1. Run inference → Custom Model  →  detections_custom
2. Run inference → COCO Model    →  detections_coco
3. For each custom detection:
      Find best matching COCO detection (max IoU)
      If IoU > 0.6 → keep detection with higher confidence
4. Combine remaining detections
5. Draw color-coded bounding boxes
```

### Model Configuration

| Parameter | Value |
|-----------|-------|
| Base Model | YOLOv8s |
| Custom Confidence Threshold | 0.4 |
| COCO Confidence Threshold | 0.5 |
| IoU De-dup Threshold | 0.6 |
| Image Size | 640 × 640 |
| Training Epochs | 50 |

---

## 📊 Dataset

The model was trained on a custom merged Indian vehicle dataset assembled from multiple Roboflow sources.

- **Classes**: 2 — `Auto` (Auto-rickshaw), `Truck`
- **Format**: YOLO annotation format
- **Source**: Roboflow (see [`README.roboflow.txt`](README.roboflow.txt) for attribution)

> 💡 The dataset is **not included** in this repository (too large). See `data.yaml` for the expected structure to set it up locally.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for the object detection framework
- [Roboflow](https://roboflow.com/) for dataset management and augmentation tools
- Indian traffic datasets contributors

---

<div align="center">

**Made with ❤️ for Indian Roads**

⭐ Star this repository if you find it helpful!

[![GitHub stars](https://img.shields.io/github/stars/navaneethakrishnanms/Indian-vehicle-detection-YOLOv8?style=social)](https://github.com/navaneethakrishnanms/Indian-vehicle-detection-YOLOv8)

</div>
