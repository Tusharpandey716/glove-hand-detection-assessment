# Part 1: Gloved vs Bare Hand Detection

## Project Overview

This project implements a computer vision–based safety compliance system to detect whether workers are wearing gloves. The system identifies and classifies hands into two categories:

- gloved_hand  
- bare_hand  

The solution is built using a YOLOv8 object detection model and processes images from a folder, producing annotated outputs and structured JSON logs.

---

## Dataset Name and Source

**Dataset:** Hand Glove Detection Dataset  
**Source:** Roboflow Universe (https://universe.roboflow.com)
**https://universe.roboflow.com/sabanc/glove-detection-gmosz**

The dataset contains labeled images of hands with and without gloves, provided in YOLO format with bounding box annotations for:
- gloved_hand
- bare_hand

Dataset structure used:
- train/images and train/labels  
- valid/images and valid/labels  
- data.yaml for class definitions

---

## Model Used

**Model:** YOLOv8 Nano (yolov8n) from Ultralytics  

YOLOv8 was chosen because it provides:
- Real-time detection speed  
- Easy training and inference pipeline  
- Good performance on small object detection tasks  

---

## Preprocessing and Training

- Images are automatically resized to 640×640 during training by YOLO.
- Default YOLOv8 data augmentations were used (scaling, flipping, mosaic).
- Model was fine-tuned from pretrained `yolov8n.pt` weights.
- Training was performed for multiple epochs on the glove/hand dataset.
- Final trained weights were saved as `best.pt`.

---

## Inference Pipeline

The `detection_script.py` performs the following:

1. Loads the trained YOLOv8 model (`best.pt`).
2. Reads all `.jpg` images from the input folder.
3. Runs glove/bare-hand detection.
4. Draws bounding boxes and class labels on images.
5. Saves annotated images to the `output/` folder.
6. Saves detection results per image in JSON format in the `logs/` folder.

Each JSON log follows this format:

```json
{
  "filename": "image1.jpg",
  "detections": [
    {"label": "gloved_hand", "confidence": 0.92, "bbox": [x1, y1, x2, y2]},
    {"label": "bare_hand", "confidence": 0.85, "bbox": [x1, y1, x2, y2]}
  ]
}
