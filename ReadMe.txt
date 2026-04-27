# MechVision

MechVision is a Streamlit prototype for mechanical part classification and visual defect detection using deep learning.

## Run the App

Easiest option on this computer:

```powershell
.\run_app.ps1
```

Or double-click:

```text
run_app.bat
```

Manual option:

```powershell
pip install -r requirements.txt
streamlit run main.py
```

If `streamlit` is not recognized, use:

```powershell
"C:\Users\11581\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m streamlit run main.py
```

`main.py` is the main project source file for the course submission. `app.py` contains the same web app and is included for Streamlit Cloud deployment compatibility.

## Optional Training Dependencies

```powershell
pip install -r requirements-training.txt
```

## Classification Dataset Structure

```text
data/classification/
  train/Bolt/
  train/Nut/
  train/Gear/
  val/Bolt/
  val/Nut/
  test/Bolt/
```

Train a classifier:

```powershell
python train_classifier.py --model mobilenet_v3 --epochs 10
python train_classifier.py --model resnet50 --epochs 10
python train_classifier.py --model efficientnet_b0 --epochs 10
```

## YOLO Defect Detection Dataset Structure

```text
data/yolo/
  mechvision_defects.yaml
  images/train/
  images/val/
  labels/train/
  labels/val/
```

Example `mechvision_defects.yaml`:

```yaml
path: data/yolo
train: images/train
val: images/val
names:
  0: crack
  1: scratch
  2: dent
  3: rust
  4: burr
  5: missing_tooth
  6: deformation
  7: contamination
```

Train a YOLO detector:

```powershell
python train_yolo_defects.py --model yolov8n.pt --epochs 50
```

## Recommended Datasets

- MVTec AD for industrial anomaly detection.
- NEU Surface Defect Database for surface defect classification.
- DAGM 2007 for textured defect detection.
- KolektorSDD / KolektorSDD2 for industrial defect segmentation.
- Custom mechanical part images for the target classes used by this project.
