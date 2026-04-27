import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLO defect detector.")
    parser.add_argument("--data-yaml", default="data/yolo/mechvision_defects.yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Examples: yolov8n.pt, yolov8s.pt, yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", default="runs/mechvision_defects")
    return parser.parse_args()


def main():
    from ultralytics import YOLO

    args = parse_args()
    data_yaml = Path(args.data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(
            "YOLO dataset YAML not found. Create data/yolo/mechvision_defects.yaml before training."
        )

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=args.project,
        name="yolo_defect_detector",
    )


if __name__ == "__main__":
    main()
