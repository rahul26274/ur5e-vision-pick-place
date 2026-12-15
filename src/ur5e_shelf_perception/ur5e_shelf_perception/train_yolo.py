"""Fine-tune YOLOv8 on the self-labelled shelf dataset.

    python3 -m ur5e_shelf_perception.train_yolo --data ~/shelf_dataset --epochs 40

Runs on CPU (yolov8n, ~300-400 images: tens of minutes). The best weights are copied to
--out (default: ur5e_shelf_perception/models/best.pt in the source tree, if it can be found).
"""
import argparse
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset directory containing dataset.yaml")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=os.path.expanduser("~/shelf_models/best.pt"))
    args = ap.parse_args()

    from ultralytics import YOLO
    data = os.path.join(os.path.expanduser(args.data), "dataset.yaml")
    project = os.path.join(os.path.expanduser(args.data), "runs")
    model = YOLO(args.model)
    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, project=project, name="shelf", exist_ok=True,
                fliplr=0.0, flipud=0.0, mosaic=0.5)   # no flips: left/right matters for the robot
    metrics = model.val()
    print(f"mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}")
    best = os.path.join(project, "shelf", "weights", "best.pt")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    shutil.copy(best, args.out)
    print(f"best weights copied to {args.out}")


if __name__ == "__main__":
    main()
