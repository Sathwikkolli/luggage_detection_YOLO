"""
X-Ray Baggage Detection - YOLOv8 Complete Pipeline
====================================================
Single file: handles setup, data verification, training, evaluation, and inference.

USAGE:
    # Step 1 - Install dependency (one time)
    pip install ultralytics

    # Step 2 - Run full pipeline
    python xray_yolov8_pipeline.py --data /path/to/xray_dataset --mode train

    # Step 3 - Run inference on test set after training
    python xray_yolov8_pipeline.py --data /path/to/xray_dataset --mode predict --weights runs/xray/xray_run/weights/best.pt

    # Run evaluation only
    python xray_yolov8_pipeline.py --data /path/to/xray_dataset --mode eval --weights runs/xray/xray_run/weights/best.pt
"""

import os
import sys
import argparse
import yaml
import shutil
from pathlib import Path


# ─────────────────────────────────────────────
# 0. CONFIGURATION — edit these before running
# ─────────────────────────────────────────────
CONFIG = {
    # Model: yolov8n (fastest), yolov8s (recommended), yolov8m (more accurate), yolov8l (slow)
    "model": "yolov8s.pt",

    # Training
    "epochs": 30,
    "batch": 16,          # reduce to 8 if you get GPU out-of-memory errors
    "imgsz": 416,         # matches your dataset's pre-resized resolution
    "patience": 20,       # early stopping — stops if no improvement for 20 epochs

    # Augmentation (important — your dataset has NO augmentation applied)
    "augment": True,
    "degrees": 45,        # random rotation — critical for x-ray (objects at all angles)
    "flipud": 0.5,        # vertical flip
    "fliplr": 0.5,        # horizontal flip
    "mosaic": 1.0,        # mosaic augmentation
    "hsv_h": 0.015,       # hue shift (subtle for x-ray)
    "hsv_s": 0.2,         # saturation (subtle for x-ray)
    "hsv_v": 0.2,         # brightness

    # Output
    "project": "runs/xray",
    "name": "xray_run",

    # Inference
    "conf": 0.25,         # confidence threshold
    "iou": 0.45,          # NMS IoU threshold
}

# Class names — update these once you inspect your label files
# Currently placeholders matching your dataset's 5 classes (0-4)
CLASS_NAMES = {
    0: "class_0",
    1: "class_1",
    2: "class_2",
    3: "class_3",
    4: "class_4",
}


# ─────────────────────────────────────────────
# 1. SETUP CHECK
# ─────────────────────────────────────────────
def check_dependencies():
    print("\n[1/5] Checking dependencies...")
    try:
        from ultralytics import YOLO
        import torch
        print(f"  ✓ ultralytics installed")
        print(f"  ✓ torch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  ✓ GPU available: {torch.cuda.get_device_name(0)}")
        else:
            print(f"  ⚠ No GPU found — training will be SLOW on CPU (use Colab/Kaggle if needed)")
        return True
    except ImportError as e:
        print(f"  ✗ Missing: {e}")
        print("  Run: pip install ultralytics")
        return False


# ─────────────────────────────────────────────
# 2. DATA VERIFICATION
# ─────────────────────────────────────────────
def verify_dataset(data_root: str) -> str:
    """
    Verifies the dataset structure and fixes data.yaml paths.
    Returns the path to the corrected data.yaml.
    """
    print("\n[2/5] Verifying dataset...")
    data_root = Path(data_root).resolve()

    required = [
        data_root / "train" / "images",
        data_root / "train" / "labels",
        data_root / "valid" / "images",
        data_root / "valid" / "labels",
        data_root / "test"  / "images",
        data_root / "test"  / "labels",
        data_root / "data.yaml",
    ]

    all_ok = True
    for path in required:
        if path.exists():
            if path.is_dir():
                count = len(list(path.glob("*")))
                print(f"  ✓ {path.relative_to(data_root)} ({count} files)")
            else:
                print(f"  ✓ {path.relative_to(data_root)}")
        else:
            print(f"  ✗ MISSING: {path}")
            all_ok = False

    if not all_ok:
        print("\n  Dataset structure is incorrect. Expected:")
        print("  data_root/")
        print("    train/images/, train/labels/")
        print("    valid/images/, valid/labels/")
        print("    test/images/,  test/labels/")
        print("    data.yaml")
        sys.exit(1)

    # Check label format (sample one label file)
    sample_labels = list((data_root / "train" / "labels").glob("*.txt"))
    if sample_labels:
        with open(sample_labels[0]) as f:
            line = f.readline().strip()
        print(f"\n  Sample label line: '{line}'")
        parts = line.split()
        if len(parts) == 5:
            print(f"  ✓ Label format looks correct (class x y w h)")
        else:
            print(f"  ⚠ Unexpected label format — expected 5 values per line")

    # Fix data.yaml with absolute paths
    fixed_yaml_path = data_root / "data_fixed.yaml"
    with open(data_root / "data.yaml") as f:
        yaml_data = yaml.safe_load(f)

    yaml_data["train"] = str(data_root / "train" / "images")
    yaml_data["val"]   = str(data_root / "valid" / "images")
    yaml_data["test"]  = str(data_root / "test"  / "images")
    yaml_data["nc"]    = 5
    yaml_data["names"] = list(CLASS_NAMES.values())

    with open(fixed_yaml_path, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False)

    print(f"\n  ✓ Fixed data.yaml written to: {fixed_yaml_path}")
    print(f"  ⚠ Class names are placeholders — edit CLASS_NAMES in this file if you know the actual names")
    return str(fixed_yaml_path)


# ─────────────────────────────────────────────
# 3. CLASS DISTRIBUTION CHECK
# ─────────────────────────────────────────────
def check_class_distribution(data_root: str):
    print("\n[3/5] Checking class distribution...")
    data_root = Path(data_root).resolve()
    counts = {i: 0 for i in range(5)}

    for split in ["train", "valid", "test"]:
        label_dir = data_root / split / "labels"
        for label_file in label_dir.glob("*.txt"):
            with open(label_file) as f:
                for line in f:
                    cls = int(line.split()[0])
                    if cls in counts:
                        counts[cls] += 1

    total = sum(counts.values())
    print(f"  Total annotations: {total}")
    for cls_id, count in counts.items():
        bar = "█" * int(30 * count / max(total, 1))
        pct = 100 * count / max(total, 1)
        name = CLASS_NAMES.get(cls_id, str(cls_id))
        print(f"  Class {cls_id} ({name:12s}): {count:5d}  {bar} {pct:.1f}%")

    min_count = min(counts.values())
    if min_count < 200:
        print(f"\n  ⚠ Class imbalance detected — some classes have very few samples.")
        print(f"    Consider: higher augmentation, weighted loss, or oversampling.")
    else:
        print(f"\n  ✓ Class distribution looks reasonable")


# ─────────────────────────────────────────────
# 4. TRAINING
# ─────────────────────────────────────────────
def train(yaml_path: str):
    from ultralytics import YOLO

    print("\n[4/5] Starting training...")
    print(f"  Model:   {CONFIG['model']}")
    print(f"  Epochs:  {CONFIG['epochs']} (early stop patience={CONFIG['patience']})")
    print(f"  Batch:   {CONFIG['batch']}")
    print(f"  Imgsz:   {CONFIG['imgsz']}")
    print(f"  Output:  {CONFIG['project']}/{CONFIG['name']}")
    print()

    model = YOLO(CONFIG["model"])

    results = model.train(
        data=yaml_path,
        epochs=CONFIG["epochs"],
        batch=CONFIG["batch"],
        imgsz=CONFIG["imgsz"],
        patience=CONFIG["patience"],
        augment=CONFIG["augment"],
        degrees=CONFIG["degrees"],
        flipud=CONFIG["flipud"],
        fliplr=CONFIG["fliplr"],
        mosaic=CONFIG["mosaic"],
        hsv_h=CONFIG["hsv_h"],
        hsv_s=CONFIG["hsv_s"],
        hsv_v=CONFIG["hsv_v"],
        project=CONFIG["project"],
        name=CONFIG["name"],
        exist_ok=True,
        verbose=True,
    )

    best_weights = Path(CONFIG["project"]) / CONFIG["name"] / "weights" / "best.pt"
    print(f"\n  ✓ Training complete")
    print(f"  ✓ Best weights saved to: {best_weights}")
    return str(best_weights)


# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
def evaluate(yaml_path: str, weights: str):
    from ultralytics import YOLO

    print("\n[5a/5] Evaluating on test set...")
    model = YOLO(weights)

    metrics = model.val(
        data=yaml_path,
        split="test",
        conf=CONFIG["conf"],
        iou=CONFIG["iou"],
        verbose=True,
    )

    print("\n  ── Results ──────────────────────────")
    print(f"  mAP@50:       {metrics.box.map50:.4f}")
    print(f"  mAP@50-95:    {metrics.box.map:.4f}")
    print(f"  Precision:    {metrics.box.mp:.4f}")
    print(f"  Recall:       {metrics.box.mr:.4f}")
    print("  ─────────────────────────────────────")

    return metrics


# ─────────────────────────────────────────────
# 6. INFERENCE
# ─────────────────────────────────────────────
def predict(data_root: str, weights: str, source: str = None):
    from ultralytics import YOLO

    print("\n[5b/5] Running inference...")
    model = YOLO(weights)

    # Default: run on entire test set
    if source is None:
        source = str(Path(data_root).resolve() / "test" / "images")

    output_dir = Path(CONFIG["project"]) / CONFIG["name"] / "predictions"

    results = model.predict(
        source=source,
        conf=CONFIG["conf"],
        iou=CONFIG["iou"],
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(Path(CONFIG["project"]) / CONFIG["name"]),
        name="predictions",
        exist_ok=True,
        verbose=False,
    )

    saved = Path(CONFIG["project"]) / CONFIG["name"] / "predictions"
    print(f"  ✓ Annotated images saved to: {saved}")
    print(f"  ✓ Label files saved to:      {saved / 'labels'}")

    # Print a summary of detections
    total_detections = sum(len(r.boxes) for r in results)
    print(f"\n  Total detections across {len(results)} images: {total_detections}")

    class_counts = {name: 0 for name in CLASS_NAMES.values()}
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                cls_id = int(box.cls.item())
                name = CLASS_NAMES.get(cls_id, str(cls_id))
                class_counts[name] += 1

    print("\n  Detections by class:")
    for cls_name, count in class_counts.items():
        print(f"    {cls_name:15s}: {count}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="YOLOv8 X-Ray Baggage Detection Pipeline")
    parser.add_argument("--data",    type=str, required=True,
                        help="Path to dataset root (folder containing train/, valid/, test/, data.yaml)")
    parser.add_argument("--mode",    type=str, default="train",
                        choices=["train", "eval", "predict", "all"],
                        help="train | eval | predict | all")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to model weights (.pt) — required for eval and predict modes")
    parser.add_argument("--source",  type=str, default=None,
                        help="Path to image or folder for inference (default: test set)")
    args = parser.parse_args()

    print("=" * 55)
    print("  X-Ray Baggage Detection — YOLOv8 Pipeline")
    print("=" * 55)

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Verify dataset and get fixed yaml path
    yaml_path = verify_dataset(args.data)

    # Class distribution
    check_class_distribution(args.data)

    # Run requested mode
    if args.mode in ("train", "all"):
        weights = train(yaml_path)
        evaluate(yaml_path, weights)
        predict(args.data, weights, args.source)

    elif args.mode == "eval":
        if not args.weights:
            print("Error: --weights required for eval mode")
            sys.exit(1)
        evaluate(yaml_path, args.weights)

    elif args.mode == "predict":
        if not args.weights:
            print("Error: --weights required for predict mode")
            sys.exit(1)
        predict(args.data, args.weights, args.source)

    print("\n✓ Done.\n")


if __name__ == "__main__":
    main()