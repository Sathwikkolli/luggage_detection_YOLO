"""
Evaluate YOLOv8 model and save all results, plots, and annotated images.

USAGE:
    python evaluate_and_save.py \
        --data /home/ksathwik/projects/yolo/xray_dataset \
        --weights /home/ksathwik/projects/yolo/runs/detect/runs/xray/xray_run/weights/best.pt
"""

import json
import csv
import argparse
from pathlib import Path
from datetime import datetime

CONFIG = {
    "conf": 0.25,
    "iou":  0.45,
}

CLASS_NAMES = {
    0: "class_0",
    1: "class_1",
    2: "class_2",
    3: "class_3",
    4: "class_4",
}


def run(data_root: str, weights: str):
    from ultralytics import YOLO

    data_root  = Path(data_root).resolve()
    yaml_path  = data_root / "data_fixed.yaml"
    output_dir = Path("results") / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not yaml_path.exists():
        yaml_path = data_root / "data.yaml"
    print(f"Using yaml: {yaml_path}")

    model = YOLO(weights)

    # ── 1. Eval with plots ──
    print("\n[1/3] Running evaluation + generating plots...")
    metrics = model.val(
        data=str(yaml_path),
        split="test",
        conf=CONFIG["conf"],
        iou=CONFIG["iou"],
        plots=True,
        save_json=True,
        project=str(output_dir),
        name="plots",
        exist_ok=True,
        verbose=True,
    )

    # ── 2. Save CSV + JSON ──
    print("\n[2/3] Saving metrics...")
    class_names = list(CLASS_NAMES.values())

    rows = []
    for i, name in enumerate(class_names):
        rows.append({
            "class":     name,
            "precision": round(float(metrics.box.p[i]),    4),
            "recall":    round(float(metrics.box.r[i]),    4),
            "mAP50":     round(float(metrics.box.ap50[i]), 4),
            "mAP50-95":  round(float(metrics.box.ap[i]),   4),
        })
    rows.append({
        "class":     "ALL",
        "precision": round(float(metrics.box.mp),    4),
        "recall":    round(float(metrics.box.mr),    4),
        "mAP50":     round(float(metrics.box.map50), 4),
        "mAP50-95":  round(float(metrics.box.map),   4),
    })

    csv_path = output_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class","precision","recall","mAP50","mAP50-95"])
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "metrics.json"
    with open(json_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "weights":   str(weights),
            "overall": {
                "mAP50":     round(float(metrics.box.map50), 4),
                "mAP50_95":  round(float(metrics.box.map),   4),
                "precision": round(float(metrics.box.mp),    4),
                "recall":    round(float(metrics.box.mr),    4),
            },
            "per_class": {
                name: {
                    "precision": round(float(metrics.box.p[i]),    4),
                    "recall":    round(float(metrics.box.r[i]),    4),
                    "mAP50":     round(float(metrics.box.ap50[i]), 4),
                    "mAP50_95":  round(float(metrics.box.ap[i]),   4),
                }
                for i, name in enumerate(class_names)
            }
        }, f, indent=2)

    print(f"  ✓ metrics.csv  → {csv_path}")
    print(f"  ✓ metrics.json → {json_path}")

    # ── 3. Annotated predictions ──
    print("\n[3/3] Running inference on test set...")
    model.predict(
        source=str(data_root / "test" / "images"),
        conf=CONFIG["conf"],
        iou=CONFIG["iou"],
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(output_dir),
        name="annotated",
        exist_ok=True,
        verbose=False,
    )
    print(f"  ✓ Annotated images → {output_dir / 'annotated'}")

    # ── Summary ──
    print(f"""
═══════════════════════════════════════
  Done. Results saved to: {output_dir}
  ├── plots/
  │   ├── confusion_matrix.png
  │   ├── confusion_matrix_normalized.png
  │   ├── PR_curve.png
  │   ├── F1_curve.png
  │   ├── P_curve.png
  │   └── R_curve.png
  ├── annotated/   (test images with boxes)
  ├── metrics.csv
  └── metrics.json

  mAP@50:    {metrics.box.map50:.4f}
  mAP@50-95: {metrics.box.map:.4f}
  Precision: {metrics.box.mp:.4f}
  Recall:    {metrics.box.mr:.4f}
═══════════════════════════════════════
    """)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",    required=True,  help="Path to dataset root")
    parser.add_argument("--weights", required=True,  help="Path to best.pt")
    args = parser.parse_args()
    run(args.data, args.weights)