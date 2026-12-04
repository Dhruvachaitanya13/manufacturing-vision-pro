from __future__ import annotations

import json
import shutil
import time

from loguru import logger
from ultralytics import YOLO

from .config import settings


class TrainingPipeline:
    """
    Trains the defect detector and records how good it is.

    1. Checks the dataset config exists.
    2. Fine-tunes a pretrained YOLOv8 model (transfer learning).
    3. Validates on the held-out split and writes metrics.json
       (overall and per-class precision, recall, mAP).
    4. Exports the best weights to ONNX for deployment.
    """

    def __init__(self, epochs: int | None = None):
        self.yaml_path = settings.DATA_PATH / "data.yaml"
        self.save_dir = settings.MODEL_PATH / settings.PROJECT_NAME
        self.epochs = epochs or settings.EPOCHS

        if not self.yaml_path.exists():
            raise FileNotFoundError(f"Missing data configuration: {self.yaml_path}. Run `python main.py gen` first.")

    def archive_previous_run(self):
        """Moves an earlier run aside so results are never mixed."""
        if self.save_dir.exists():
            target = self.save_dir.parent / f"{settings.PROJECT_NAME}_{time.strftime('%Y%m%d-%H%M%S')}"
            logger.warning(f"Archiving previous run to {target}")
            shutil.move(str(self.save_dir), str(target))

    def run(self) -> dict:
        self.archive_previous_run()
        logger.info(f"Loading base model {settings.MODEL_TYPE}; training {self.epochs} epochs on {settings.DEVICE}")
        model = YOLO(settings.MODEL_TYPE)
        model.train(
            data=str(self.yaml_path),
            epochs=self.epochs,
            imgsz=settings.IMG_SIZE,
            batch=settings.BATCH_SIZE,
            device=settings.DEVICE,
            project=str(settings.MODEL_PATH),
            name=settings.PROJECT_NAME,
            exist_ok=True,
            patience=settings.PATIENCE,
            seed=settings.SEED,
            plots=True,
            verbose=True,
        )
        best = YOLO(self.save_dir / "weights" / "best.pt")
        metrics = self.evaluate(best)
        self.export(best)
        return metrics

    def evaluate(self, model: YOLO) -> dict:
        """Validates on the val split and writes metrics.json next to the weights."""
        result = model.val(data=str(self.yaml_path), imgsz=settings.IMG_SIZE, device=settings.DEVICE, plots=False)
        box = result.box
        per_class = {}
        for i, cls_idx in enumerate(box.ap_class_index):
            p, r, ap50, ap = box.class_result(i)
            per_class[result.names[int(cls_idx)]] = {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "mAP50": round(float(ap50), 4),
                "mAP50-95": round(float(ap), 4),
            }
        metrics = {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50-95": round(float(box.map), 4),
            "per_class": per_class,
            "inference_ms_per_image": round(float(result.speed["inference"]), 2),
            "device": settings.DEVICE,
            "epochs": self.epochs,
        }
        out = self.save_dir / "metrics.json"
        out.write_text(json.dumps(metrics, indent=2))
        logger.success(f"mAP50 {metrics['mAP50']:.3f}, mAP50-95 {metrics['mAP50-95']:.3f}. Saved {out}")
        if metrics["mAP50"] < 0.5:
            logger.warning("mAP50 below 0.5: generate more data or train longer.")
        return metrics

    def export(self, model: YOLO):
        path = model.export(format="onnx", imgsz=settings.IMG_SIZE, dynamic=False)
        logger.success(f"Exported ONNX model to {path}")
