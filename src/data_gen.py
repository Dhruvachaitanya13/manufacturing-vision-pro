import random

import albumentations as A
import cv2
import numpy as np
import yaml
from loguru import logger
from tqdm import tqdm

from .config import settings

# YOLO class ids. Order matters: it is the index in data.yaml.
CLASSES = ("scratch", "stain", "pit")


class AdvancedDataFactory:
    """
    Generates a synthetic surface-inspection dataset in YOLO format.

    Each image is a brushed-metal texture with sensor noise and a lighting
    gradient. A configurable share of images get 1-3 defects, each one of:

    * scratch: a thin dark line, sometimes curved
    * stain: an irregular, blurred, slightly darker blob
    * pit: a small dark crater with a bright rim
    """

    def __init__(self, num_train: int = 500, num_val: int = 100, defect_rate: float = 0.6, seed: int = 42):
        self.num_train = num_train
        self.num_val = num_val
        self.defect_rate = defect_rate
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.size = settings.IMG_SIZE
        self.dataset_dir = settings.DATA_PATH / "dataset"

        # Applied before defects are drawn so defects keep crisp edges.
        self.augmentor = A.Compose(
            [
                A.RandomBrightnessContrast(p=0.5),
                A.GaussNoise(std_range=(0.01, 0.04), per_channel=False, p=0.4),  # mild sensor noise
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                A.MotionBlur(p=0.1),  # conveyor-belt movement
            ],
            seed=seed,
        )
        self._setup_directories()

    def _setup_directories(self):
        for split in ("train", "val"):
            (self.dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ textures
    def _generate_texture(self) -> np.ndarray:
        """Brushed metal: grey base, horizontal grain, vertical lighting gradient."""
        s = self.size
        base = self.rng.randint(150, 200)
        img = np.full((s, s, 3), base, dtype=np.float32)
        grain = self.np_rng.normal(0, 1, (s, 1, 1)) * 12  # streaks along x
        img += grain + self.np_rng.normal(0, 8, (s, s, 1))
        gradient = np.linspace(0, self.rng.uniform(20, 60), s, dtype=np.float32)[:, None, None]
        img -= gradient
        return np.clip(img, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------- defects
    def _bbox(self, x_min, y_min, x_max, y_max, pad=4):
        s = self.size
        x_min, y_min = max(0, x_min - pad), max(0, y_min - pad)
        x_max, y_max = min(s - 1, x_max + pad), min(s - 1, y_max + pad)
        return ((x_min + x_max) / 2 / s, (y_min + y_max) / 2 / s, (x_max - x_min) / s, (y_max - y_min) / s)

    def _scratch(self, img):
        s = self.size
        x1, y1 = self.rng.randint(40, s - 40), self.rng.randint(40, s - 40)
        length, angle = self.rng.randint(60, 220), self.rng.uniform(0, np.pi)
        bend = self.rng.uniform(-25, 25)
        t = np.linspace(0, 1, 24)
        xs = x1 + np.cos(angle) * length * t - np.sin(angle) * bend * np.sin(np.pi * t)
        ys = y1 + np.sin(angle) * length * t + np.cos(angle) * bend * np.sin(np.pi * t)
        pts = np.stack([np.clip(xs, 0, s - 1), np.clip(ys, 0, s - 1)], axis=1).astype(np.int32)
        shade = self.rng.randint(30, 80)
        cv2.polylines(img, [pts], False, (shade, shade, shade), self.rng.randint(1, 3), cv2.LINE_AA)
        return self._bbox(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())

    def _stain(self, img):
        s = self.size
        cx, cy = self.rng.randint(50, s - 50), self.rng.randint(50, s - 50)
        r = self.rng.randint(14, 40)
        angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        radii = r * (1 + 0.35 * self.np_rng.uniform(-1, 1, angles.size))
        pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1).astype(np.int32)
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        mask = cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32) / 255 * self.rng.uniform(0.35, 0.6)
        tint = np.array([self.rng.randint(60, 110)] * 3, np.float32)
        img[:] = (img * (1 - mask[..., None]) + tint * mask[..., None]).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(pts)
        return self._bbox(x, y, x + w, y + h)

    def _pit(self, img):
        s = self.size
        cx, cy = self.rng.randint(30, s - 30), self.rng.randint(30, s - 30)
        r = self.rng.randint(4, 10)
        cv2.circle(img, (cx, cy), r + 2, (225, 225, 225), 1, cv2.LINE_AA)  # bright rim
        cv2.circle(img, (cx, cy), r, (25, 25, 25), -1, cv2.LINE_AA)  # dark crater
        return self._bbox(cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2, pad=3)

    def _add_defects(self, img):
        labels = []
        for _ in range(self.rng.choice((1, 1, 2, 3))):
            cls = self.rng.randrange(len(CLASSES))
            box = (self._scratch, self._stain, self._pit)[cls](img)
            labels.append(f"{cls} " + " ".join(f"{v:.6f}" for v in box))
        return labels

    # ------------------------------------------------------------------- dataset
    def generate(self):
        logger.info(f"Generating dataset: {self.num_train} train / {self.num_val} val, classes {CLASSES}")
        counts = {c: 0 for c in CLASSES}
        for split, count in (("train", self.num_train), ("val", self.num_val)):
            img_dir = self.dataset_dir / "images" / split
            lbl_dir = self.dataset_dir / "labels" / split
            for i in tqdm(range(count), desc=f"Generating {split}"):
                img = self.augmentor(image=self._generate_texture())["image"]
                labels = self._add_defects(img) if self.rng.random() < self.defect_rate else []
                for line in labels:
                    counts[CLASSES[int(line.split()[0])]] += 1
                (lbl_dir / f"{split}_{i}.txt").write_text("\n".join(labels))
                cv2.imwrite(str(img_dir / f"{split}_{i}.jpg"), img)

        self._write_yaml()
        logger.success(f"Dataset ready. Defect instances: {counts}")
        return counts

    def _write_yaml(self):
        config = {
            "path": str(self.dataset_dir.absolute()),
            "train": "images/train",
            "val": "images/val",
            "names": dict(enumerate(CLASSES)),
        }
        with open(settings.DATA_PATH / "data.yaml", "w") as f:
            yaml.dump(config, f)
