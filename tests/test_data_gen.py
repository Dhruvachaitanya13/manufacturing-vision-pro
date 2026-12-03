import cv2
import yaml

from src.config import settings
from src.data_gen import CLASSES, AdvancedDataFactory


def make(tmp_path, monkeypatch, seed=7, n_train=40, n_val=10):
    monkeypatch.setattr(settings, "DATA_PATH", tmp_path)
    factory = AdvancedDataFactory(num_train=n_train, num_val=n_val, defect_rate=0.8, seed=seed)
    counts = factory.generate()
    return factory, counts


def test_writes_valid_yolo_labels(tmp_path, monkeypatch):
    factory, counts = make(tmp_path, monkeypatch)
    labels = list((factory.dataset_dir / "labels" / "train").glob("*.txt"))
    assert len(labels) == 40
    for path in labels:
        for line in filter(None, path.read_text().splitlines()):
            cls, *box = line.split()
            assert int(cls) in range(len(CLASSES))
            x, y, w, h = map(float, box)
            assert 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
            assert x - w / 2 >= -1e-6 and x + w / 2 <= 1 + 1e-6


def test_all_three_classes_appear(tmp_path, monkeypatch):
    _, counts = make(tmp_path, monkeypatch)
    assert set(counts) == set(CLASSES)
    assert all(n > 0 for n in counts.values())


def test_images_match_configured_size(tmp_path, monkeypatch):
    factory, _ = make(tmp_path, monkeypatch, n_train=3, n_val=1)
    img = cv2.imread(str(next((factory.dataset_dir / "images" / "train").glob("*.jpg"))))
    assert img.shape == (settings.IMG_SIZE, settings.IMG_SIZE, 3)


def test_data_yaml_lists_classes(tmp_path, monkeypatch):
    make(tmp_path, monkeypatch, n_train=2, n_val=1)
    config = yaml.safe_load((tmp_path / "data.yaml").read_text())
    assert config["names"] == dict(enumerate(CLASSES))


def test_same_seed_same_labels(tmp_path, monkeypatch):
    a, _ = make(tmp_path / "a", monkeypatch, seed=3, n_train=10, n_val=2)
    b, _ = make(tmp_path / "b", monkeypatch, seed=3, n_train=10, n_val=2)
    for name in ("train_0.txt", "train_5.txt", "train_9.txt"):
        assert (a.dataset_dir / "labels/train" / name).read_text() == (b.dataset_dir / "labels/train" / name).read_text()
