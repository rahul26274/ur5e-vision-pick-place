import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ur5e_shelf_perception.detectors import ColorDetector  # noqa: E402

LAYOUT = pathlib.Path(__file__).resolve().parents[2] / "ur5e_shelf_description/config/shelf_layout.yaml"


def test_each_item_colour_is_found_and_brown_shelf_is_ignored():
    items = yaml.safe_load(LAYOUT.read_text())["items"]
    img = np.full((240, 320, 3), (150, 150, 155), np.uint8)
    img[150:240, :] = (153, 115, 77)                         # brown shelf board colour
    boxes = {}
    for i, (name, it) in enumerate(items.items()):
        x = 20 + i * 70
        img[100:140, x:x + 30] = [int(c * 255 * 0.85) for c in it["rgb"]]   # lit at 85 %
        boxes[name] = (x, 100, x + 30, 140)
    det = {d.name: d for d in ColorDetector(items).detect(img)}
    assert set(det) == set(items), det.keys()
    for name, b in boxes.items():
        assert np.allclose(det[name].xyxy, b, atol=2)
