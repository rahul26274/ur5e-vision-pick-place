"""2-D item detectors. Both return a list of Detection(name, conf, xyxy) in pixel coordinates.

* YoloDetector  - the trained model (ultralytics YOLOv8), the real perception pipeline.
* ColorDetector - HSV colour segmentation. A training-free baseline: lets the whole pipeline
                  be exercised before a model exists and serves as a sanity reference."""
import colorsys
from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    name: str
    conf: float
    xyxy: tuple


class ColorDetector:
    def __init__(self, items: dict, hue_tol=12, sat_min=150, val_min=40, min_area=120):
        import cv2  # noqa: F401  (fail early if OpenCV is missing)
        self.items = items
        self.hue_tol, self.sat_min, self.val_min, self.min_area = hue_tol, sat_min, val_min, min_area

    def _mask(self, hsv, rgb01):
        import cv2
        h = int(round(colorsys.rgb_to_hsv(*rgb01)[0] * 179))
        lo, hi = h - self.hue_tol, h + self.hue_tol
        ranges = []
        if lo < 0:
            ranges = [(0, hi), (180 + lo, 179)]
        elif hi > 179:
            ranges = [(lo, 179), (0, hi - 180)]
        else:
            ranges = [(lo, hi)]
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for a, b in ranges:
            mask |= cv2.inRange(hsv, (a, self.sat_min, self.val_min), (b, 255, 255))
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    def detect(self, rgb):
        import cv2
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        out = []
        for name, it in self.items.items():
            mask = self._mask(hsv, it["rgb"])
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            out.append(Detection(name, float(min(0.99, area / 600.0)), (x, y, x + w, y + h)))
        return out


class YoloDetector:
    def __init__(self, weights, conf=0.4, imgsz=640, device="cpu"):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def detect(self, rgb):
        res = self.model.predict(rgb[..., ::-1], conf=self.conf, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        names = res.names
        out = []
        for box, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                             res.boxes.cls.cpu().numpy()):
            out.append(Detection(names[int(k)], float(c), tuple(float(v) for v in box)))
        return out
