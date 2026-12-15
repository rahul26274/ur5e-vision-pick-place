"""sensor_msgs/Image <-> numpy without cv_bridge.

cv_bridge is built against NumPy 1.x, which breaks as soon as ultralytics/torch pull in
NumPy 2.x, so the few encodings we need are decoded by hand."""
import numpy as np
from sensor_msgs.msg import Image


def image_to_rgb(msg: Image) -> np.ndarray:
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.encoding in ("rgb8", "bgr8"):
        img = buf.reshape(msg.height, msg.step // 3, 3)[:, :msg.width]
        return img[..., ::-1].copy() if msg.encoding == "bgr8" else img.copy()
    if msg.encoding in ("rgba8", "bgra8"):
        img = buf.reshape(msg.height, msg.step // 4, 4)[:, :msg.width, :3]
        return img[..., ::-1].copy() if msg.encoding == "bgra8" else img.copy()
    raise ValueError(f"unsupported colour encoding {msg.encoding}")


def image_to_depth(msg: Image) -> np.ndarray:
    """Depth in metres as float32 (H, W)."""
    if msg.encoding == "32FC1":
        arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
        return arr.copy()
    if msg.encoding == "16UC1":  # millimetres
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return arr.astype(np.float32) / 1000.0
    raise ValueError(f"unsupported depth encoding {msg.encoding}")


def rgb_to_image(rgb: np.ndarray, header) -> Image:
    msg = Image()
    msg.header = header
    msg.height, msg.width = rgb.shape[:2]
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    return msg
