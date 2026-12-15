"""Loader for the shared work-cell layout (ur5e_shelf_description/config/shelf_layout.yaml)."""
import os

import yaml
from ament_index_python.packages import get_package_share_directory


def load_layout(path: str = "") -> dict:
    if not path:
        path = os.path.join(get_package_share_directory("ur5e_shelf_description"),
                            "config", "shelf_layout.yaml")
    with open(path) as f:
        return yaml.safe_load(f)
