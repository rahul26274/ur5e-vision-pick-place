"""The MoveIt planning scene must match the Gazebo world generated from the same layout."""
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ur5e_shelf_orchestrator.scene import cell_collision_boxes  # noqa: E402


def test_collision_boxes_equal_sdf_models():
    layout = yaml.safe_load((ROOT / "ur5e_shelf_description/config/shelf_layout.yaml").read_text())
    world = ET.parse(ROOT / "ur5e_shelf_description/worlds/retail_shelf.sdf").getroot().find("world")
    models = {m.get("name"): m for m in world.findall("model")}
    for name, (c, s) in cell_collision_boxes(layout).items():
        m = models[name]
        pose = [float(v) for v in m.find("pose").text.split()]
        size = [float(v) for v in m.find("link/collision/geometry/box/size").text.split()]
        assert np.allclose(pose[:3], c, atol=1e-3), name
        assert np.allclose(size, s, atol=1e-3), name
