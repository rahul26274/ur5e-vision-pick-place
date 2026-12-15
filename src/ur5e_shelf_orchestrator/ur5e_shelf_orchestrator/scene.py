"""Collision boxes of the shelf and delivery table for the MoveIt planning scene.

Mirrors scripts/generate_world.py in ur5e_shelf_description (same layout YAML), so the planner
sees exactly the geometry that exists in Gazebo."""


def cell_collision_boxes(layout):
    """Returns {id: (center_xyz, size_xyz)} in the world frame."""
    sh, tb = layout["shelf"], layout["table"]
    cx, cy = sh["center"]
    depth, width = sh["size"]
    t, h = sh["thickness"], sh["wall_height"]
    boxes = {}
    for i, top in enumerate(sh["board_tops"]):
        boxes[f"shelf_board_{i}"] = ((cx, cy, top - t / 2), (depth, width, t))
    for side, sgn in (("left", 1), ("right", -1)):
        boxes[f"shelf_side_{side}"] = ((cx, cy + sgn * (width / 2 - t / 2), h / 2), (depth, t, h))
    boxes["shelf_back"] = ((cx + depth / 2 - t / 2, cy, h / 2), (t, width, h))
    tx, ty = tb["center"]
    tsx, tsy = tb["size"]
    boxes["delivery_table"] = ((tx, ty, tb["top"] / 2), (tsx, tsy, tb["top"]))
    return boxes


def camera_keepout_boxes(layout):
    """A slab of free space just below the camera boom that the arm must not enter.

    It exists only in the MoveIt planning scene (not in Gazebo). Planning plans around the thin
    boom and the camera body, but gives no margin: without a slab paths pass a few centimetres
    from the camera. The slab stops 3 cm below the lowest point of the camera so that it never
    touches the robot's own camera links (which would register as a permanent collision)."""
    cam = layout["camera"]
    mx = cam["mast_xy"][0]
    cx, cy, cz = cam["xyz"]
    z_top = cz - 0.07                      # camera body bottom is about cz - 0.04
    z_bot = z_top - 0.08                   # thin: the stowed arm's wrist already reaches z ~ 1.1
    x_lo, x_hi = max(mx + 0.10, cx - 0.35), cx + 0.30
    return {"camera_keepout": (((x_lo + x_hi) / 2, cy, (z_bot + z_top) / 2),
                               (x_hi - x_lo, 0.50, z_top - z_bot))}
