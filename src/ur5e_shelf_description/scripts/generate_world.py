#!/usr/bin/env python3
"""Generate the Gazebo (SDF 1.9) world from config/shelf_layout.yaml.

    python3 scripts/generate_world.py            # rewrites worlds/retail_shelf.sdf

The generated file is committed so the workspace builds without running this script,
but the layout YAML stays the single source of truth: re-run after editing it.
"""
import math
import pathlib
import sys
import yaml

PKG = pathlib.Path(__file__).resolve().parent.parent
LAYOUT = PKG / "config" / "shelf_layout.yaml"
OUT = PKG / "worlds" / "retail_shelf.sdf"


def box_model(name, center, size, rgb, static=True):
    return f"""
    <model name="{name}">
      <static>{str(static).lower()}</static>
      <pose>{center[0]:.4f} {center[1]:.4f} {center[2]:.4f} 0 0 0</pose>
      <link name="link">
        <collision name="collision"><geometry><box><size>{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}</size></box></geometry></collision>
        <visual name="visual">
          <geometry><box><size>{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}</size></box></geometry>
          <material><ambient>{rgb[0]} {rgb[1]} {rgb[2]} 1</ambient><diffuse>{rgb[0]} {rgb[1]} {rgb[2]} 1</diffuse></material>
        </visual>
      </link>
    </model>"""


def vis_box(name, center, size, rgb, shininess=None):
    """Visual-only static box: no collision, so it can never disturb physics, planning or the camera depth."""
    spec = f"<specular>{shininess} {shininess} {shininess} 1</specular>" if shininess else ""
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{center[0]:.4f} {center[1]:.4f} {center[2]:.4f} 0 0 0</pose>
      <link name="link">
        <visual name="visual">
          <geometry><box><size>{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}</size></box></geometry>
          <material><ambient>{rgb[0]} {rgb[1]} {rgb[2]} 1</ambient><diffuse>{rgb[0]} {rgb[1]} {rgb[2]} 1</diffuse>{spec}</material>
        </visual>
      </link>
    </model>"""


def environment(layout):
    """Decor that makes the cell look like a store aisle. Everything here is visual-only."""
    sh, tb = layout["shelf"], layout["table"]
    cx, cy = sh["center"]
    depth, width = sh["size"]
    t, h = sh["thickness"], sh["wall_height"]
    parts = []

    # tiled floor: grout lines every 0.6 m over the whole room
    for i, v in enumerate([k * 0.6 for k in range(-6, 7)]):
        parts.append(vis_box(f"grout_x{i}", (v, 0, 0.0015), (0.012, 7.2, 0.003), (0.30, 0.31, 0.33)))
        parts.append(vis_box(f"grout_y{i}", (0, v, 0.0015), (7.2, 0.012, 0.003), (0.30, 0.31, 0.33)))

    # room: back wall behind the shelf, side walls, wall behind the camera mast, plus a skirting stripe
    parts.append(vis_box("wall_back", (2.6, 0, 1.5), (0.05, 7.2, 3.0), (0.90, 0.88, 0.82)))
    parts.append(vis_box("wall_front", (-3.2, 0, 1.5), (0.05, 7.2, 3.0), (0.90, 0.88, 0.82)))
    parts.append(vis_box("wall_left", (0, 3.6, 1.5), (6.5, 0.05, 3.0), (0.86, 0.88, 0.90)))
    parts.append(vis_box("wall_right", (0, -3.6, 1.5), (6.5, 0.05, 3.0), (0.86, 0.88, 0.90)))
    parts.append(vis_box("stripe_back", (2.57, 0, 0.9), (0.02, 7.2, 0.12), (0.35, 0.37, 0.40)))
    parts.append(vis_box("stripe_left", (0, 3.57, 0.9), (6.5, 0.02, 0.12), (0.35, 0.37, 0.40)))
    parts.append(vis_box("stripe_right", (0, -3.57, 0.9), (6.5, 0.02, 0.12), (0.35, 0.37, 0.40)))

    # light safety square on the floor around the robot cell
    for name, c, s in (("n", (0.45, 0.0), (0.05, 2.5)), ("s", (-0.65, 0.0), (0.05, 2.5)),
                       ("e", (-0.1, 1.25), (1.15, 0.05)), ("w", (-0.1, -1.25), (1.15, 0.05))):
        parts.append(vis_box(f"safety_{name}", (c[0], c[1], 0.004), (s[0], s[1], 0.002), (0.92, 0.92, 0.90)))

    # shelf: steel corner posts, price-tag rails on the board fronts, kick plate
    front = cx - depth / 2
    for j, (px, py) in enumerate(((front, cy + width / 2), (front, cy - width / 2),
                                  (front + depth, cy + width / 2), (front + depth, cy - width / 2))):
        parts.append(vis_box(f"shelf_post_{j}", (px, py, (h + 0.05) / 2), (0.03, 0.03, h + 0.05), (0.55, 0.57, 0.60), 0.4))
    parts.append(vis_box("shelf_kick", (front + 0.01, cy, 0.04), (0.02, width, 0.08), (0.25, 0.25, 0.27)))
    for i, top in enumerate(sh["board_tops"]):
        parts.append(vis_box(f"price_rail_{i}", (front - 0.0015, cy, top - t / 2), (0.003, width - 0.04, t * 0.8), (0.95, 0.95, 0.92)))
        for k in range(4):  # coloured price tags on the rail
            ty = cy - width / 2 + 0.12 + k * 0.20
            col = ((0.20, 0.20, 0.22), (0.75, 0.75, 0.77), (0.35, 0.35, 0.38), (0.88, 0.88, 0.90))[(k + i) % 4]
            parts.append(vis_box(f"price_tag_{i}_{k}", (front - 0.0035, ty, top - t / 2), (0.002, 0.07, t * 0.6), col))

    # delivery table: slot outlines so the drop-off positions are visible, edge trim
    tx, ty = tb["center"]
    tsx, tsy = tb["size"]
    for k, (sx, sy) in enumerate(tb["slots_xy"]):
        parts.append(vis_box(f"slot_mark_{k}", (sx, sy, tb["top"] + 0.0004), (0.085, 0.085, 0.0008), (0.92, 0.92, 0.90)))
        parts.append(vis_box(f"slot_in_{k}", (sx, sy, tb["top"] + 0.0006), (0.075, 0.075, 0.0008), (0.50, 0.50, 0.53)))
    parts.append(vis_box("table_trim", (tx, ty - tsy / 2 - 0.002, tb["top"] - 0.02), (tsx, 0.004, 0.04), (0.30, 0.32, 0.36)))
    return "".join(parts)


def item_model(name, it, z_bottom):
    sx, sy, sz = it["size"]
    m = it["mass"]
    r, g, b = it["rgb"]
    if it["shape"] == "box":
        geom = f"<box><size>{sx} {sy} {sz}</size></box>"
        ixx, iyy, izz = (m / 12 * (sy**2 + sz**2), m / 12 * (sx**2 + sz**2), m / 12 * (sx**2 + sy**2))
    else:
        rad = sx / 2
        geom = f"<cylinder><radius>{rad}</radius><length>{sz}</length></cylinder>"
        ixx = iyy = m / 12 * (3 * rad**2 + sz**2)
        izz = m / 2 * rad**2
    x, y = it["xy"]
    z = z_bottom + sz / 2 + 0.001
    return f"""
    <model name="{name}">
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
      <link name="link">
        <inertial>
          <mass>{m}</mass>
          <inertia><ixx>{ixx:.6g}</ixx><iyy>{iyy:.6g}</iyy><izz>{izz:.6g}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
        </inertial>
        <collision name="collision">
          <geometry>{geom}</geometry>
          <surface>
            <friction><ode><mu>1.5</mu><mu2>1.5</mu2></ode></friction>
            <contact><ode><kp>1e6</kp><kd>100</kd></ode></contact>
          </surface>
        </collision>
        <visual name="visual">
          <geometry>{geom}</geometry>
          <material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse><specular>0.1 0.1 0.1 1</specular></material>
        </visual>
      </link>
    </model>"""


def build(layout):
    sh, tb = layout["shelf"], layout["table"]
    cx, cy = sh["center"]
    depth, width = sh["size"]
    t, h = sh["thickness"], sh["wall_height"]
    parts = []

    # shelf: boards, two side walls, back wall
    for i, top in enumerate(sh["board_tops"]):
        parts.append(box_model(f"shelf_board_{i}", (cx, cy, top - t / 2), (depth, width, t), (0.60, 0.45, 0.30)))
    for side, sgn in (("left", 1), ("right", -1)):
        parts.append(box_model(f"shelf_side_{side}", (cx, cy + sgn * (width / 2 - t / 2), h / 2),
                               (depth, t, h), (0.55, 0.40, 0.27)))
    parts.append(box_model("shelf_back", (cx + depth / 2 - t / 2, cy, h / 2), (t, width, h), (0.50, 0.37, 0.25)))

    # delivery table
    tx, ty = tb["center"]
    tsx, tsy = tb["size"]
    parts.append(box_model("delivery_table", (tx, ty, tb["top"] / 2), (tsx, tsy, tb["top"]), (0.75, 0.75, 0.78)))

    parts.append(environment(layout))

    # items
    for name, it in layout["items"].items():
        parts.append(item_model(name, it, sh["board_tops"][it["board"]]))

    wname = layout["world_name"]
    return f"""<?xml version="1.0" ?>
<!-- GENERATED by scripts/generate_world.py from config/shelf_layout.yaml - do not edit by hand. -->
<sdf version="1.9">
  <world name="{wname}">
    <physics name="1ms" type="ode">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <scene>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.85 0.9 0.95 1</background>
      <shadows>true</shadows>
    </scene>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 6 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.3 0.2 -1.0</direction>
    </light>
    <light type="point" name="shelf_light">
      <pose>0.35 0 1.6 0 0 0</pose>
      <diffuse>0.6 0.6 0.6 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>6</range><constant>0.5</constant><linear>0.05</linear><quadratic>0.01</quadratic></attenuation>
      <cast_shadows>false</cast_shadows>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry></collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>
          <material><ambient>0.45 0.47 0.5 1</ambient><diffuse>0.45 0.47 0.5 1</diffuse></material>
        </visual>
      </link>
    </model>
{''.join(parts)}
  </world>
</sdf>
"""


def main():
    layout = yaml.safe_load(LAYOUT.read_text())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(build(layout))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
