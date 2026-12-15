import os
from glob import glob

from setuptools import find_packages, setup

package_name = "ur5e_shelf_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="rahul26274",
    maintainer_email="rahul26274@users.noreply.github.com",
    description="Camera perception for the UR5e shelf pick-and-place: YOLO + depth.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "detector_node = ur5e_shelf_perception.detector_node:main",
            "dataset_collector = ur5e_shelf_perception.dataset_collector:main",
            "train_yolo = ur5e_shelf_perception.train_yolo:main",
        ],
    },
)
