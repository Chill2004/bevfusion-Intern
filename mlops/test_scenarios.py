"""Tests of the scenario slices and simulated faults, without a server."""
import io

import numpy as np
import pytest
import scenarios
from PIL import Image


def sample(token, name, x, names=("car",)):
    """One object per entry of x, x metres in front of the car."""
    n = len(x)
    boxes = np.zeros((n, 7))
    boxes[:, 1] = x
    return {"token": token, "lidar_path": f"./data/nuscenes/samples/LIDAR_TOP/{name}__LIDAR_TOP__1.pcd.bin",
            "lidar2ego_rotation": [1, 0, 0, 0], "lidar2ego_translation": [0, 0, 0],
            "gt_boxes": boxes, "gt_names": np.array(list(names) * n), "valid_flag": np.ones(n, bool)}


def boxes_at(x):
    boxes = np.zeros((len(x), 9))
    boxes[:, 1] = x
    return {"boxes": boxes, "scores": np.full(len(x), 0.9), "labels": np.zeros(len(x), int)}


def test_slices_split_by_weather_place_and_distance():
    infos = [sample("wet", scenarios.RAIN[0] + "-0400", [10, 30]), sample("dry", "n015-2018-10-08", [10, 30])]
    preds = {"wet": boxes_at([10, 30]), "dry": boxes_at([10])}  # misses the far car when dry
    s = scenarios.score_slices(infos, preds, min_objects=1)
    assert {k: v["samples"] for k, v in s.items()} == {"rain": 1, "dry": 1, "singapore": 1, "near": 2, "far": 2}
    assert s["rain"]["map"] == pytest.approx(1)
    assert s["near"]["map"] == pytest.approx(1)
    assert s["dry"]["map"] == s["singapore"]["map"] < 0.6
    assert s["far"]["map"] < 0.6


def test_classes_with_few_objects_are_left_out():
    infos = [sample("a", "n015", [10, 12])]
    assert np.isnan(scenarios.score_slices(infos, {"a": boxes_at([10])}, min_objects=3)["near"]["map"])


def jpeg():
    image = np.random.default_rng(0).integers(0, 255, (32, 32, 3), np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "JPEG")
    return buffer.getvalue()


def pixels(data):
    return np.asarray(Image.open(io.BytesIO(data)), float)


def test_camera_faults():
    images = [jpeg()] * 6
    lost = scenarios.FAULTS["front camera lost"].images(images)
    assert pixels(lost[0]).max() == 0 and lost[1:] == images[1:]
    assert all(pixels(x).max() == 0 for x in scenarios.FAULTS["all cameras lost"].images(images))
    assert pixels(scenarios.FAULTS["dark cameras"].images(images)[0]).mean() < 0.2 * pixels(images[0]).mean()
    assert pixels(scenarios.FAULTS["blurred cameras"].images(images)[0]).std() < 0.5 * pixels(images[0]).std()


def test_turned_camera_leaves_the_original_alone():
    info = {"cams": {"CAM_FRONT": {"sensor2lidar_rotation": np.eye(3)}}}
    turned = scenarios.FAULTS["cameras turned 2 deg"].info(info)["cams"]["CAM_FRONT"]["sensor2lidar_rotation"]
    assert np.rad2deg(np.arccos((np.trace(turned) - 1) / 2)) == pytest.approx(2)
    assert (info["cams"]["CAM_FRONT"]["sensor2lidar_rotation"] == np.eye(3)).all()


def test_lidar_faults():
    # front, right, behind; the last one from an earlier scan
    points = np.array([[0, 10, 0, 0, 0], [10, 0, 0, 0, 0], [0, -10, 0, 0, 0.1]], np.float32)
    assert (scenarios.FAULTS["lidar front blocked"].points(points) == points[1:]).all()
    assert (scenarios.FAULTS["lidar one scan"].points(points) == points[:2]).all()
    many = np.zeros((10000, 5), np.float32)
    assert 2300 < len(scenarios.FAULTS["lidar 25% of points"].points(many)) < 2700
