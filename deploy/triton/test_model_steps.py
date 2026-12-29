"""Tests of the Triton model's steps that run without a GPU or mmdet3d."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "model_repository" / "bevfusion" / "1"))

import tta  # noqa: E402
from gpu_images import GpuImagePreprocessor  # noqa: E402

CLASSES = ["car", "pedestrian"]


def box(x, y, yaw=0.0):
    return [x, y, 0, 2, 4, 1.5, yaw, 0, 0]


def one_pass(boxes, scores, labels):
    return (np.array(boxes, np.float32).reshape(-1, 9), np.array(scores, np.float32), np.array(labels, np.int32))


def test_parse_passes():
    assert tta.parse_passes(None) == tta.parse_passes("none") == []
    assert tta.parse_passes("flip") == ["none", "h", "v", "hv"]
    assert tta.parse_passes("none, h") == ["none", "h"]
    with pytest.raises(ValueError):
        tta.parse_passes("none,x")


@pytest.mark.parametrize("name, signs", [("h", (1, -1)), ("v", (-1, 1)), ("hv", (-1, -1))])
def test_flip_mirrors_points_and_matrix_together(name, signs):
    points = torch.tensor([[1.0, 2.0, 3.0, 4.0, 0.0]])
    data = {"points": [points], "lidar_aug_matrix": torch.eye(4)[None]}
    out = tta.flip_inputs(data, name)
    assert out["points"][0][0, :3].tolist() == [signs[0] * 1.0, signs[1] * 2.0, 3.0]
    # the matrix must take an original point to where the flipped one is
    moved = out["lidar_aug_matrix"][0] @ torch.tensor([1.0, 2.0, 3.0, 1.0])
    assert torch.equal(moved[:3], out["points"][0][0, :3])
    assert points[0, 1] == 2  # the input is left alone


def test_merge_joins_the_same_object_and_keeps_classes_apart():
    boxes, scores, labels = tta.merge([
        one_pass([box(0, 0), box(0.1, 0)], [0.8, 0.6], [0, 1]),
        one_pass([box(0.5, 0)], [0.4], [0]),
    ], CLASSES)
    assert labels.tolist() == [0, 1]
    assert scores == pytest.approx([0.6, 0.3])  # a pass that misses the object counts as 0
    assert boxes[0, 0] == pytest.approx(0.5 / 3)  # weighted by score


def test_merge_keeps_distant_objects_and_averages_opposite_headings():
    boxes, _, _ = tta.merge([
        one_pass([box(0, 0, 0.1), box(5, 0)], [0.9, 0.5], [0, 0]),
        one_pass([box(0, 0, np.pi + 0.1)], [0.9], [0]),
    ], CLASSES)
    assert len(boxes) == 2
    assert boxes[0, 6] == pytest.approx(0.1, abs=1e-5)


def test_merge_of_nothing():
    boxes, scores, labels = tta.merge([one_pass([], [], [])], CLASSES)
    assert boxes.shape == (0, 9) and len(scores) == len(labels) == 0


def test_images_are_resized_cropped_and_normalised():
    prep = GpuImagePreprocessor(
        {"final_dim": (256, 704), "resize_lim": [0.48, 0.48], "bot_pct_lim": [0.0, 0.0]},
        {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}, "cpu")
    data = io.BytesIO()
    Image.new("RGB", (1600, 900), (255, 0, 0)).save(data, "PNG")
    images, matrices = prep.transform(prep.decode([data.getvalue()] * 6))
    assert len(images) == len(matrices) == 6
    assert images[0].shape == (3, 256, 704)
    assert images[0][:, 0, 0].tolist() == pytest.approx([2, -2, -2])
    # 1600x900 becomes 768x432; the crop drops the 176 rows of sky and 32 columns on each side
    assert (matrices[0] @ [1600, 900, 0, 1])[:2] == pytest.approx([736, 256])
