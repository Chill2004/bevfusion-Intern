"""Triton Python backend for BEVFusion 3D object detection.

Inputs come from one nuScenes-style sample: six camera images (encoded JPEG/PNG
bytes, in the camera order of the info files), their calibration matrices and,
optionally, a LiDAR point cloud with sweeps already merged.
Image resize/crop/normalise and voxelisation run here, using the same test
pipeline as tools/test.py, so results match the offline evaluation.

Outputs, in the LiDAR frame:
  BOXES   [N, 9]  x, y, z, dx, dy, dz, yaw, vx, vy   (z = box bottom)
  SCORES  [N]
  LABELS  [N]     index into the config's object_classes
"""

import io
import json
import os

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
from PIL import Image

# Pipeline steps that read files or ground truth; the server gets that data
# from the request instead, or does not need it.
_SKIP_STEPS = {
    "LoadMultiViewImageFromFiles",
    "LoadPointsFromFile",
    "LoadPointsFromMultiSweeps",
    "LoadRadarPointsMultiSweeps",
    "LoadAnnotations3D",
    "LoadBEVSegmentation",
    "ObjectRangeFilter",
    "ObjectNameFilter",
}

_MATRIX_INPUTS = {
    # request tensor name -> pipeline key
    "CAMERA_INTRINSICS": "camera_intrinsics",
    "CAMERA2EGO": "camera2ego",
    "LIDAR2CAMERA": "lidar2camera",
    "LIDAR2IMAGE": "lidar2image",
    "CAMERA2LIDAR": "camera2lidar",
}


class TritonPythonModel:
    def initialize(self, args):
        from mmcv import Config
        from mmcv.runner import load_checkpoint
        from torchpack.utils.config import configs

        from mmdet3d.core.bbox import Box3DMode, LiDARInstance3DBoxes
        from mmdet3d.datasets.pipelines import Compose
        from mmdet3d.models import build_model
        from mmdet3d.utils import recursive_eval

        params = json.loads(args["model_config"]).get("parameters", {})

        def param(name, default):
            # Environment (BEVFUSION_CONFIG, ...) overrides config.pbtxt, so the
            # same model repository can serve either checkpoint.
            value = params.get(name, {}).get("string_value", "")
            return os.environ.get("BEVFUSION_" + name) or value or default

        repo_root = param("REPO_ROOT", "/workspace/bevfusion")
        config_path = os.path.join(repo_root, param("CONFIG", ""))
        checkpoint_path = os.path.join(repo_root, param("CHECKPOINT", ""))
        self.score_threshold = float(param("SCORE_THRESHOLD", "0.0"))

        # torchpack resolves the config's relative "default.yaml" includes from cwd.
        os.chdir(repo_root)
        configs.load(config_path, recursive=True)
        cfg = Config(recursive_eval(configs), filename=config_path)
        # FP16 produces NaN after the LSS view transform on GTX 16xx GPUs.
        cfg.fp16 = None
        cfg.model.pretrained = None
        cfg.model.train_cfg = None

        self.device = torch.device("cuda", int(args["model_instance_device_id"]))
        torch.cuda.set_device(self.device)
        model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        load_checkpoint(model, checkpoint_path, map_location="cpu")
        self.model = model.to(self.device).eval()

        steps = []
        for step in cfg.data.test.pipeline:
            if step["type"] in _SKIP_STEPS:
                continue
            step = dict(step)
            if step["type"] == "Collect3D":
                step["keys"] = ["img", "points"]
            steps.append(step)
        self.pipeline = Compose(steps)
        self.box_type_3d = LiDARInstance3DBoxes
        self.box_mode_3d = Box3DMode.LIDAR
        self.uses_lidar = "lidar" in cfg.model.encoders and cfg.model.encoders.lidar is not None
        self.num_classes = len(cfg.object_classes)

        pb_utils.Logger.log_info(
            f"BEVFusion loaded: config={config_path} checkpoint={checkpoint_path} "
            f"lidar={self.uses_lidar} device={self.device}"
        )

    def _build_sample(self, request):
        from mmdet3d.core.points import LiDARPoints

        def tensor(name):
            t = pb_utils.get_input_tensor_by_name(request, name)
            return None if t is None else t.as_numpy()

        encoded = tensor("IMAGES").reshape(-1)
        images = [Image.open(io.BytesIO(bytes(b))).convert("RGB") for b in encoded]

        results = {
            "img": images,
            "img_shape": images[0].size,
            "ori_shape": images[0].size,
            "pad_shape": images[0].size,
            "scale_factor": 1.0,
            "lidar2ego": tensor("LIDAR2EGO").astype(np.float32).reshape(4, 4),
            "timestamp": 0,
            "box_type_3d": self.box_type_3d,
            "box_mode_3d": self.box_mode_3d,
            "img_fields": [],
            "bbox3d_fields": [],
            "pts_mask_fields": [],
            "pts_seg_fields": [],
            "bbox_fields": [],
            "mask_fields": [],
            "seg_fields": [],
        }
        for name, key in _MATRIX_INPUTS.items():
            mats = tensor(name).astype(np.float32).reshape(-1, 4, 4)
            if len(mats) != len(images):
                raise ValueError(f"{name} has {len(mats)} matrices for {len(images)} images")
            results[key] = list(mats)

        points = tensor("POINTS")
        if points is None or points.size == 0:
            if self.uses_lidar:
                raise ValueError("this model uses LiDAR: send POINTS [N, 5]")
            # Camera-only models never read the points, but the pipeline
            # (GTDepth) and forward() expect them: one dummy point.
            points = np.zeros((1, 5), dtype=np.float32)
        points = points.astype(np.float32).reshape(-1, 5)
        results["points"] = LiDARPoints(points, points_dim=5)
        return results

    @torch.no_grad()
    def _infer(self, results):
        from mmcv.parallel import collate, scatter

        data = self.pipeline(results)
        data = collate([data], samples_per_gpu=1)
        data = scatter(data, [self.device.index])[0]
        out = self.model(return_loss=False, rescale=True, **data)[0]

        boxes = out["boxes_3d"].tensor.cpu().numpy().astype(np.float32)
        scores = out["scores_3d"].cpu().numpy().astype(np.float32)
        labels = out["labels_3d"].cpu().numpy().astype(np.int32)
        keep = scores >= self.score_threshold
        return boxes[keep].reshape(-1, 9), scores[keep], labels[keep]

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                boxes, scores, labels = self._infer(self._build_sample(request))
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[
                            pb_utils.Tensor("BOXES", boxes),
                            pb_utils.Tensor("SCORES", scores),
                            pb_utils.Tensor("LABELS", labels),
                        ]
                    )
                )
            except Exception as exc:  # report per request instead of crashing the model
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[], error=pb_utils.TritonError(f"{type(exc).__name__}: {exc}")
                    )
                )
        return responses

    def finalize(self):
        self.model = None
        torch.cuda.empty_cache()
