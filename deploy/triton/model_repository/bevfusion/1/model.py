"""Triton Python backend for BEVFusion 3D object detection.

Inputs come from one nuScenes-style sample: six camera images (encoded JPEG/PNG
bytes, in the camera order of the info files), their calibration matrices and,
optionally, a LiDAR point cloud with sweeps already merged.
Image resize/crop/normalise and voxelisation run here, using the same test
pipeline as tools/test.py, so results match the offline evaluation. By default
(IMAGE_PREPROCESS=gpu) the images are decoded in parallel threads and resized,
cropped and normalised on the GPU (gpu_images.py) instead of one by one with
PIL; IMAGE_PREPROCESS=cpu keeps the PIL steps exactly.

Outputs, in the LiDAR frame:
  BOXES   [N, 9]  x, y, z, dx, dy, dz, yaw, vx, vy
          (z is BEVFusion's "bottom" slot, which holds the box centre: see visualize.py)
  SCORES  [N]
  LABELS  [N]     index into the config's object_classes
"""

import io
import json
import os
import sys
import time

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


class _StageTimer:
    """Per-request wall time of named stages, for BEVFUSION_PROFILE=1.

    Every mark synchronises CUDA first, so GPU work is charged to the stage
    that launched it. Synchronising costs a little time, so leave profiling off
    when measuring end-to-end latency.
    """

    # model submodules timed with forward hooks: (attribute path, stage name)
    MODULES = [
        ("encoders.camera.backbone", "cam_backbone"),
        ("encoders.camera.neck", "cam_neck"),
        ("encoders.camera.vtransform", "cam_vtransform"),
        ("encoders.lidar.voxelize", "lidar_voxelize"),
        ("encoders.lidar.backbone", "lidar_backbone"),
        ("fuser", "fuser"),
        ("decoder.backbone", "decoder_backbone"),
        ("decoder.neck", "decoder_neck"),
        ("heads.object", "head"),
    ]

    def __init__(self, device):
        self.device = device
        self.times = {}
        self._open = {}

    def now(self):
        torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def start(self, name):
        self._open[name] = self.now()

    def stop(self, name):
        self.times[name] = self.times.get(name, 0.0) + self.now() - self._open.pop(name)

    def attach(self, model):
        for path, name in self.MODULES:
            module = model
            for part in path.split("."):  # getattr also reads ModuleDict keys
                module = getattr(module, part, None)
                if module is None:
                    break
            if module is None:  # e.g. no LiDAR encoder / fuser in camera-only
                continue
            module.register_forward_pre_hook(lambda m, i, n=name: self.start(n))
            module.register_forward_hook(lambda m, i, o, n=name: self.stop(n))

    def report(self):
        times, self.times = self.times, {}
        return {k: round(v * 1000, 2) for k, v in times.items()}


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
        # The checkpoint holds every weight: skip downloading Swin-T's ImageNet
        # init (109 MB), so a fresh container starts without internet.
        camera_cfg = (cfg.model.get("encoders") or {}).get("camera")
        if camera_cfg and camera_cfg.get("backbone"):
            camera_cfg.backbone.init_cfg = None

        self.device = torch.device("cuda", int(args["model_instance_device_id"]))
        torch.cuda.set_device(self.device)
        # Without a cap PyTorch keeps more cached memory than a 4 GB GPU has. On WSL the
        # driver then moves some of it to system RAM, without an error but much slower.
        memory_fraction = float(param("MEMORY_FRACTION", "1.0"))
        torch.cuda.set_per_process_memory_fraction(memory_fraction, self.device)
        model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        load_checkpoint(model, checkpoint_path, map_location="cpu")

        # gpu_images.py, trt_camera.py and tta.py sit next to this file.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

        camera_backend = param("CAMERA_BACKEND", "torch")
        if camera_backend not in ("torch", "tensorrt"):
            raise ValueError(f"CAMERA_BACKEND must be torch or tensorrt, not {camera_backend}")
        if not camera_cfg:  # LiDAR-only: no camera encoder to replace
            camera_backend = "none"
        if camera_backend == "tensorrt":  # before the model takes the GPU memory a build needs
            from trt_camera import replace_camera_encoder

            cache = os.path.join(repo_root, param("TRT_CACHE", "work_dirs/trt_cache"))
            replace_camera_encoder(model, cfg.image_size, cache, pb_utils.Logger.log_info)
        self.model = model.to(self.device).eval()

        self.gpu_images = None
        if param("IMAGE_PREPROCESS", "gpu") == "gpu":
            from gpu_images import GpuImagePreprocessor

            by_type = {step["type"]: step for step in cfg.data.test.pipeline}
            self.gpu_images = GpuImagePreprocessor(by_type["ImageAug3D"], by_type["ImageNormalize"], self.device)
            gpu_steps = {"ImageAug3D", "ImageNormalize"}
        else:
            gpu_steps = set()

        steps = []
        for step in cfg.data.test.pipeline:
            if step["type"] in _SKIP_STEPS or step["type"] in gpu_steps:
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

        import tta

        self.tta = tta
        self.tta_passes = tta.parse_passes(param("TTA", "none"))
        self.class_names = list(cfg.object_classes)
        self.camera_cache = None
        if self.tta_passes and camera_cfg:
            camera = self.model.encoders.camera
            self.camera_cache = tta.CameraFeatureCache([camera.backbone, camera.neck])

        self.timer = None
        if os.environ.get("BEVFUSION_PROFILE") == "1":
            self.timer = _StageTimer(self.device)
            self.timer.attach(self.model)

        pb_utils.Logger.log_info(
            f"BEVFusion loaded: config={config_path} checkpoint={checkpoint_path} "
            f"lidar={self.uses_lidar} device={self.device} "
            f"image_preprocess={'gpu' if self.gpu_images else 'cpu'} camera_backend={camera_backend} "
            f"memory_fraction={memory_fraction} "
            f"tta={','.join(self.tta_passes) or 'none'}"
        )

    def _build_sample(self, request):
        from mmdet3d.core.points import LiDARPoints

        def tensor(name):
            t = pb_utils.get_input_tensor_by_name(request, name)
            return None if t is None else t.as_numpy()

        encoded = tensor("IMAGES").reshape(-1)
        timer = self.timer
        if timer:
            timer.start("decode_jpeg")
        if self.gpu_images:
            images = self.gpu_images.decode(encoded)
            size = (images[0].shape[-1], images[0].shape[-2])  # (W, H), like PIL's .size
        else:
            images = [Image.open(io.BytesIO(bytes(b))).convert("RGB") for b in encoded]
            size = images[0].size
        if timer:
            timer.stop("decode_jpeg")

        results = {
            "img": images,
            "img_shape": size,
            "ori_shape": size,
            "pad_shape": size,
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

        if self.gpu_images:  # replaces the ImageAug3D and ImageNormalize steps
            if timer:
                timer.start("image_resize_normalize")
            results["img"], results["img_aug_matrix"] = self.gpu_images.transform(images)
            results["img_norm_cfg"] = dict(mean=self.gpu_images.mean.flatten().tolist(),
                                           std=self.gpu_images.std.flatten().tolist())
            if timer:
                timer.stop("image_resize_normalize")
        return results

    @torch.no_grad()
    def _infer(self, results):
        from mmcv.parallel import collate, scatter

        timer = self.timer
        if timer is None:
            data = self.pipeline(results)
        else:  # time each pipeline step separately
            data = results
            for step in self.pipeline.transforms:
                name = "pipe_" + type(step).__name__
                t0 = time.perf_counter()
                data = step(data)
                timer.times[name] = time.perf_counter() - t0

        if timer:
            timer.start("collate_scatter")
        data = collate([data], samples_per_gpu=1)
        data = scatter(data, [self.device.index])[0]
        if timer:
            timer.stop("collate_scatter")
            timer.start("model_total")
        if not self.tta_passes:
            boxes, scores, labels = self._run(data)
        else:
            if self.camera_cache:
                self.camera_cache.start_request()
            passes = []
            for i, name in enumerate(self.tta_passes):
                passes.append(self._run(self.tta.flip_inputs(data, name), name))
                if self.camera_cache and i == 0:
                    self.camera_cache.reuse_from_now()
            if timer:
                timer.start("tta_merge")
            boxes, scores, labels = self.tta.merge(passes, self.class_names)
            if timer:
                timer.stop("tta_merge")
        if timer:
            timer.stop("model_total")

        keep = scores >= self.score_threshold
        return boxes[keep].reshape(-1, 9), scores[keep], labels[keep]

    def _run(self, data, tta_pass=None):
        out = self.model(return_loss=False, rescale=True, **data)[0]
        boxes = out["boxes_3d"]
        if tta_pass is not None:
            boxes = self.tta.unflip_boxes(boxes, tta_pass)
        return (
            boxes.tensor.cpu().numpy().astype(np.float32),
            out["scores_3d"].cpu().numpy().astype(np.float32),
            out["labels_3d"].cpu().numpy().astype(np.int32),
        )

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                t0 = time.perf_counter()
                boxes, scores, labels = self._infer(self._build_sample(request))
                if self.timer:
                    stages = self.timer.report()
                    stages["execute_total"] = round((time.perf_counter() - t0) * 1000, 2)
                    pb_utils.Logger.log_info("PROFILE " + json.dumps(stages))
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
