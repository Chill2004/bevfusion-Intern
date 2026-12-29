"""Run the camera backbone and neck (Swin-T + FPN) with TensorRT.

An engine holds the weights it was built from, and only runs on the GPU model
and TensorRT version it was built for. The file name is therefore a hash of all
of these: a new checkpoint never meets an old engine, it gets its own, built
once at start-up (about a minute) and kept in the cache folder.
"""
import hashlib
import io
import os
import time

import tensorrt_bindings
import tensorrt_bindings.tensorrt as trt
import torch

FORMAT = 1  # raise this when the exported graph or the build options change


class CameraEncoder(torch.nn.Module):
    """Backbone and neck, as BEVFusion.extract_camera_features calls them."""

    def __init__(self, camera):
        super().__init__()
        self.backbone, self.neck = camera["backbone"], camera["neck"]

    def forward(self, images):
        x = self.neck(self.backbone(images))
        return x if isinstance(x, torch.Tensor) else x[0]


class EngineModule(torch.nn.Module):
    """A TensorRT engine that behaves like the CameraEncoder it was built from."""

    def __init__(self, blob):
        super().__init__()
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(blob)
        # The scratch memory (469 MB) is borrowed from PyTorch for each call. If TensorRT
        # kept its own, 4 GB would no longer be enough and the steps after this one slow down.
        self.context = self.engine.create_execution_context_without_device_memory()
        self.scratch_size = self.engine.device_memory_size
        self.in_shape = tuple(self.engine.get_tensor_shape("images"))
        self.out_shape = tuple(self.engine.get_tensor_shape("features"))

    def forward(self, images):
        if tuple(images.shape) != self.in_shape or images.dtype != torch.float32:
            raise ValueError(f"the engine takes float32 {self.in_shape}, got {images.dtype} {tuple(images.shape)}")
        images = images.contiguous()
        features = torch.empty(self.out_shape, device=images.device)
        # Safe to give back on return: PyTorch reuses it on the same stream, so after this work.
        scratch = torch.empty(self.scratch_size, dtype=torch.uint8, device=images.device)
        self.context.device_memory = scratch.data_ptr()
        self.context.set_tensor_address("images", images.data_ptr())
        self.context.set_tensor_address("features", features.data_ptr())
        # PyTorch's own stream: the work is ordered with the operations around it.
        if not self.context.execute_async_v3(torch.cuda.current_stream(images.device).cuda_stream):
            raise RuntimeError("TensorRT could not run the camera engine")
        return features


def engine_key(encoder, shape):
    """Changes with the weights, the input shape, the GPU and the TensorRT version."""
    h = hashlib.sha256(repr((FORMAT, shape, torch.cuda.get_device_name(), tensorrt_bindings.__version__)).encode())
    for name, value in encoder.state_dict().items():
        h.update(name.encode())
        h.update(value.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def build_engine(encoder, shape):
    """Export the encoder to ONNX and compile it in FP32.

    FP16 gains 2% on a GTX 1650 Ti and takes 8 times as long to build.
    """
    import onnx
    from onnxsim import simplify

    buffer = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(encoder, torch.zeros(shape), buffer, opset_version=17,
                          input_names=["images"], output_names=["features"])
    graph, ok = simplify(onnx.load_from_string(buffer.getvalue()))
    if not ok:
        raise RuntimeError("onnxsim could not verify the simplified camera graph")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(graph.SerializeToString()):
        errors = [str(parser.get_error(i)) for i in range(parser.get_num_errors())]
        raise RuntimeError("TensorRT cannot read the camera graph: " + "; ".join(errors))
    blob = builder.build_serialized_network(network, builder.create_builder_config())
    if blob is None:
        raise RuntimeError("TensorRT could not build the camera engine")
    return bytes(blob)


def replace_camera_encoder(model, image_size, cache_dir, log=print):
    """Swap the backbone and neck of a model that is still on the CPU for an engine."""
    camera = model.encoders["camera"]
    encoder = CameraEncoder(camera).eval()
    shape = (6, 3, *image_size)
    path = os.path.join(cache_dir, f"camera-{engine_key(encoder, shape)}.engine")
    if not os.path.exists(path):
        log(f"building a TensorRT camera engine for these weights: {path}")
        start = time.time()
        blob = build_engine(encoder, shape)
        os.makedirs(cache_dir, exist_ok=True)
        with open(f"{path}.{os.getpid()}", "wb") as f:
            f.write(blob)
        os.replace(f"{path}.{os.getpid()}", path)  # never leave half a file under the final name
        log(f"camera engine built in {time.time() - start:.0f} s")
    with open(path, "rb") as f:
        camera["backbone"] = EngineModule(f.read())
    camera["neck"] = torch.nn.Identity()  # the engine includes the neck
