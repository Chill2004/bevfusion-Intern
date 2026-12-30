"""Scenario tests: score a model per driving condition and with simulated sensor faults.

The evaluation set is replayed, so this is open loop: the car does not react to
what the model sees. Slices reuse the boxes of the full evaluation. Faults change
the inputs of a few samples and need a server:

    python mlops/scenarios.py slices --pred predictions.pkl
    python mlops/scenarios.py faults --out work_dirs/scenarios    # server on port 8000

mAP here comes from quick_ap.py, over the classes with enough objects in the
slice. Compare models with it; do not report it as the nuScenes score.
"""
import argparse
import io
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "deploy" / "triton")]

from gate import CLASSES  # noqa: E402
from quick_ap import average_precision, match_sample  # noqa: E402

# All rainy scenes of the evaluation set come from this recording. It has no night scenes.
RAIN = ("n008-2018-09-18-14-35-12",)
NEAR = 20  # metres
SLICES = {  # name: (which samples, nearest, farthest)
    "rain": (lambda name: name.startswith(RAIN), 0, np.inf),
    "dry": (lambda name: not name.startswith(RAIN), 0, np.inf),
    "singapore": (lambda name: name.startswith("n015"), 0, np.inf),  # drives on the left
    "near": (lambda name: True, 0, NEAR),
    "far": (lambda name: True, NEAR, np.inf),
}
MIN_OBJECTS = 200  # as min_class_objects in gate.json
FAULT_EVERY = 15  # send every 15th sample, 100 of 1491
FAULT_MIN_OBJECTS = 100


def mean_ap(infos, preds, min_objects, near=0, far=np.inf):
    """mAP over the classes with at least min_objects objects, and those classes."""
    samples = [match_sample(i, preds[i["token"]], near, far) for i in infos]
    aps = {}
    for c, name in enumerate(CLASSES):
        n = sum(s[c][0] for s in samples)
        if n >= max(1, min_objects):
            aps[name] = average_precision(n, np.concatenate([s[c][1] for s in samples]),
                                          np.concatenate([s[c][2] for s in samples], axis=1))
    return (float(np.mean(list(aps.values()))) if aps else float("nan")), aps


def score_slices(infos, preds, min_objects=MIN_OBJECTS):
    out = {}
    for name, (wanted, near, far) in SLICES.items():
        picked = [i for i in infos if wanted(Path(i["lidar_path"].replace("\\", "/")).name)]
        value, aps = mean_ap(picked, preds, min_objects, near, far)
        out[name] = {"map": value, "samples": len(picked), "ap": aps}
    return out


# --- Sensor faults -----------------------------------------------------------

class Fault:
    """No fault. Subclasses change one of the inputs built by client.build_inputs."""

    def info(self, info):
        return info

    def images(self, images):  # encoded, in the order of info["cams"], front camera first
        return images

    def points(self, points):  # x right, y forward, z up, intensity, time lag
        return points


def redraw(data, change):
    from PIL import Image

    buffer = io.BytesIO()
    change(Image.open(io.BytesIO(data)).convert("RGB")).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def black(image):
    return image.point(lambda v: 0)


class CamerasLost(Fault):
    def __init__(self, cameras):
        self.cameras = cameras

    def images(self, images):
        return [redraw(x, black) if i in self.cameras else x for i, x in enumerate(images)]


class Blur(Fault):  # dirt or water on the lenses
    def images(self, images):
        from PIL import ImageFilter

        return [redraw(x, lambda im: im.filter(ImageFilter.GaussianBlur(8))) for x in images]


class Dark(Fault):  # underexposed images; not the same as a real night
    def images(self, images):
        return [redraw(x, lambda im: im.point(lambda v: v * 0.15)) for x in images]


class CameraTurned(Fault):
    """The cameras point 2 degrees away from where the calibration says."""

    def info(self, info):
        a = np.deg2rad(2)
        turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        cams = {k: {**c, "sensor2lidar_rotation": c["sensor2lidar_rotation"] @ turn}
                for k, c in info["cams"].items()}
        return {**info, "cams": cams}


class LidarThin(Fault):
    def points(self, points):
        return points[np.random.default_rng(0).random(len(points)) < 0.25]


class LidarOneScan(Fault):  # the nine earlier scans are missing
    def points(self, points):
        return points[points[:, 4] == 0]


class LidarFrontBlocked(Fault):  # 60 degrees in front of the car
    def points(self, points):
        return points[np.abs(np.arctan2(points[:, 0], points[:, 1])) > np.deg2rad(30)]


FAULTS = {
    "none": Fault(),
    "front camera lost": CamerasLost({0}),
    "all cameras lost": CamerasLost(set(range(6))),
    "blurred cameras": Blur(),
    "dark cameras": Dark(),
    "cameras turned 2 deg": CameraTurned(),
    "lidar 25% of points": LidarThin(),
    "lidar one scan": LidarOneScan(),
    "lidar front blocked": LidarFrontBlocked(),
}


def run_faults(infos, data_root, url, names=None, model="bevfusion"):
    """Send every FAULT_EVERY-th sample with each fault. Returns {fault: {token: boxes}}."""
    import tritonclient.http as http
    from client import build_inputs

    client = http.InferenceServerClient(url, network_timeout=300, connection_timeout=60)
    picked = infos[::FAULT_EVERY]
    out = {}
    with ThreadPoolExecutor(3) as pool:  # prepares inputs while the GPU works
        for name in names or FAULTS:
            start, saved, ahead = time.time(), {}, []
            todo = iter(picked)
            while True:
                while len(ahead) < 4 and (info := next(todo, None)) is not None:
                    ahead.append((info, pool.submit(build_inputs, info, data_root, True, FAULTS[name])))
                if not ahead:
                    break
                info, inputs = ahead.pop(0)
                res = client.infer(model, inputs.result())
                saved[info["token"]] = {k.lower(): res.as_numpy(k) for k in ("BOXES", "SCORES", "LABELS")}
            out[name] = saved
            print(f"{name}: {len(saved)} samples in {time.time() - start:.0f} s", flush=True)
    return out


def score_faults(infos, preds):
    picked = infos[::FAULT_EVERY]
    out = {}
    for name, saved in preds.items():
        value, aps = mean_ap(picked, saved, FAULT_MIN_OBJECTS)
        out[name] = {"map": value, "samples": len(picked), "ap": aps}
    return out


def show(scores):
    for name, s in scores.items():
        print(f"{name:<22}{s['map']:7.4f}  {s['samples']:>5} samples  "
              + "  ".join(f"{k} {v:.3f}" for k, v in s["ap"].items()))


def main():
    from pipeline import DATASETS, load_infos

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("slices", help="score saved boxes per condition")
    p.add_argument("--pred", required=True)
    p.set_defaults(what="slices")
    p = sub.add_parser("faults", help="send samples with simulated sensor faults")
    p.add_argument("--url", default="localhost:8000")
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="+", choices=FAULTS)
    p.set_defaults(what="faults")
    args = parser.parse_args()

    root = DATASETS["valext"]
    infos = load_infos(root)
    if args.what == "slices":
        with open(args.pred, "rb") as f:
            show(score_slices(infos, pickle.load(f)))
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preds = run_faults(infos, root, args.url, args.only)
    with open(out / "faults.pkl", "wb") as f:
        pickle.dump(preds, f)
    scores = score_faults(infos, preds)
    (out / "faults.json").write_text(json.dumps(scores, indent=1))
    show(scores)


if __name__ == "__main__":
    main()
