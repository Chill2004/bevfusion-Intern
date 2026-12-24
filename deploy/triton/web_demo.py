"""Local web demo: pick a nuScenes-mini sample, run it through BEVFusion on
Triton and look at the detections on the 6 cameras and a bird's-eye view.

Runs from the Windows dev venv (same packages as client.py and visualize.py,
no extra dependencies). Start the Triton server first (see README.md), then:

    python deploy/triton/web_demo.py            # http://127.0.0.1:8080

The page only listens on 127.0.0.1 unless --host is given. Triton results are
cached per sample, so moving the score slider redraws without a new request.
"""
import argparse
import json
import os
import pickle
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import tritonclient.http as httpclient

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from client import build_inputs  # noqa: E402
from visualize import CLASSES, COLORS, draw_bev, draw_cameras, to_nusc_box  # noqa: E402

SPLITS = {"val": "nuscenes_infos_val.pkl", "train": "nuscenes_infos_train.pkl"}
MATCH_DIST = 2.0  # metres: a prediction counts as matching a GT box of its class within this centre distance


class Demo:
    def __init__(self, url, model, data_root, scale):
        self.url, self.model, self.data_root, self.scale = url, model, data_root, scale
        self.infos = {}
        for split, name in SPLITS.items():
            path = os.path.join(data_root, name)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    self.infos[split] = pickle.load(f)["infos"]
        if not self.infos:
            raise SystemExit(f"no info files in {data_root}: run tools/create_data.py first")
        self._local = threading.local()
        self.outputs = [httpclient.InferRequestedOutput(n) for n in ("BOXES", "SCORES", "LABELS")]
        self.lock = threading.Lock()  # one request at a time: the GPU runs one anyway
        self.cache = {}

    @property
    def client(self):
        # tritonclient.http runs on gevent: a client only works in the thread
        # that created it, and the HTTP server handles each request in a new thread.
        if not hasattr(self._local, "client"):
            self._local.client = httpclient.InferenceServerClient(
                self.url, network_timeout=300, connection_timeout=10)
        return self._local.client

    # --- API -------------------------------------------------------------
    def status(self):
        try:
            ready = self.client.is_model_ready(self.model)
        except Exception as exc:  # server down
            return {"ready": False, "error": f"{type(exc).__name__}: {exc}", "url": self.url}
        params = {}
        if ready:
            cfg = self.client.get_model_config(self.model)
            params = {k: v.get("string_value", "") for k, v in cfg.get("parameters", {}).items()}
        return {"ready": ready, "url": self.url, "model": self.model,
                "checkpoint": params.get("CHECKPOINT", ""), "tta": params.get("TTA", "none"),
                "splits": {s: len(v) for s, v in self.infos.items()}}

    def samples(self, split):
        out = []
        for i, info in enumerate(self.infos[split]):
            names = self._gt(info)[1]
            out.append({"index": i, "token": info["token"], "gt": len(names),
                        "classes": dict(zip(*map(lambda a: a.tolist(), np.unique(names, return_counts=True))))})
        return out

    def detect(self, split, index, force=False):
        key = (split, index)
        if force or key not in self.cache:
            info = self.infos[split][index]
            with self.lock:
                t0 = time.perf_counter()
                inputs = build_inputs(info, self.data_root, with_points=True)
                t1 = time.perf_counter()
                res = self.client.infer(self.model, inputs, outputs=self.outputs)
                t2 = time.perf_counter()
            self.cache[key] = dict(boxes=res.as_numpy("BOXES"), scores=res.as_numpy("SCORES"),
                                   labels=res.as_numpy("LABELS"), read_ms=(t1 - t0) * 1000,
                                   infer_ms=(t2 - t1) * 1000)
        return self.cache[key]

    def report(self, split, index, score):
        info = self.infos[split][index]
        res = self.detect(split, index)
        keep = res["scores"] >= score
        boxes, scores, labels = res["boxes"][keep], res["scores"][keep], res["labels"][keep]
        gt_boxes, gt_names = self._gt(info)
        gt_labels = np.array([CLASSES.index(n) for n in gt_names], dtype=np.int64)
        matched = self._match(boxes, scores, labels, gt_boxes, gt_labels)

        dets = []
        for b, s, l, m in sorted(zip(boxes, scores, labels, matched), key=lambda r: -r[1]):
            dets.append({"cls": CLASSES[l], "score": round(float(s), 3),
                         "x": round(float(b[0]), 1), "y": round(float(b[1]), 1),
                         "dist": round(float(np.hypot(b[0], b[1])), 1),
                         "size": [round(float(v), 1) for v in b[3:6]],
                         "speed": round(float(np.hypot(b[7], b[8])), 1), "match": bool(m)})
        per_class = []
        for c, name in enumerate(CLASSES):
            n_gt, n_pred = int((gt_labels == c).sum()), int((labels == c).sum())
            if n_gt or n_pred:
                per_class.append({"cls": name, "gt": n_gt, "pred": n_pred,
                                  "match": int(sum(m for m, l in zip(matched, labels) if l == c))})
        return {"split": split, "index": index, "token": info["token"], "score": score,
                "infer_ms": round(res["infer_ms"]), "read_ms": round(res["read_ms"]),
                "n_boxes": int(len(res["scores"])), "detections": dets, "per_class": per_class,
                "colors": {n: "#%02x%02x%02x" % c[::-1] for n, c in zip(CLASSES, COLORS)}}

    def render(self, split, index, score, view):
        info = self.infos[split][index]
        res = self.detect(split, index)
        keep = res["scores"] >= score
        dets = [(to_nusc_box(b), int(l)) for b, l in zip(res["boxes"][keep], res["labels"][keep])]
        gt_boxes, gt_names = self._gt(info)
        gts = [(to_nusc_box(b), CLASSES.index(n)) for b, n in zip(gt_boxes, gt_names)]
        if view == "bev":
            img = draw_bev(info, self.data_root, dets, gts, 720)
        else:
            img = draw_cameras(info, self.data_root, dets, gts, self.scale)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes()

    # --- helpers ---------------------------------------------------------
    @staticmethod
    def _gt(info):
        mask = np.isin(info["gt_names"], CLASSES)
        if "valid_flag" in info:
            mask &= info["valid_flag"]
        return info["gt_boxes"][mask], info["gt_names"][mask]

    @staticmethod
    def _match(boxes, scores, labels, gt_boxes, gt_labels):
        """Greedy by score: each GT box matches at most one prediction of its class."""
        matched = np.zeros(len(boxes), bool)
        used = np.zeros(len(gt_boxes), bool)
        for i in np.argsort(-scores):
            cand = np.flatnonzero((gt_labels == labels[i]) & ~used)
            if not len(cand):
                continue
            d = np.hypot(*(gt_boxes[cand, :2] - boxes[i, :2]).T)
            j = int(np.argmin(d))
            if d[j] <= MATCH_DIST:
                matched[i], used[cand[j]] = True, True
        return matched


def make_handler(demo):
    page = os.path.join(HERE, "web", "index.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # one short line per API call
            if self.path.startswith("/api/detect"):
                sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

        def _send(self, body, ctype, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status=HTTPStatus.OK):
            self._send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    with open(page, "rb") as f:
                        return self._send(f.read(), "text/html; charset=utf-8")
                if url.path == "/api/status":
                    return self._json(demo.status())
                split = q.get("split", "val")
                if split not in demo.infos:
                    return self._json({"error": f"unknown split {split}"}, HTTPStatus.BAD_REQUEST)
                if url.path == "/api/samples":
                    return self._json(demo.samples(split))
                index = int(q.get("index", 0))
                if not 0 <= index < len(demo.infos[split]):
                    return self._json({"error": f"index out of range: {index}"}, HTTPStatus.BAD_REQUEST)
                score = float(q.get("score", 0.3))
                if url.path == "/api/detect":
                    if q.get("force") == "1":
                        demo.detect(split, index, force=True)
                    return self._json(demo.report(split, index, score))
                if url.path == "/api/render":
                    return self._send(demo.render(split, index, score, q.get("view", "cams")), "image/jpeg")
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:  # show the error in the page instead of a dropped connection
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="localhost:8000", help="Triton HTTP endpoint")
    parser.add_argument("--model", default="bevfusion")
    parser.add_argument("--data-root", default=os.path.join(REPO, "data", "nuscenes"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--scale", type=float, default=0.4, help="camera image scale in the page")
    args = parser.parse_args()

    demo = Demo(args.url, args.model, args.data_root, args.scale)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(demo))
    print(f"BEVFusion demo on http://{args.host}:{args.port}  (Triton {args.url}, model {args.model})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
