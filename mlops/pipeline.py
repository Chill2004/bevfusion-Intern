"""Fine-tune -> evaluate -> gate -> register -> deploy a BEVFusion model on Triton.

    python mlops/pipeline.py train          # fine-tune production, put the result in the inbox
    python mlops/pipeline.py run --checkpoint pretrained/bevfusion-det.pth
    python mlops/pipeline.py watch          # run for every checkpoint put in the inbox
    python mlops/pipeline.py status
    python mlops/pipeline.py deploy --version 2
    python mlops/pipeline.py rollback

`run` serves the candidate on Triton, scores it with the nuScenes evaluation,
compares it with the model in production (gate.json), stores it in the MLflow
registry and, only if it passed, deploys it. Rejected models are registered
too, tagged gate=failed, so there is a record of why.

The GPU holds one model at a time, so production is down while a model is
trained or evaluated. It is started again afterwards, also when a step fails. A few scenes
are predicted first; a candidate far below production there is dropped early.

Runs from .venv-mlops (requirements-mlops.txt) and drives Docker. The registry
lives in ../mlflow next to the repo; set BEVFUSION_MLFLOW_DIR to move it.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "mlops"), str(REPO / "deploy" / "triton")]

import gate  # noqa: E402

REGISTRY = Path(os.environ.get("BEVFUSION_MLFLOW_DIR", REPO.parent / "mlflow")).resolve()
MODEL = "bevfusion"
TRITON_IMAGE = "bevfusion-triton:24.05-sm75"
EVAL_IMAGE = "bevfusion:py310-sm75"
PROD, PREV, CANDIDATE = "bevfusion-triton", "bevfusion-triton-prev", "bevfusion-candidate"
TRAINER = "bevfusion-train"
FUSION = "configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml"
DATASETS = {
    "mini": REPO / "data" / "nuscenes",
    # 37 val scenes, all 10 classes, none in the mini train split (mlops/README.md)
    "valext": REPO.parent / "nuscenes-valext-37",
}
INBOX = REPO.parent / "model-inbox"
SCRAPE_TARGET = REPO / "work_dirs" / "monitoring" / "triton.json"
SCREEN_EVERY = 13  # screen a candidate on every 13th scene first
SMOKE_SAMPLES = 5
SMOKE_MIN_AGREEMENT = 0.95


class PipelineError(Exception):
    pass


class ScreenedOut(Exception):
    """The candidate is so much worse that the full evaluation is pointless."""

    def __init__(self, metrics, checks):
        super().__init__("screening failed")
        self.metrics, self.checks = metrics, checks


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def sh(*cmd, check=True):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=REPO)
    if check and p.returncode:
        raise PipelineError(f"{' '.join(map(str, cmd[:3]))} failed:\n{(p.stderr or p.stdout)[-1500:]}")
    return p.stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- Docker ------------------------------------------------------------------

def container_state(name):
    """"running", "exited", ... or None if there is no such container."""
    out = sh("docker", "ps", "-a", "--filter", f"name=^{name}$", "--format", "{{.State}}")
    return out or None


def start_triton(name, checkpoint, config, port, version=""):
    checkpoint = Path(checkpoint).resolve()
    cmd = ["docker", "run", "-d", "--name", name, "--gpus", "all", "--shm-size", "4g",
           "--label", f"bevfusion.version={version}", "-p", f"{port}:8000"]
    if name == PROD:
        cmd += ["-p", "8001:8001", "-p", "8002:8002"]
    cmd += ["-v", f"{REPO.as_posix()}:/workspace/bevfusion",
            "-v", f"{checkpoint.parent.as_posix()}:/checkpoint:ro",
            "-e", f"BEVFUSION_CONFIG={config}",
            "-e", f"BEVFUSION_CHECKPOINT=/checkpoint/{checkpoint.name}", TRITON_IMAGE]
    sh(*cmd)


def wait_ready(name, port, timeout=480):  # a new checkpoint first gets its TensorRT engine built, ~100 s
    url = f"http://localhost:{port}/v2/models/{MODEL}/ready"
    end = time.time() + timeout
    while time.time() < end:
        if container_state(name) != "running":
            break
        with contextlib.suppress(OSError):
            if urllib.request.urlopen(url, timeout=5).status == 200:
                return
        time.sleep(2)
    logs = subprocess.run(["docker", "logs", "--tail", "400", name], capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    lines = [x for x in (logs.stdout + logs.stderr).splitlines()
             if re.search(r"Error|failed", x)]
    raise PipelineError(f"{name} did not become ready:\n" + "\n".join(lines[-6:]))


def write_scrape_target(version, path=SCRAPE_TARGET):
    """Tell Prometheus which model version is behind Triton's metrics port."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([{"targets": ["host.docker.internal:8002"],
                                "labels": {"instance": PROD, "model_version": str(version)}}]))
    os.replace(tmp, path)


def try_lock(f):
    """Lock an open file without waiting. The system frees it if we are killed."""
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


@contextlib.contextmanager
def gpu_lock(path=REPO / "work_dirs" / "pipeline" / "gpu.lock", interval=5):
    """Wait until no other pipeline command uses the containers, then hold them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        f.seek(0)
        if not try_lock(f):
            log("another pipeline command is using the GPU; waiting for it")
            while not try_lock(f):
                time.sleep(interval)
        yield  # closing the file releases the lock


@contextlib.contextmanager
def production_paused():
    """Free the GPU for another model, then bring production back."""
    with gpu_lock():
        yield from _production_paused()


def _production_paused():
    was_running = container_state(PROD) == "running"
    if was_running:
        log("pausing production to free the GPU")
        sh("docker", "stop", PROD)
    try:
        yield
    finally:
        for name in (CANDIDATE, TRAINER):
            if container_state(name):
                sh("docker", "rm", "-f", name)
        if was_running:
            sh("docker", "start", PROD)
            wait_ready(PROD, 8000)
            log("production is serving again")


# --- Train -------------------------------------------------------------------

def record_of(checkpoint):
    """The training record that `train` writes beside a checkpoint."""
    return Path(checkpoint).with_suffix(".train.json")


def cmd_train(args):
    """Fine-tune a registered model and put the result in the inbox."""
    reg = Registry()
    base = reg.get(args.version) if args.version else reg.alias("champion")
    if not base:
        raise PipelineError("nothing in production yet; pass --version")
    config, source = base.tags["config"], reg.checkpoint(base)
    if is_camera_only(config):
        raise PipelineError("fine-tuning was only set up for the fusion model")
    name = f"finetune-v{base.version}-{datetime.now():%Y%m%d-%H%M%S}"
    out = REPO / "work_dirs" / "train" / name
    out.mkdir(parents=True)
    checkpoint = out / f"{name}.pth"

    cmd = ["docker", "run", "--name", TRAINER, "--gpus", "all", "--shm-size", "4g",
           "-v", f"{REPO.as_posix()}:/workspace/bevfusion", "-v", f"{source.parent.as_posix()}:/base:ro",
           "-e", "PYTHONPATH=/workspace/bevfusion", "-w", "/workspace/bevfusion", EVAL_IMAGE,
           "python", "tools/finetune.py", config, "--load-from", f"/base/{source.name}",
           "--out", checkpoint.relative_to(REPO).as_posix(), "--epochs", args.epochs, "--lr", args.lr]
    if args.iters:
        cmd += ["--iters", args.iters]
    log(f"fine-tuning version {base.version} on the nuScenes-mini train split")
    with production_paused(), open(out / "train.log", "w", encoding="utf-8") as f:
        p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", cwd=REPO)
        for line in p.stdout:
            f.write(line)
            if re.match(r"\d+ samples|step |saved ", line):
                log(line.strip())
        if p.wait():
            raise PipelineError(f"training failed, see {out / 'train.log'}")

    record = json.loads(record_of(checkpoint).read_text())
    record = {"base_version": int(base.version), "base_sha256": base.tags["sha256"], **record}
    record_of(checkpoint).write_text(json.dumps(record, indent=1))
    inbox = Path(args.inbox).resolve()
    inbox.mkdir(parents=True, exist_ok=True)
    # The record goes first and the .pth gets its name last: the watcher never sees half of it.
    shutil.copy(record_of(checkpoint), inbox)
    shutil.copy(checkpoint, inbox / f"{name}.part")
    os.replace(inbox / f"{name}.part", inbox / checkpoint.name)
    log(f"new checkpoint in {inbox}; `watch` takes it from there")
    return 0


# --- Evaluate ----------------------------------------------------------------

def load_infos(data_root):
    path = Path(data_root) / "nuscenes_infos_val.pkl"
    if not path.exists():
        raise PipelineError(f"no info file at {path}")
    with open(path, "rb") as f:
        return pickle.load(f)["infos"]


def dataset_id(name, infos):
    """Name, size and a hash of the sample tokens: equal only for equal samples."""
    digest = hashlib.sha256("".join(sorted(i["token"] for i in infos)).encode()).hexdigest()
    return f"{name}-{len(infos)}-{digest[:8]}"


def quick_only(dataset):
    """mini has no trailer, construction_vehicle or barrier: not enough to deploy on."""
    return dataset.startswith("mini-")


def is_camera_only(config):
    return "/camera/" in config


def screen_split(infos):
    """Split into whole scenes for the screening and the rest."""
    first, rest, scene = [], [], -1
    for info in infos:
        scene += not info["prev_token"]
        (rest if scene % SCREEN_EVERY else first).append(info)
    return first, rest


def screen(infos, candidate, champion, latency, limit):
    """Raise ScreenedOut if the candidate is far below production on these scenes."""
    import numpy as np
    from quick_ap import by_scene, class_aps

    aps = [class_aps(scenes, range(len(scenes)))
           for scenes in (by_scene(infos, candidate), by_scene(infos, champion))]
    new, old = (float(np.nanmean(a)) for a in aps)
    log(f"screening on {len(infos)} samples: mAP {old:.3f} -> {new:.3f}")
    check = gate.screen(new, old, limit)
    if not check["passed"]:
        objects = Counter()
        for info in infos:
            objects.update(info["gt_names"][info["valid_flag"]].tolist())
        raise ScreenedOut({
            "dataset": dataset_id("screen", infos), "map": new, "nds": float("nan"),
            "latency_ms": sorted(latency)[len(latency) // 2],
            "ap": dict(zip(gate.CLASSES, map(float, aps[0]))),
            "objects": {c: objects[c] for c in gate.CLASSES}}, [check])


def has_scenarios(dataset, config):
    """mini is too small to split, and half of the faults need a LiDAR."""
    return dataset == "valext" and not is_camera_only(config)


def write_scenarios(infos, data_root, boxes, url, out):
    """mAP per driving condition and per sensor fault, in out/scenarios.json."""
    import scenarios

    faults = scenarios.run_faults(infos, data_root, url)
    with open(out / "faults.pkl", "wb") as f:
        pickle.dump(faults, f)
    scores = {**scenarios.score_slices(infos, boxes), **scenarios.score_faults(infos, faults)}
    (out / "scenarios.json").write_text(json.dumps(scores, indent=1))
    return scores


def evaluate(checkpoint, config, dataset, out, champion_boxes=None, screen_limit=None):
    """Serve the checkpoint, predict every sample, score it. Returns the metrics.

    With champion_boxes, a few scenes are predicted first, and the candidate is
    dropped (ScreenedOut) if its mAP there is more than screen_limit lower.
    """
    data_root = DATASETS[dataset]
    infos = load_infos(data_root)
    out.mkdir(parents=True, exist_ok=True)
    pred, stats, raw = out / "predictions.pkl", out / "latency.json", out / "nuscenes_metrics.json"

    with production_paused():
        log(f"serving the candidate {Path(checkpoint).name}")
        start_triton(CANDIDATE, checkpoint, config, 8010)
        wait_ready(CANDIDATE, 8010)
        parts = [infos] if champion_boxes is None else screen_split(infos)
        saved, latency = {}, []
        for i, part in enumerate(p for p in parts if p):
            log(f"predicting {len(part)} samples of {dataset}")
            todo = out / "todo.pkl"
            with open(todo, "wb") as f:
                pickle.dump({"infos": part}, f)
            cmd = [sys.executable, "deploy/triton/client.py", "--all", "--url", "localhost:8010",
                   "--data-root", data_root, "--info", todo, "--out", pred, "--stats", stats]
            text = sh(*cmd, *(["--camera-only"] if is_camera_only(config) else []))
            todo.unlink()
            with open(out / "client.log", "a", encoding="utf-8") as f:
                f.write(text + "\n")
            with open(pred, "rb") as f:
                saved.update(pickle.load(f))
            latency += json.loads(stats.read_text())["latency_ms"]
            if champion_boxes is not None and i == 0:
                screen(part, saved, champion_boxes, latency, screen_limit)
        with open(pred, "wb") as f:
            pickle.dump(saved, f)
        stats.write_text(json.dumps({"latency_ms": latency}))
        if has_scenarios(dataset, config):
            log("scenario tests: conditions and simulated sensor faults")
            write_scenarios(infos, data_root, saved, "localhost:8010", out)

    log("scoring with the nuScenes evaluation")
    text = sh("docker", "run", "--rm", "-v", f"{REPO.as_posix()}:/workspace/bevfusion",
              "-v", f"{Path(data_root).resolve().as_posix()}:/workspace/bevfusion/data/nuscenes:ro",
              "-v", f"{out.resolve().as_posix()}:/out",
              "-e", "PYTHONPATH=/workspace/bevfusion", "-w", "/workspace/bevfusion", EVAL_IMAGE,
              "python", "deploy/triton/eval_triton_results.py", config, "/out/predictions.pkl",
              "--json", "/out/nuscenes_metrics.json")
    (out / "eval.log").write_text(text, encoding="utf-8")

    scores = json.loads(raw.read_text())
    latency.sort()
    objects = Counter()
    for info in infos:
        objects.update(info["gt_names"][info["valid_flag"]].tolist())
    metrics = {
        "dataset": dataset_id(dataset, infos),
        "map": scores["object/map"],
        "nds": scores["object/nds"],
        "latency_ms": latency[len(latency) // 2],  # median: ignores the slow first request
        "ap": {c: sum(scores[f"object/{c}_ap_dist_{d}"] for d in ("0.5", "1.0", "2.0", "4.0")) / 4
               for c in gate.CLASSES},
        "objects": {c: objects[c] for c in gate.CLASSES},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    if (out / "scenarios.json").exists():
        metrics["scenarios"] = json.loads((out / "scenarios.json").read_text())
    log(f"mAP {metrics['map']:.4f}  NDS {metrics['nds']:.4f}  median latency {metrics['latency_ms']:.0f} ms")
    return metrics


# --- Registry ----------------------------------------------------------------

class Registry:
    """The MLflow registry: one model, a version per checkpoint + config.

    Alias "champion" is the version in production, "previous" the one before.
    """

    def __init__(self):
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
        from mlflow.exceptions import MlflowException

        REGISTRY.mkdir(parents=True, exist_ok=True)
        self.uri = f"sqlite:///{(REGISTRY / 'mlflow.db').as_posix()}"
        mlflow.set_tracking_uri(self.uri)
        self.error = MlflowException
        self.client = mlflow.MlflowClient()
        exp = self.client.get_experiment_by_name(MODEL)
        self.experiment = exp.experiment_id if exp else self.client.create_experiment(
            MODEL, artifact_location=(REGISTRY / "artifacts").as_uri())
        try:
            self.client.get_registered_model(MODEL)
        except MlflowException:
            self.client.create_registered_model(
                MODEL, description="BEVFusion 3D detection, served on Triton")

    def alias(self, name):
        try:
            return self.client.get_model_version_by_alias(MODEL, name)
        except self.error:
            return None

    def get(self, version):
        try:
            return self.client.get_model_version(MODEL, str(version))
        except self.error:
            raise PipelineError(f"no version {version} in the registry")

    def versions(self):
        found = self.client.search_model_versions(f"name='{MODEL}'")
        return sorted(found, key=lambda v: int(v.version))

    def file(self, version, name):
        from mlflow.utils.file_utils import local_file_uri_to_path

        root = local_file_uri_to_path(self.client.get_run(version.run_id).info.artifact_uri)
        path = Path(root) / name
        if not path.exists():
            raise PipelineError(f"version {version.version}: {path} is missing")
        return path

    def checkpoint(self, version):
        """Path of the stored checkpoint, after checking it is still intact."""
        path = self.file(version, f"model/{version.tags['checkpoint']}")
        if sha256(path) != version.tags["sha256"]:
            raise PipelineError(f"version {version.version}: the stored checkpoint has changed")
        return path

    def metrics(self, version):
        metrics = json.loads(self.file(version, "evaluation/metrics.json").read_text())
        with contextlib.suppress(PipelineError):  # versions from before the scenario tests have none
            metrics["scenarios"] = json.loads(self.file(version, "evaluation/scenarios.json").read_text())
        return metrics

    def baseline(self, champion, dataset):
        """The version that holds the scores of the production weights on a dataset, or None."""
        for v in reversed(self.versions()):
            same = all(v.tags[k] == champion.tags[k] for k in ("sha256", "config"))
            if same and v.tags["dataset"] == dataset:
                return v
        return None

    def register(self, checkpoint, config, metrics, checks, out):
        commit = sh("git", "rev-parse", "HEAD")
        dirty = bool(sh("git", "status", "--porcelain", "--untracked-files=no"))
        ok = gate.passed(checks)
        tags = {
            "gate": "passed" if ok else "failed",
            "dataset": metrics["dataset"], "config": config,
            "checkpoint": Path(checkpoint).name, "sha256": sha256(checkpoint),
            "git_commit": commit + ("-dirty" if dirty else ""),
            "triton_image": sh("docker", "image", "inspect", TRITON_IMAGE, "--format", "{{.Id}}"),
        }
        record = out / "train.json"
        training = json.loads(record.read_text()) if record.exists() else {}
        if "base_version" in training:  # missing if tools/finetune.py was run by hand
            tags["base_version"] = str(training["base_version"])
        run = self.client.create_run(self.experiment, run_name=out.name, tags=tags)
        rid = run.info.run_id
        try:
            for key in ("map", "nds", "latency_ms"):
                if math.isfinite(metrics[key]):  # a screened-out model has no NDS
                    self.client.log_metric(rid, key, metrics[key])
            for name, ap in metrics["ap"].items():
                if metrics["objects"][name] and math.isfinite(ap):  # no objects: no AP
                    self.client.log_metric(rid, f"ap_{name}", ap)
            self.client.log_param(rid, "config", config)
            self.client.log_param(rid, "dataset", metrics["dataset"])
            for key in ("base_version", "steps", "lr", "frozen", "samples"):
                if key in training:
                    self.client.log_param(rid, f"train_{key}", training[key])
            for step, loss in enumerate(training.get("losses", ())):
                if step % 10 == 0:
                    self.client.log_metric(rid, "train_loss", loss, step=step)
            (out / "gate.json").write_text(json.dumps(checks, indent=1))
            for f in sorted(out.iterdir()):
                self.client.log_artifact(rid, str(f), "evaluation")
            self.client.log_artifact(rid, str(checkpoint), "model")
            version = self.client.create_model_version(
                MODEL, source=f"runs:/{rid}/model", run_id=rid, tags=tags)
        except BaseException:
            self.client.set_terminated(rid, "FAILED")
            raise
        self.client.set_terminated(rid)
        return self.get(version.version)


# --- Deploy ------------------------------------------------------------------

def smoke_test(reg, version):
    """Ask the deployed server for a few samples and compare with the evaluation."""
    import tritonclient.http as http
    from client import build_inputs

    name = version.tags["dataset"].split("-")[0]
    infos = load_infos(DATASETS[name])
    with open(reg.file(version, "evaluation/predictions.pkl"), "rb") as f:
        saved = pickle.load(f)
    step = max(1, len(infos) // SMOKE_SAMPLES)
    picked = [i for i in infos[::step] if i["token"] in saved][:SMOKE_SAMPLES]
    client = http.InferenceServerClient("localhost:8000", network_timeout=300, connection_timeout=60)
    served = []
    for info in picked:
        res = client.infer(MODEL, build_inputs(info, DATASETS[name],
                                               not is_camera_only(version.tags["config"])))
        served.append({k.lower(): res.as_numpy(k) for k in ("BOXES", "SCORES", "LABELS")})
    share = gate.smoke_agreement([saved[i["token"]] for i in picked], served)
    if share < SMOKE_MIN_AGREEMENT:
        raise PipelineError(f"smoke test: only {share:.0%} of the evaluated boxes came back")
    log(f"smoke test: {share:.0%} of the evaluated boxes came back on {len(picked)} samples")


def deploy(reg, version, force=False):
    """Swap production to a version; put the old container back if that fails."""
    with gpu_lock():
        _deploy(reg, version, force)


def _deploy(reg, version, force):
    if version.tags.get("retired"):
        raise PipelineError(f"version {version.version} is retired; not deploying")
    if version.tags.get("gate") != "passed" and not force:
        raise PipelineError(f"version {version.version} did not pass the gate; not deploying")
    if version.tags["dataset"].startswith("screen-"):
        raise PipelineError(f"version {version.version} was dropped at the screening and never "
                            "fully evaluated; not deploying")
    current = reg.alias("champion")
    if current and not force and quick_only(version.tags["dataset"]) and not quick_only(current.tags["dataset"]):
        raise PipelineError(f"version {version.version} was only checked on mini, which lacks 3 classes; "
                            "run it on valext before deploying")
    if version.tags["git_commit"].split("-")[0] != sh("git", "rev-parse", "HEAD"):
        log("note: the repo is at a different commit than when this version was evaluated")
    checkpoint = reg.checkpoint(version)

    if container_state(PREV):
        if container_state(PROD):
            raise PipelineError(f"container {PREV} is left from an interrupted deploy; "
                                f"check it and remove either {PREV} or {PROD}")
        log("recovering the container of an interrupted deploy")
        sh("docker", "rename", PREV, PROD)
    old = container_state(PROD)
    log(f"deploying version {version.version}")
    if old:
        sh("docker", "stop", PROD)
        sh("docker", "rename", PROD, PREV)
    try:
        start_triton(PROD, checkpoint, version.tags["config"], 8000, version.version)
        wait_ready(PROD, 8000)
        smoke_test(reg, version)
    except BaseException as e:
        log(f"deploy failed: {e}")
        if container_state(PROD):
            sh("docker", "rm", "-f", PROD)
        if old:
            sh("docker", "rename", PREV, PROD)
            sh("docker", "start", PROD)
            wait_ready(PROD, 8000)
            log("the old model is serving again")
        raise PipelineError(f"version {version.version} was not deployed") from e

    same_model = current and all(current.tags[k] == version.tags[k] for k in ("sha256", "config"))
    if current and not same_model:  # rolling back to the same weights would be pointless
        reg.client.set_registered_model_alias(MODEL, "previous", current.version)
    reg.client.set_registered_model_alias(MODEL, "champion", version.version)
    reg.client.set_model_version_tag(MODEL, version.version, "deployed_at",
                                     datetime.now().isoformat(timespec="seconds"))
    if old:
        sh("docker", "rm", PREV)
    write_scrape_target(version.version)
    log(f"version {version.version} is in production")


# --- Commands ----------------------------------------------------------------

def write_result(out, status, version, metrics, checks):
    """The outcome of a run in one file, for people and for the next job."""
    result = {
        "status": status, "version": int(version.version), "checkpoint": version.tags["checkpoint"],
        "dataset": metrics["dataset"], "map": round(metrics["map"], 4),
        "nds": round(metrics["nds"], 4) if math.isfinite(metrics["nds"]) else None,
        "latency_ms": round(metrics["latency_ms"]),
        "failed_rules": [f"{c['rule']}: {c['detail']}" for c in checks if not c["passed"]],
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    log(f"result: {status}, {out / 'result.json'}")


def cmd_run(args):
    out = REPO / "work_dirs" / "pipeline" / f"{datetime.now():%Y%m%d-%H%M%S}-{Path(args.checkpoint).stem}"
    return run_checkpoint(args, out)


def run_checkpoint(args, out):
    """evaluate -> gate -> register -> deploy. Returns 0 (done) or 2 (rejected)."""
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise PipelineError(f"no checkpoint at {checkpoint}")
    if not (REPO / args.config).is_file():
        raise PipelineError(f"no config at {args.config} (path relative to the repo)")
    reg = Registry()
    champion = reg.alias("champion")
    wanted = dataset_id(args.dataset, load_infos(DATASETS[args.dataset]))
    baseline = reg.baseline(champion, wanted) if champion else None
    if champion and not baseline:
        # Fail before the long evaluation, not after it.
        raise PipelineError(f"the production model was never evaluated on {wanted}; "
                            f"run 'rebaseline --dataset {args.dataset}' first")

    limits = json.loads((REPO / "mlops" / "gate.json").read_text())
    boxes = None
    if baseline and not quick_only(wanted):  # mini is quick enough without a screening
        with open(reg.file(baseline, "evaluation/predictions.pkl"), "rb") as f:
            boxes = pickle.load(f)
    if record_of(checkpoint).exists():  # made by `train`: keep its history in the registry
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(record_of(checkpoint), out / "train.json")
    try:
        metrics = evaluate(checkpoint, args.config, args.dataset, out, boxes, limits["max_screen_map_drop"])
        checks = gate.check(metrics, reg.metrics(baseline) if baseline else None, limits)
    except ScreenedOut as e:
        metrics, checks = e.metrics, e.checks
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    ok = gate.passed(checks)
    log(f"gate against version {champion.version}:" if champion else "gate (first version):")
    for c in checks:
        print(f"    {'pass' if c['passed'] else 'FAIL'}  {c['rule']}: {c['detail']}")
    version = reg.register(checkpoint, args.config, metrics, checks, out)
    log(f"registered as version {version.version}, gate {'passed' if ok else 'FAILED'}")
    if not ok:
        log("not deployed; production is unchanged")
        status = "rejected"
    elif champion and quick_only(wanted) and not quick_only(champion.tags["dataset"]):
        log("quick check only: mini lacks 3 classes. Run it on valext to deploy.")
        status = "passed, not deployed"
    elif args.no_deploy:
        log(f"not deployed (--no-deploy); run: deploy --version {version.version}")
        status = "passed, not deployed"
    else:
        try:
            deploy(reg, version)
            status = "deployed"
        except PipelineError:
            write_result(out, "deploy failed, old model restored", version, metrics, checks)
            raise
    write_result(out, status, version, metrics, checks)
    return 0 if ok else 2


def arrived(inbox):
    """Checkpoints in the inbox that are completely copied (unchanged for 10 s)."""
    now = time.time()
    return sorted((p for p in inbox.glob("*.pth") if now - p.stat().st_mtime > 10 and not is_open(p)),
                  key=lambda p: p.stat().st_mtime)


def is_open(path):
    """On Windows a file that is still being copied cannot be opened for writing."""
    try:
        with open(path, "r+b"):
            return False
    except OSError:
        return True


def cmd_watch(args):
    """Trigger: run the pipeline for every checkpoint that appears in the inbox.

    The checkpoint moves to done/, rejected/ or error/, with a .json beside it.
    """
    inbox = Path(args.inbox).resolve()
    for name in ("done", "rejected", "error"):
        (inbox / name).mkdir(parents=True, exist_ok=True)
    log(f"watching {inbox} for .pth files" + ("" if args.once else "; Ctrl+C to stop"))
    worst = 0
    while True:
        for path in arrived(inbox):
            stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
            out = REPO / "work_dirs" / "pipeline" / f"{stamp}-{path.stem}"
            log(f"new checkpoint: {path.name}")
            args.checkpoint, error = str(path), None
            try:
                code = run_checkpoint(args, out)
            except Exception as e:  # one bad file must not stop the watcher
                code, error = 1, str(e)
                log(f"ERROR: {e}")
            worst = max(worst, code)
            target = inbox / {0: "done", 1: "error", 2: "rejected"}[code] / f"{stamp}-{path.name}"
            record = record_of(path)
            path.rename(target)
            if record.exists():
                record.rename(record_of(target))
            result = out / "result.json"
            text = result.read_text(encoding="utf-8") if result.exists() else "{}"
            record = json.loads(text)
            if error:
                record = {"status": "error", **record, "error": error}
            target.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
            log(f"moved to {target}")
        if args.once:
            return worst
        time.sleep(args.interval)


def cmd_rebaseline(args):
    """Evaluate the production model on another dataset, as a new version."""
    reg = Registry()
    champion = reg.alias("champion")
    if not champion:
        raise PipelineError("nothing in production yet")
    checkpoint, config = reg.checkpoint(champion), champion.tags["config"]
    out = REPO / "work_dirs" / "pipeline" / f"{datetime.now():%Y%m%d-%H%M%S}-rebaseline"
    metrics = evaluate(checkpoint, config, args.dataset, out)
    version = reg.register(checkpoint, config, metrics, gate.check(metrics, None, {}), out)
    deploy(reg, version)
    return 0


def cmd_deploy(args):
    reg = Registry()
    deploy(reg, reg.get(args.version), force=args.force)
    return 0


def cmd_retire(args):
    """Keep the record of a version but never deploy it."""
    reg = Registry()
    for number in args.version:
        version = reg.get(number)
        for name in ("champion", "previous"):
            holder = reg.alias(name)
            if holder and holder.version == version.version:
                if name == "champion":
                    raise PipelineError(f"version {number} is in production")
                reg.client.delete_registered_model_alias(MODEL, name)
        reg.client.set_model_version_tag(MODEL, version.version, "retired", args.reason)
        log(f"version {number} retired: {args.reason}")
    return 0


def cmd_rollback(args):
    reg = Registry()
    previous = reg.alias("previous")
    if not previous:
        raise PipelineError("there is no previous version to go back to")
    deploy(reg, previous, force=True)  # it was in production before
    # deploy() has just made the version we left "previous"; a second rollback must not bring it back.
    reg.client.delete_registered_model_alias(MODEL, "previous")
    return 0


def cmd_scenarios(args):
    """Run the scenario tests on the production server and keep the scores with its version."""
    reg = Registry()
    champion = reg.alias("champion")
    if not champion or serving_version() != str(champion.version):
        raise PipelineError("the server does not run the champion version; see 'status'")
    name = champion.tags["dataset"].split("-")[0]
    if not has_scenarios(name, champion.tags["config"]):
        raise PipelineError("the scenario tests need a LiDAR model evaluated on valext")
    out = REPO / "work_dirs" / "pipeline" / f"{datetime.now():%Y%m%d-%H%M%S}-scenarios"
    out.mkdir(parents=True)
    with open(reg.file(champion, "evaluation/predictions.pkl"), "rb") as f:
        boxes = pickle.load(f)
    with gpu_lock():
        scores = write_scenarios(load_infos(DATASETS[name]), DATASETS[name], boxes, "localhost:8000", out)
    for f in ("scenarios.json", "faults.pkl"):
        reg.client.log_artifact(champion.run_id, str(out / f), "evaluation")
    for name, s in scores.items():
        print(f"    {name:<22}{s['map']:7.4f}")
    log(f"stored with version {champion.version}")
    return 0


def serving_version():
    """The registry version of the production container, or "" if unknown."""
    if not container_state(PROD):
        return ""
    return sh("docker", "inspect", PROD, "--format", '{{index .Config.Labels "bevfusion.version"}}')


def cmd_monitor(args):
    write_scrape_target(serving_version() or "unknown")
    sh("docker", "compose", "-f", REPO / "deploy" / "monitoring" / "docker-compose.yml", "up", "-d")
    log("dashboard: http://localhost:3000   Prometheus: http://localhost:9090")
    return 0


def cmd_status(args):
    reg = Registry()
    alias = {a: str(v.version) for a in ("champion", "previous") for v in [reg.alias(a)] if v}
    print(f"{'ver':>3} {'gate':<7}{'mAP':>7}{'NDS':>7}{'ms':>6}  {'dataset':<24}{'checkpoint':<28}alias")
    for v in reg.versions():
        m = reg.metrics(v)
        names = ", ".join(a for a, n in alias.items() if n == str(v.version))
        if v.tags.get("retired"):
            names = f"retired: {v.tags['retired']}"
        print(f"{v.version:>3} {v.tags['gate']:<7}{m['map']:7.4f}{m['nds']:7.4f}{m['latency_ms']:6.0f}"
              f"  {m['dataset']:<24}{v.tags['checkpoint']:<28}{names}")
    state, serving = container_state(PROD), serving_version()
    print(f"container {PROD}: {state or 'missing'}, version {serving or 'not from the registry'}")
    if serving != alias.get("champion", ""):
        print("warning: the container does not serve the champion version")
    print(f"MLflow UI: mlflow ui --backend-store-uri {reg.uri}")
    return 0


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="evaluate, gate, register and deploy a checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.set_defaults(func=cmd_run)
    t = sub.add_parser("train", help="fine-tune a model on nuScenes-mini and put it in the inbox")
    t.add_argument("--version", help="registered version to start from (default: production)")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--iters", type=int, help="stop after this many steps instead (for a quick test)")
    t.add_argument("--lr", type=float, default=6e-6)
    t.add_argument("--inbox", default=str(INBOX))
    t.set_defaults(func=cmd_train)
    w = sub.add_parser("watch", help="do that for every checkpoint put in the inbox folder")
    w.add_argument("--inbox", default=str(INBOX))
    w.add_argument("--interval", type=float, default=30, help="seconds between two looks")
    w.add_argument("--once", action="store_true", help="handle what is there, then stop")
    w.set_defaults(func=cmd_watch)
    for p in (p, w):
        p.add_argument("--config", default=FUSION)
        p.add_argument("--dataset", choices=DATASETS, default="valext",
                       help="mini is a 3-minute check that never replaces a model judged on valext")
        p.add_argument("--no-deploy", action="store_true")
    p = sub.add_parser("rebaseline", help="re-evaluate production on another dataset")
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.set_defaults(func=cmd_rebaseline)
    p = sub.add_parser("deploy", help="deploy a registered version")
    p.add_argument("--version", required=True)
    p.add_argument("--force", action="store_true", help="deploy even if the gate failed")
    p.set_defaults(func=cmd_deploy)
    p = sub.add_parser("retire", help="keep a version on record but never deploy it")
    p.add_argument("--version", required=True, nargs="+")
    p.add_argument("--reason", required=True)
    p.set_defaults(func=cmd_retire)
    sub.add_parser("rollback", help="go back to the previous version").set_defaults(func=cmd_rollback)
    sub.add_parser("scenarios", help="test production per driving condition and with sensor faults"
                   ).set_defaults(func=cmd_scenarios)
    sub.add_parser("status", help="list versions and what is serving").set_defaults(func=cmd_status)
    sub.add_parser("monitor", help="start Prometheus and Grafana").set_defaults(func=cmd_monitor)
    args = ap.parse_args()
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except PipelineError as e:
        log(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
