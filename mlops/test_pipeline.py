"""Tests of pipeline parts that need no GPU, Docker or MLflow."""
import json
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import pipeline


def test_gpu_lock_makes_the_second_wait(tmp_path):
    lock, order = tmp_path / "gpu.lock", []

    def second():
        with pipeline.gpu_lock(lock, interval=0.05):
            order.append("second")

    with pipeline.gpu_lock(lock):
        t = threading.Thread(target=second)
        t.start()
        time.sleep(0.3)
        order.append("first done")
    t.join(5)
    assert order == ["first done", "second"]


def test_gpu_lock_is_released_after_an_error(tmp_path):
    lock = tmp_path / "gpu.lock"
    try:
        with pipeline.gpu_lock(lock):
            raise ValueError
    except ValueError:
        pass
    with pipeline.gpu_lock(lock, interval=0.05):
        pass


def test_record_beside_checkpoint(tmp_path):
    assert pipeline.record_of(tmp_path / "a.pth").name == "a.train.json"


def test_scrape_target_names_the_version(tmp_path):
    path = tmp_path / "monitoring" / "triton.json"
    pipeline.write_scrape_target(10, path)
    pipeline.write_scrape_target(11, path)
    (group,) = json.loads(path.read_text())
    assert group["labels"]["model_version"] == "11"
    assert [p.name for p in path.parent.iterdir()] == ["triton.json"]


class FakeRegistry:
    """Two passed versions and the aliases, in memory; also stands in for the MLflow client."""

    def __init__(self):
        self.client, self.aliases = self, {}
        self.found = {n: SimpleNamespace(version=n, tags={
            "gate": "passed", "dataset": "valext-1", "git_commit": "abc", "sha256": n, "config": "c"})
            for n in ("1", "2")}

    def alias(self, name):
        return self.found.get(self.aliases.get(name))

    def checkpoint(self, version):
        return "x.pth"

    def set_registered_model_alias(self, model, name, version):
        self.aliases[name] = version

    def delete_registered_model_alias(self, model, name):
        self.aliases.pop(name, None)

    def set_model_version_tag(self, *args):
        pass


def test_second_rollback_does_not_bring_the_bad_model_back(monkeypatch):
    reg = FakeRegistry()
    monkeypatch.setattr(pipeline, "Registry", lambda: reg)
    monkeypatch.setattr(pipeline, "gpu_lock", nullcontext)
    for name in ("sh", "container_state", "start_triton", "wait_ready", "smoke_test", "write_scrape_target"):
        monkeypatch.setattr(pipeline, name, lambda *a, **k: "")
    pipeline.deploy(reg, reg.found["1"])
    pipeline.deploy(reg, reg.found["2"])
    assert reg.aliases == {"champion": "2", "previous": "1"}

    pipeline.cmd_rollback(None)
    assert reg.aliases == {"champion": "1"}
    with pytest.raises(pipeline.PipelineError):
        pipeline.cmd_rollback(None)
    assert reg.aliases == {"champion": "1"}
