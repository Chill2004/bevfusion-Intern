"""Tests of pipeline parts that need no GPU, Docker or MLflow."""
import threading
import time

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
