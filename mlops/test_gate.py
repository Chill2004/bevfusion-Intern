import copy
import json
from pathlib import Path

import gate
import numpy as np
import pytest

LIMITS = json.loads((Path(__file__).parent / "gate.json").read_text())
BASE = {"dataset": "mini-81-abc", "map": 0.58, "nds": 0.58, "latency_ms": 800.0,
        "ap": {c: 0.8 for c in gate.CLASSES}, "objects": {c: 1000 for c in gate.CLASSES}}


def verdict(**change):
    new = copy.deepcopy(BASE)
    for key, value in change.items():
        if isinstance(value, dict):
            new[key].update(value)
        else:
            new[key] = value
    return gate.passed(gate.check(new, BASE, LIMITS))


@pytest.mark.parametrize("change, expected", [
    ({}, True),
    ({"map": 0.60}, True),
    ({"map": 0.572}, True),                                   # within the limit
    ({"map": 0.565}, False),
    ({"nds": 0.565}, False),
    ({"map": float("nan")}, False),
    ({"nds": float("nan")}, False),
    ({"ap": {"bus": 0.7}}, False),                            # one class collapses
    ({"ap": {"bus": float("nan")}}, False),
    ({"ap": {"bus": 0.7}, "objects": {"bus": 41}}, True),     # too few to judge
    ({"ap": {"car": 0.78}}, False),                           # stable class: tight limit
    ({"ap": {"trailer": 0.76}}, True),                        # noisy class: loose limit
    ({"latency_ms": 1000.0}, True),
    ({"latency_ms": 1100.0}, False),
    ({"dataset": "valext-1169-def", "map": 0.9}, False),      # not comparable
])
def test_rules(change, expected):
    assert verdict(**change) is expected


@pytest.mark.parametrize("rain, expected", [(0.70, True), (0.69, True), (0.66, False), (float("nan"), False)])
def test_scenarios(rain, expected):
    old = {**BASE, "scenarios": {"rain": {"map": 0.70}}}
    new = {**BASE, "scenarios": {"rain": {"map": rain}, "new scenario": {"map": 0.1}}}
    assert gate.passed(gate.check(new, old, LIMITS)) is expected
    assert gate.passed(gate.check(new, BASE, LIMITS))  # production has no scenario scores yet


def test_first_version():
    assert gate.passed(gate.check(BASE, None, LIMITS))
    assert not gate.passed(gate.check({**BASE, "map": 0.0}, None, LIMITS))
    assert not gate.passed(gate.check({**BASE, "map": float("nan")}, None, LIMITS))


def test_smoke_agreement():
    a = {"boxes": np.array([[0, 0, 0], [10, 0, 0.0]]), "scores": np.array([0.9, 0.8]),
         "labels": np.array([0, 1])}
    jitter = {**a, "boxes": a["boxes"] + 0.01, "scores": a["scores"] - 0.01}
    wrong = {**a, "labels": np.array([1, 0])}
    assert gate.smoke_agreement([a], [jitter]) == 1
    assert gate.smoke_agreement([a], [wrong]) == 0
    empty = {"boxes": np.zeros((0, 3)), "scores": np.zeros(0), "labels": np.zeros(0)}
    assert gate.smoke_agreement([a], [empty]) == 0
    assert gate.smoke_agreement([empty], [a]) == 0  # nothing confident proves nothing


@pytest.mark.parametrize("new, expected", [
    (0.70, True), (0.62, True), (0.55, False), (0.0, False), (float("nan"), False)])
def test_screen(new, expected):
    assert gate.screen(new, 0.66, LIMITS["max_screen_map_drop"])["passed"] is expected
