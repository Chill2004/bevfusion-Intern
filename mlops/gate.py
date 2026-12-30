"""Decide whether a candidate model may replace the one in production.

Pure functions over the metrics that pipeline.py stores for each model
version, so the rules can be unit-tested without Docker, a GPU or MLflow.
The limits are in gate.json.
"""
import math

CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]


def check(candidate, champion, limits):
    """Return a list of {"rule", "passed", "detail"}. champion may be None."""
    results = []

    def add(rule, passed, detail):
        results.append({"rule": rule, "passed": bool(passed), "detail": detail})

    finite = all(math.isfinite(candidate[k]) for k in ("map", "nds", "latency_ms"))
    add("metrics are finite", finite,
        f"mAP {candidate['map']}, NDS {candidate['nds']}, latency {candidate['latency_ms']} ms")
    if champion is None:
        add("model finds objects", candidate["map"] > 0,
            "no production model to compare with; this becomes the baseline")
        return results

    same = candidate["dataset"] == champion["dataset"]
    add("same evaluation samples", same,
        f"candidate {candidate['dataset']}, production {champion['dataset']}")
    if not same:
        return results  # scores on different samples must not be compared

    # "x >= y - limit" is False for NaN, so NaN never passes.
    for key, label, limit in (("map", "mAP", limits["max_map_drop"]),
                              ("nds", "NDS", limits["max_nds_drop"])):
        new, old = candidate[key], champion[key]
        add(f"{label} drop <= {limit}", new >= old - limit,
            f"{old:.4f} -> {new:.4f} ({new - old:+.4f})")

    for name in CLASSES:
        limit = limits["max_class_ap_drop"][name]
        n = candidate["objects"].get(name, 0)
        if n < limits["min_class_objects"]:
            continue  # too few objects: the AP moves by chance
        new, old = candidate["ap"][name], champion["ap"][name]
        add(f"{name} AP drop <= {limit}", new >= old - limit,
            f"{old:.3f} -> {new:.3f} ({new - old:+.3f}), {n} objects")

    old_scores = champion.get("scenarios", {})
    for name, s in candidate.get("scenarios", {}).items():
        if name not in old_scores:
            continue  # production was evaluated before this scenario existed
        limit = limits["max_scenario_map_drop"]
        new, old = s["map"], old_scores[name]["map"]
        add(f"{name}: mAP drop <= {limit}", new >= old - limit, f"{old:.3f} -> {new:.3f} ({new - old:+.3f})")

    ratio = candidate["latency_ms"] / champion["latency_ms"]
    limit = limits["max_latency_ratio"]
    add(f"latency <= {limit}x", ratio <= limit,
        f"{champion['latency_ms']:.0f} -> {candidate['latency_ms']:.0f} ms ({ratio:.2f}x)")
    return results


def screen(new_map, old_map, limit):
    """Early check on a few scenes: only stops a candidate that is clearly broken."""
    return {"rule": f"screening mAP drop <= {limit}", "passed": bool(new_map >= old_map - limit),
            "detail": f"{old_map:.3f} -> {new_map:.3f} ({new_map - old_map:+.3f})"}


def passed(results):
    return bool(results) and all(r["passed"] for r in results)


def smoke_agreement(expected, served, min_score=0.3, max_dist=0.5, max_score_diff=0.1):
    """Share of confident evaluated boxes that the deployed server also returns.

    Both are lists of {"boxes", "scores", "labels"} for the same samples. A
    wrong checkpoint or config makes this fall far below 1; GPU rounding does not.
    """
    import numpy as np

    hit = total = 0
    for e, s in zip(expected, served):
        for i in np.flatnonzero(e["scores"] >= min_score):
            total += 1
            same = ((s["labels"] == e["labels"][i])
                    & (np.abs(s["scores"] - e["scores"][i]) <= max_score_diff)
                    & (np.linalg.norm(s["boxes"][:, :2] - e["boxes"][i, :2], axis=1) <= max_dist))
            hit += bool(same.any())
    return hit / total if total else 0.0
