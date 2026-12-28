"""Pick nuScenes val scenes that add objects of the classes nuScenes-mini lacks.

Reads only the trainval metadata (v1.0-trainval_meta, ~0.4 GB), no sensor
data. Prints, per val scene and per file-blob part, how many annotated
objects of each detection class it holds, so the sensor data can be fetched
for a few parts instead of the full 300 GB.

Only val scenes are considered: the pretrained checkpoints were trained on
the train split, so train scenes would give an optimistic score.

The blob part of a scene is not published; we assume part k holds scenes
85*(k-1) .. 85*k-1 in scene.json order ("File blobs of 85 scenes, part k").
This held for part 6;
stream_nuscenes_blob.py checks it for any other part before keeping files.

Usage:
    python tools/select_val_scenes.py --root D:/vinfast/nuscenes-full \
        [--parts 3 7] [--json out.json]
"""
import argparse
import json
import os
from collections import Counter, defaultdict

from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils import splits

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer",
           "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
WEAK = ["trailer", "construction_vehicle", "barrier", "bus", "bicycle",
        "traffic_cone"]
SCENES_PER_PART = 85


def load(root, name):
    with open(os.path.join(root, "v1.0-trainval", name + ".json")) as f:
        return json.load(f)


def count_objects(root):
    scenes = load(root, "scene")
    samples = load(root, "sample")
    cat_of_instance = {}
    cat_name = {c["token"]: c["name"] for c in load(root, "category")}
    for inst in load(root, "instance"):
        cat_of_instance[inst["token"]] = cat_name[inst["category_token"]]

    scene_of_sample = {s["token"]: s["scene_token"] for s in samples}
    counts = defaultdict(Counter)  # scene token -> class -> n
    for ann in load(root, "sample_annotation"):
        if ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:
            continue  # the nuScenes eval drops these
        det = category_to_detection_name(cat_of_instance[ann["instance_token"]])
        if det is not None:
            counts[scene_of_sample[ann["sample_token"]]][det] += 1

    rows = []
    for i, sc in enumerate(scenes):
        rows.append({
            "name": sc["name"],
            "index": i,
            "part": i // SCENES_PER_PART + 1,
            "samples": sc["nbr_samples"],
            "counts": {c: counts[sc["token"]][c] for c in CLASSES},
        })
    return rows


def fmt_counts(counts, classes):
    return " ".join(f"{counts[c]:6d}" for c in classes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True,
                    help="folder holding v1.0-trainval/*.json")
    ap.add_argument("--parts", type=int, nargs="*",
                    help="list the val scenes of these parts")
    ap.add_argument("--json", help="write the per-scene table here")
    args = ap.parse_args()

    rows = count_objects(args.root)
    val = set(splits.val)
    mini_val = set(splits.mini_val)
    val_rows = [r for r in rows if r["name"] in val]

    short = [c[:6] for c in CLASSES]
    print(f"{len(rows)} scenes, {len(val_rows)} val "
          f"({sum(r['samples'] for r in val_rows)} samples)\n")

    print("Mini val (what we evaluate on today):")
    tot = Counter()
    for r in val_rows:
        if r["name"] in mini_val:
            tot.update(r["counts"])
    print("  " + " ".join(f"{s:>6s}" for s in short))
    print("  " + fmt_counts(tot, CLASSES) + "\n")

    print("Val objects per blob part (assumed scene -> part mapping):")
    print(f"  part scenes samples " + " ".join(f"{s:>6s}" for s in short))
    by_part = defaultdict(list)
    for r in val_rows:
        by_part[r["part"]].append(r)
    for p in sorted(by_part):
        tot = Counter()
        for r in by_part[p]:
            tot.update(r["counts"])
        n = sum(r["samples"] for r in by_part[p])
        print(f"  {p:4d} {len(by_part[p]):6d} {n:7d} " + fmt_counts(tot, CLASSES))
    tot = Counter()
    for r in val_rows:
        tot.update(r["counts"])
    print(f"   all {len(val_rows):6d} "
          f"{sum(r['samples'] for r in val_rows):7d} " + fmt_counts(tot, CLASSES))

    if args.parts:
        print(f"\nVal scenes in parts {args.parts}:")
        print("  scene       part samples " + " ".join(f"{s:>6s}" for s in short))
        tot = Counter()
        n = 0
        for r in val_rows:
            if r["part"] in args.parts:
                tot.update(r["counts"])
                n += r["samples"]
                print(f"  {r['name']} {r['part']:4d} {r['samples']:7d} "
                      + fmt_counts(r["counts"], CLASSES))
        print(f"  total            {n:7d} " + fmt_counts(tot, CLASSES))

    if args.json:
        with open(args.json, "w") as f:
            json.dump(val_rows, f, indent=1)


if __name__ == "__main__":
    main()
