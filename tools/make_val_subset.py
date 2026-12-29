"""Build a nuScenes root holding only the val scenes whose sensor data we have.

The metadata tables are cut down to those scenes but keep the v1.0-trainval
name and format, so the official nuScenes evaluation (split "val") scores
exactly this subset without code changes. Sensor files are hard-linked, so
they take no extra space; --out must be on the same drive as the sources.

Usage:
    python tools/make_val_subset.py --meta D:/vinfast/nuscenes-full \
        --sources D:/vinfast/nuscenes-full data/nuscenes \
        --out D:/vinfast/nuscenes-valext
"""
import argparse
import json
import os
import shutil
from collections import Counter

from nuscenes.utils import splits


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", required=True)
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-mini-train", action="store_true",
                    help="leave out the val scenes that nuScenes-mini uses for "
                         "training; needed to judge models fine-tuned on mini")
    ap.add_argument("--scenes", nargs="+", metavar="scene-NNNN",
                    help="take only these scenes (default: every val scene we "
                         "have); stops if one of them is not complete")
    args = ap.parse_args()
    src = os.path.join(args.meta, "v1.0-trainval")
    dst = os.path.join(args.out, "v1.0-trainval")
    os.makedirs(dst, exist_ok=True)

    def cut(name, keep):
        """Filter a table while parsing, so big ones never fill the RAM."""
        rows = []

        def hook(d):
            if keep(d):
                rows.append(d)

        with open(os.path.join(src, name + ".json")) as f:
            json.load(f, object_hook=hook)
        return rows

    def save(name, rows):
        with open(os.path.join(dst, name + ".json"), "w") as f:
            json.dump(rows, f)
        print(f"{name}: {len(rows)}")

    def find(filename):
        for root in args.sources:
            path = os.path.join(root, filename)
            if os.path.exists(path):
                return path
        return None

    val = set(splits.val)
    if args.exclude_mini_train:
        val -= set(splits.mini_train)
    if args.scenes:
        unknown = set(args.scenes) - val
        if unknown:
            raise SystemExit(f"not usable val scenes: {sorted(unknown)}")
        val = set(args.scenes)
    scenes = cut("scene", lambda d: d["name"] in val)
    scene_tokens = {s["token"] for s in scenes}
    samples = cut("sample", lambda d: d["scene_token"] in scene_tokens)
    scene_of = {s["token"]: s["scene_token"] for s in samples}
    data = cut("sample_data", lambda d: d["sample_token"] in scene_of)

    # A scene counts only if all its camera keyframes and LiDAR files exist.
    links, missing = {}, Counter()
    for d in data:
        name = d["filename"]
        if "/LIDAR_TOP/" in name or name.startswith("samples/CAM_"):
            path = find(name)
            if path:
                links[name] = (path, scene_of[d["sample_token"]])
            else:
                missing[scene_of[d["sample_token"]]] += 1
    if args.scenes and missing:
        raise SystemExit("files missing: " + ", ".join(
            f"{s['name']} {missing[s['token']]}" for s in scenes if missing[s["token"]]))
    scenes = [s for s in scenes if not missing[s["token"]]]
    scene_tokens = {s["token"] for s in scenes}
    samples = [s for s in samples if s["scene_token"] in scene_tokens]
    sample_tokens = {s["token"] for s in samples}
    data = [d for d in data if d["sample_token"] in sample_tokens]
    poses = {d["ego_pose_token"] for d in data}
    anns = cut("sample_annotation", lambda d: d["sample_token"] in sample_tokens)
    instances = {a["instance_token"] for a in anns}

    save("scene", scenes)
    save("sample", samples)
    save("sample_data", data)
    save("sample_annotation", anns)
    save("ego_pose", cut("ego_pose", lambda d: d["token"] in poses))
    save("instance", cut("instance", lambda d: d["token"] in instances))
    for name in ("attribute", "calibrated_sensor", "category", "log", "map",
                 "sensor", "visibility"):
        shutil.copy(os.path.join(src, name + ".json"), dst)
    shutil.copytree(os.path.join(args.meta, "maps"),
                    os.path.join(args.out, "maps"), dirs_exist_ok=True)

    n = 0
    for name, (path, scene) in links.items():
        if scene in scene_tokens:
            target = os.path.join(args.out, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if not os.path.exists(target):
                os.link(path, target)
            n += 1
    print(f"linked {n} files; scenes: {' '.join(s['name'] for s in scenes)}")


if __name__ == "__main__":
    main()
