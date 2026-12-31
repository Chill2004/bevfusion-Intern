"""Download a small part of the Argoverse 2 Sensor dataset (CC BY-NC-SA 4.0, no login).

    python tools/download_av2.py --out D:/vinfast/av2/raw --train 28 --val 12

Takes one keyframe per second from randomly picked logs: the ring cameras at that
moment and the last five LiDAR sweeps, about 120 MB per log. Run it again to
resume: files that are complete are skipped. Convert with tools/convert_av2.py.
"""
import argparse
import http.client
import json
import random
import re
import subprocess
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://argoverse.s3.amazonaws.com/"
ROOT = "datasets/av2/sensor/"
CAMERAS = ["ring_front_center", "ring_front_right", "ring_front_left", "ring_side_left",
           "ring_side_right", "ring_rear_left", "ring_rear_right"]
STEP, SWEEPS = 10, 5  # LiDAR runs at 10 Hz


def get(url):
    for attempt in range(5):
        try:
            return urllib.request.urlopen(url, timeout=60).read().decode()
        except (OSError, http.client.HTTPException):
            if attempt == 4:
                raise


def listing(prefix, delimiter=""):
    """Files as (key, size), or folders if a delimiter is given."""
    found, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix, "delimiter": delimiter}
        if token:
            query["continuation-token"] = token
        text = get(BUCKET + "?" + urllib.parse.urlencode(query))
        if delimiter:
            found += re.findall(r"<CommonPrefixes><Prefix>(.*?)</Prefix>", text)
        else:
            found += [(k, int(s)) for k, s in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", text)]
        more = re.search(r"<NextContinuationToken>(.*?)</Next", text)
        if not more:
            return found
        token = more[1]


def wanted(log):
    """Files needed from one log, and the timestamps of its keyframes."""
    files = dict(listing(log))
    stamp = {k: int(Path(k).stem) for k in files if "/sensors/" in k}
    lidar = sorted((k for k in stamp if "/lidar/" in k), key=stamp.get)
    keys = range(SWEEPS, len(lidar), STEP)
    need = {k for k in files if k.endswith(".feather") and "/sensors/" not in k}
    for i in keys:
        need.update(lidar[i - SWEEPS + 1:i + 1])
        for cam in CAMERAS:
            images = [k for k in stamp if f"/{cam}/" in k]
            need.add(min(images, key=lambda k: abs(stamp[k] - stamp[lidar[i]])))
    return {k: files[k] for k in need}, [stamp[lidar[i]] for i in keys]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--train", type=int, default=28)
    ap.add_argument("--val", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    logs = []
    for split, n in (("train", args.train), ("val", args.val)):
        logs += random.Random(args.seed).sample(sorted(listing(f"{ROOT}{split}/", "/")), n)
    with ThreadPoolExecutor(16) as pool:
        plans = list(pool.map(wanted, logs))
    files = {k: size for need, _ in plans for k, size in need.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    index = {log[len(ROOT):].strip("/"): keys for log, (_, keys) in zip(logs, plans)}
    (args.out / "keyframes.json").write_text(json.dumps(index, indent=1))
    print(f"{len(logs)} logs, {sum(len(k) for k in index.values())} samples, "
          f"{len(files)} files, {sum(files.values()) / 1e9:.1f} GB", flush=True)

    def target(key):
        return args.out / key[len(ROOT):]

    for _ in range(10):
        missing = [k for k in files if not target(k).exists() or target(k).stat().st_size != files[k]]
        print(f"{len(missing)} files to go", flush=True)
        if not missing:
            return
        for start in range(0, len(missing), 400):
            config = args.out / "curl.txt"
            config.write_text("".join(f'url = "{BUCKET}{k}"\noutput = "{target(k).as_posix()}"\n'
                                      for k in missing[start:start + 400]))
            subprocess.run(["curl", "-s", "-Z", "--parallel-max", "24", "--create-dirs", "--retry", "5",
                            "--retry-all-errors", "-K", str(config)])
            print(f"{start + len(missing[start:start + 400])}/{len(missing)}", flush=True)
            config.unlink()
    raise SystemExit("some files are still missing; run it again")


if __name__ == "__main__":
    main()
