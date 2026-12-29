"""Stream a nuScenes trainval blob and keep only the val-scene files we need.

The ~30 GB archive is never written to disk. Kept files: the six camera
keyframes, and every LIDAR_TOP file (keyframes and sweeps), of val scenes.
Radar, camera sweeps and train scenes are dropped.

The download link is read from a file, because it is signed and temporary. If
the connection drops, the script resumes at the same byte; if the link expires,
put a fresh one in that file while the script is retrying.

Usage:
    python tools/stream_nuscenes_blob.py --root D:/vinfast/nuscenes-full \
        --url-file link.txt --part 6
"""
import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections import Counter

from nuscenes.utils import splits

SCENES_PER_PART = 85
CHECK_FILES = 500  # files used to check which scenes the part holds


class ResumingReader:
    """Sequential reader over HTTP that reconnects with a Range request."""

    def __init__(self, url_file, retries=60, wait=10):
        self.url_file, self.retries, self.wait = url_file, retries, wait
        self.pos, self.total, self.etag, self.resp = 0, None, None, None

    def _open(self):
        with open(self.url_file, encoding="utf-8-sig") as f:
            url = f.read().strip()
        req = urllib.request.Request(url, headers={
            "Range": f"bytes={self.pos}-", "User-Agent": "python-urllib"})
        resp = urllib.request.urlopen(req, timeout=60)
        m = re.match(r"bytes (\d+)-\d+/(\d+)",
                     resp.headers.get("Content-Range", ""))
        if resp.status != 206 or not m or int(m.group(1)) != self.pos:
            raise SystemExit("The server ignored the Range request; the link "
                             "is wrong or cannot be resumed.")
        total, etag = int(m.group(2)), resp.headers.get("ETag")
        if self.total is not None and (total, etag) != (self.total, self.etag):
            raise SystemExit("The link now points to a different file.")
        self.total, self.etag, self.resp = total, etag, resp

    def read(self, size):
        failures = 0
        while self.total is None or self.pos < self.total:
            try:
                if self.resp is None:
                    self._open()
                data = self.resp.read(size)
                if data:
                    self.pos += len(data)
                    return data
                raise ConnectionError("connection closed early")
            except OSError as e:  # URLError, timeouts and resets included
                self.resp = None
                failures += 1
                if failures > self.retries:
                    raise
                # Never print the URL: it carries a signature.
                reason = getattr(e, "code", None) or type(e).__name__
                print(f"  {reason} at byte {self.pos}, retry {failures}",
                      flush=True)
                time.sleep(self.wait)
        return b""


class PieceReader:
    """Sequential reader over an archive downloaded in pieces (p0000, p0001, ...).

    It waits for a piece that is not there yet, so it can run during the download.
    """

    def __init__(self, folder, total):
        self.folder, self.total, self.pos = folder, total, 0
        self.index, self.file = 0, None

    def read(self, size):
        while self.pos < self.total:
            if self.file is None:
                path = os.path.join(self.folder, f"p{self.index:04d}")
                while not os.path.exists(path):
                    time.sleep(5)
                self.file = open(path, "rb")
            data = self.file.read(size)
            if data:
                self.pos += len(data)
                return data
            self.file.close()
            self.file, self.index = None, self.index + 1
        return b""


def index_files(root):
    """Return {filename: scene index} for keyframes and LiDAR, and scenes."""
    meta = os.path.join(root, "v1.0-trainval")

    def load(name, hook=None):
        with open(os.path.join(meta, name + ".json")) as f:
            return json.load(f, object_hook=hook)

    scenes = [s["name"] for s in load("scene")]
    scene_idx = {s["token"]: i for i, s in enumerate(load("scene"))}
    sample_idx = {s["token"]: scene_idx[s["scene_token"]]
                  for s in load("sample")}
    files = {}

    def keep(d):  # returns None, so the 1.3 GB table is never held in memory
        name = d["filename"]
        if "/LIDAR_TOP/" in name or name.startswith("samples/CAM_"):
            files[name] = sample_idx[d["sample_token"]]

    load("sample_data", keep)
    return files, scenes


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url-file")
    src.add_argument("--pieces", help="folder with the archive cut into p0000, p0001, ...")
    ap.add_argument("--total", type=int, help="archive size in bytes, with --pieces")
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--wait", type=float, default=10, help="retry delay, s")
    args = ap.parse_args()
    if args.pieces and not args.total:
        ap.error("--pieces needs --total")

    files, scenes = index_files(args.root)
    val = set(splits.val)
    lo = SCENES_PER_PART * (args.part - 1)
    expected = {i for i in range(lo, min(lo + SCENES_PER_PART, len(scenes)))}
    wanted = {f for f, i in files.items()
              if i in expected and scenes[i] in val}
    print(f"part {args.part}: expecting {len(wanted)} files to keep",
          flush=True)

    reader = (PieceReader(args.pieces, args.total) if args.pieces
              else ResumingReader(args.url_file, wait=args.wait))
    seen = kept = kept_bytes = known = 0
    where = Counter()
    start = last = time.time()
    done = set()
    with tarfile.open(fileobj=reader, mode="r|gz", bufsize=1 << 20) as tar:
        for m in tar:
            tar.members = []  # do not accumulate headers
            if not m.isfile():
                continue
            seen += 1
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name in files and known < CHECK_FILES:
                known += 1
                where[files[name] in expected] += 1
                if known == CHECK_FILES:
                    print(f"check: {where[True]}/{known} files belong to "
                          f"the expected scenes", flush=True)
                    if where[False]:
                        sys.exit("The scene -> part assumption is wrong; "
                                 "stopping.")
            if name in wanted:  # only exact known names are ever written
                path = os.path.join(args.root, name)
                if not (os.path.exists(path)
                        and os.path.getsize(path) == m.size):
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path + ".part", "wb") as out:
                        shutil.copyfileobj(tar.extractfile(m), out, 1 << 20)
                    os.replace(path + ".part", path)
                done.add(name)
                kept += 1
                kept_bytes += m.size
            if time.time() - last > 60:
                last = time.time()
                rate = reader.pos / (last - start)
                eta = (reader.total - reader.pos) / rate / 60
                print(f"{reader.pos / 1e9:.1f}/{reader.total / 1e9:.1f} GB  "
                      f"{rate / 1e6:.1f} MB/s  ETA {eta:.0f} min  kept {kept} "
                      f"files, {kept_bytes / 1e9:.2f} GB", flush=True)

    missing = wanted - done
    print(f"done: read {seen} files, kept {kept} ({kept_bytes / 1e9:.2f} GB), "
          f"missing {len(missing)}")
    if missing:
        sys.exit("Missing, e.g. " + ", ".join(sorted(missing)[:3]))


if __name__ == "__main__":
    main()
