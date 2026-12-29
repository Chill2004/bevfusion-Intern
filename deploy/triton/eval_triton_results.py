"""Score boxes returned by Triton (client.py --all --out ...) with the nuScenes
metrics used by tools/test.py, to check that serving matches offline results.

Run inside the BEVFusion image (needs mmdet3d):
    python deploy/triton/eval_triton_results.py <config> result/fusion/triton_val.pkl
"""

import argparse
import json
import pickle

import torch
from mmcv import Config
from torchpack.utils.config import configs

from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.datasets import build_dataset
from mmdet3d.utils import recursive_eval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("results")
    parser.add_argument("--json", help="also write the metrics to this file")
    args = parser.parse_args()

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)

    with open(args.results, "rb") as f:
        by_token = pickle.load(f)

    outputs = []
    for info in dataset.data_infos:
        r = by_token[info["token"]]
        outputs.append(
            dict(
                boxes_3d=LiDARInstance3DBoxes(torch.from_numpy(r["boxes"]), box_dim=9),
                scores_3d=torch.from_numpy(r["scores"]),
                labels_3d=torch.from_numpy(r["labels"]).long(),
            )
        )
    metrics = dataset.evaluate(outputs, metric="bbox")
    print(metrics)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(metrics, f, indent=1)


if __name__ == "__main__":
    main()
