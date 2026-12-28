"""Write nuscenes_infos_val.pkl for a root made by tools/make_val_subset.py.

Run inside the BEVFusion image with that root mounted at data/nuscenes.
Unlike tools/create_data.py it needs no train scenes and builds no
ground-truth database.
"""
import mmcv
from nuscenes.nuscenes import NuScenes
from nuscenes.utils import splits

from tools.data_converter.nuscenes_converter import _fill_trainval_infos

ROOT = "./data/nuscenes"


def main():
    nusc = NuScenes("v1.0-trainval", ROOT, verbose=False)
    extra = [s["name"] for s in nusc.scene if s["name"] not in splits.val]
    if extra:
        raise SystemExit(f"{len(extra)} scenes are not in the val split; "
                         "is the make_val_subset.py output mounted?")
    _, infos = _fill_trainval_infos(nusc, set(), {s["token"] for s in nusc.scene})
    mmcv.dump(dict(infos=infos, metadata=dict(version="v1.0-trainval")),
              f"{ROOT}/nuscenes_infos_val.pkl")
    print(f"{len(infos)} val samples")


if __name__ == "__main__":
    main()
