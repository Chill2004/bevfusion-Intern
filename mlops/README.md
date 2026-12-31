# Model pipeline: train, evaluate, gate, register, deploy

One command takes a BEVFusion checkpoint to production on Triton, and stops it if it is worse than the model already there.

```bash
python mlops/pipeline.py run --checkpoint pretrained/bevfusion-det.pth
```

| Step | What happens |
| --- | --- |
| Train (optional) | `train` fine-tunes a registered model on nuScenes-mini and puts the result in the inbox. |
| Screen | Triton serves the candidate and predicts 3 of the 37 scenes. If its mAP there is more than 0.1 below production, it is rejected after about 3 minutes instead of 26. |
| Evaluate | Triton serves the candidate, `client.py` predicts every sample, and the nuScenes evaluation scores the boxes. |
| Gate | `gate.py` compares the scores with those of the production model, using the limits in `gate.json`. |
| Register | MLflow stores the checkpoint, metrics, gate report, config, git commit and Triton image as a new version. Rejected models are stored too, tagged `gate=failed`. |
| Deploy | A new container replaces the old one and must return the boxes seen in the evaluation. If it does not, the old container is started again. |

Exit codes: 0 done, 1 error, 2 rejected by the gate. Each run writes `result.json` (status, version, scores, failed rules) to `work_dirs/pipeline/<time>-<name>/`.

## Trigger

```bash
python mlops/pipeline.py watch
```

This runs the pipeline for every `.pth` file put in `../model-inbox` (`--inbox` changes the folder). It looks every 30 seconds, waits until a file is completely copied, and handles files one at a time. The checkpoint then moves to `done/`, `rejected/` or `error/` with the result in a `.json` beside it. `--once` handles what is there and stops; it skips files that changed in the last 10 seconds.

## Training

```bash
python mlops/pipeline.py watch     # in one terminal
python mlops/pipeline.py train     # in another
```

`train` starts from the production model (`--version` picks another), runs [tools/finetune.py](../tools/finetune.py) on the 323 training samples of nuScenes-mini, and puts the new checkpoint in the inbox. `watch` then evaluates it like any other. The settings and losses travel along in a `.train.json` file and end up in MLflow, with the version the model was trained from.

The settings are made for a 4 GB GPU: batch size 1, FP32, Swin backbone and BatchNorm statistics frozen (12.3 M of 39.8 M parameters are trained), peak memory 3.3 GB, about 2 to 3 s per step. Ten LiDAR sweeps are merged, as at inference; the config itself trains on one. The learning rate of 6e-6 is the 2e-4 of the original config, which assumes a batch of 32, scaled to a batch of 1.

Do not expect a better model: the pretrained checkpoint has already seen the full nuScenes training set, which includes these samples. The step shows that the pipeline works from end to end. In the first full run (36 minutes, still with one LiDAR sweep), the fine-tuned model scored mAP 0.645 / NDS 0.690 against 0.658 / 0.702 in production, and the gate rejected it. With ten sweeps it scored 0.635 / 0.684 and was rejected too.

### Another dataset: Argoverse 2

[tools/download_av2.py](../tools/download_av2.py) fetches 40 logs of the Argoverse 2 Sensor dataset (4.9 GB, no login, CC BY-NC-SA 4.0), and [tools/convert_av2.py](../tools/convert_av2.py) writes them in the nuScenes layout; the command for fine-tuning is at the top of that file. The whole camera branch has to stay frozen, or the denser LiDAR data runs out of memory on 4 GB. Two epochs over 448 samples took 28 minutes:

| mAP | Production | Fine-tuned |
| --- | --- | --- |
| Argoverse 2, 192 samples from 12 other logs, 6 classes | 0.627 | 0.679 |
| nuScenes `valext`, 1491 samples | 0.658 | 0.592 |

The model improves on the new data, mostly on trucks (0.380 to 0.656), gets worse on pedestrians (0.838 to 0.788), and forgets part of nuScenes, so the gate rejects it. Bicycles are left out of the Argoverse mAP: Argoverse labels every bicycle in a docking station and nuScenes does not. The Argoverse scores come from the approximate AP in `quick_ap.py`.

## Setup

Build both Docker images first ([deploy/triton/README.md](../deploy/triton/README.md)). Then create the environment:

```bash
py -3.10 -m venv .venv-mlops
.\.venv-mlops\Scripts\python.exe -m pip install -r requirements-mlops.txt
```

Run every command below with the Python of `.venv-mlops`. The registry is created in `../mlflow`, next to the repo. Set `BEVFUSION_MLFLOW_DIR` before the first run to put it elsewhere: MLflow stores absolute paths, so the folder cannot be moved later. Each version takes about 170 MB.

## Commands

```bash
python mlops/pipeline.py status                    # versions, scores, and which one is serving
python mlops/pipeline.py run --checkpoint X.pth --no-deploy
python mlops/pipeline.py deploy --version 3        # refused if version 3 failed the gate
python mlops/pipeline.py rollback                  # back to the previous production model
python mlops/pipeline.py scenarios                 # scenario tests on the server, 8 minutes, no downtime
python mlops/pipeline.py monitor                   # Prometheus + Grafana, http://localhost:3000
python mlops/pipeline.py rebaseline --dataset valext
python mlops/pipeline.py retire --version 2 --reason "test"   # keep the record, never deploy it
mlflow ui --backend-store-uri sqlite:///D:/vinfast/mlflow/mlflow.db   # http://localhost:5000
```

`champion` is the MLflow alias of the version in production, and `previous` is the one before it. A rollback clears `previous`, so running it twice cannot bring back the model you just left; use `deploy --version N` for that.

## Gate

| Limit in `gate.json` | Default | Meaning |
| --- | --- | --- |
| `max_screen_map_drop` | 0.1 | Largest allowed mAP drop on the screening scenes. Equal models differed by up to 0.028 there, so only clearly broken models stop here. |
| `max_map_drop`, `max_nds_drop` | 0.01 | Largest allowed drop. |
| `max_class_ap_drop` | 0.01 to 0.08 | Largest allowed AP drop, set per class. |
| `min_class_objects` | 200 | Classes with fewer objects are not judged on their own, because their AP moves by chance. |
| `max_scenario_map_drop` | 0.02 | Largest allowed mAP drop in each scenario below. Equal models differed by up to 0.014. |
| `max_latency_ratio` | 1.3 | Median request latency against production, as measured when each was evaluated. After a change that makes serving faster or slower, run `rebaseline`. |

### Where the limits come from

`gate_noise.py` measures how far the scores of equally good models drift apart. We compared the production model with the same model fed mirrored input (left-right, front-back and both) and bootstrapped each difference over the 37 scenes of `valext`. The table shows the largest values of the three pairs; the full output is in [bootstrap.txt](../result/fusion/gate-noise/bootstrap.txt).

| Class | Std of the difference | Largest difference seen | Limit |
| --- | --- | --- | --- |
| car | 0.002 | 0.002 | 0.01 |
| pedestrian | 0.003 | 0.004 | 0.01 |
| traffic_cone | 0.010 | 0.011 | 0.03 |
| truck | 0.011 | 0.018 | 0.035 |
| barrier | 0.011 | 0.005 | 0.035 |
| bus | 0.013 | 0.010 | 0.04 |
| motorcycle | 0.013 | 0.011 | 0.04 |
| bicycle | 0.014 | 0.017 | 0.045 |
| trailer | 0.020 | 0.055 | 0.07 |
| construction_vehicle | 0.022 | 0.064 | 0.08 |
| mAP | 0.005 | 0.004 | 0.01 |
| NDS | 0.003 | 0.004 | 0.01 |

- A class limit is about 3 standard deviations, at least 0.01, and above the largest difference seen. Ten classes are tested at once, so tighter limits would often reject a good model by chance.
- The mAP limit is 2 standard deviations and the NDS limit about 3. All three pairs stayed within 0.004, but a good model can occasionally fail on mAP.
- Mirrored input is a stand-in for an equally good model. Retrained models may vary more. How large a drop is acceptable for the product is a separate decision.
- The motorcycle limit used to be 0.15, because the first version of `valext` had only 236 motorcycles in 3 scenes. The 10 scenes added from part 9 raise that to 797 in 13 scenes, and the standard deviation fell from 0.077 to 0.013.
- trailer and construction_vehicle still have the widest limits. No scene was added for them, and mirroring alone moves their AP by about 0.06.

The first version has nothing to compare with, so it only has to produce valid scores.

Scores are compared only when both models were evaluated on exactly the same samples. To change the dataset, run `rebaseline`: it evaluates the production model on the new one.

- `valext` (default): 1491 samples from 37 val scenes, covering all 10 classes, about 26 minutes, 9 of them for the scenario tests. It is the [extended val set](../result/README.md#extended-val) plus the 10 scenes with the most motorcycles in part 9 of nuScenes. It leaves out scene-0553 and scene-0796, which belong to val but are used for training in nuScenes-mini: a model fine-tuned on mini has seen them. The scenes were picked for rare classes, so the scores do not stand for the full val set.
- `mini`: 81 samples, about 3 minutes. A quick check. It has no trailer, construction_vehicle or barrier, so a model judged only on mini cannot replace one judged on `valext`.

To build `valext`, follow the steps in [result/README.md](../result/README.md#extended-val) for part 6, repeat the download for part 9, and cut the set down to the scenes in [valext_scenes.txt](valext_scenes.txt):

```bash
python tools/make_val_subset.py --meta <full> --sources <full> data/nuscenes --exclude-mini-train \
    --scenes $(cat mlops/valext_scenes.txt) --out ../nuscenes-valext-37
```

## Scenario tests

One mAP over all samples hides where a model is weak. An evaluation on `valext` therefore also scores (`scenarios.py`):

- **Conditions**, from the boxes of the full evaluation: rain, dry, Singapore, objects nearer and farther than 20 m.
- **Simulated sensor faults**, on every 15th sample: lost, blurred, dark or turned cameras, and a LiDAR that is thinned out, has only one scan, or is blocked in front.

The scores go to `scenarios.json` beside the metrics of the version. The mAP is the mean over the classes with enough objects in the scenario, so compare it between models, not between conditions. A production version from before these tests has no scores for the gate to compare with; `scenarios` adds them. Camera-only models and `mini` skip the tests.

Version 12, faults on 100 samples, mean AP of car, truck, barrier, pedestrian and traffic_cone:

| Fault | mAP | Change |
| --- | --- | --- |
| none | 0.788 | |
| front camera lost | 0.782 | -0.006 |
| cameras turned 2 deg | 0.761 | -0.027 |
| LiDAR 25% of points | 0.733 | -0.055 |
| LiDAR one scan | 0.731 | -0.057 |
| all cameras lost | 0.717 | -0.071 |
| dark cameras | 0.710 | -0.078 |
| blurred cameras | 0.697 | -0.091 |
| LiDAR front blocked | 0.648 | -0.140 |

This replays recorded data: the car does not react to what the model sees, so it does not replace a simulator. The rain comes from one recording, and there are no night scenes; darkened images are not a real night.

## Limitations

- **Production is down during training, evaluation and deployment.** A 4 GB GPU holds one model, so the pipeline pauses production during training and evaluation and starts it again afterwards. We tried running both at once: production crashed with signal 11 within minutes. With a second GPU the candidate could run beside it.
- **Only the model is versioned, not the serving code.** The container mounts the repo, so it runs the code that is checked out. The commit is recorded with each version, and `deploy` prints a note when it differs.
- **The first start of a new model is slow.** Triton builds a TensorRT engine for its weights, which adds about 100 s to an evaluation. The deployment reuses the engine.
- **One command uses the GPU at a time.** `train`, `run`, `watch` and `deploy` take a lock (`work_dirs/pipeline/gpu.lock`); the next one waits. The lock does not know about other programs on the GPU.

## Tests

```bash
python -m pytest mlops deploy
```

The unit tests cover the gate rules, the smoke-test comparison, the GPU lock, and the parts of the Triton model that run without a GPU. They need no Docker or MLflow. `deploy` also needs torch and Pillow (see [requirements-ci.txt](../requirements-ci.txt)).

GitHub Actions runs them on every pull request, together with flake8, a check of both Dockerfiles, and a check of the [monitoring](../deploy/monitoring/README.md) config ([ci.yml](../.github/workflows/ci.yml)). It does not evaluate or deploy models: that needs the GPU and stays on the serving machine. The repo is public, so do not attach that machine to it as a self-hosted runner: a pull request from anyone could then run code on it.
