# FLUX 3 Action for PhAIL

Code, checkpoint exports and reproduction scripts for the fine-tuned FLUX 3 Action DROID policy submitted by **Team T** (Ruslan Rakhimov and [George Bredis](https://huggingface.co/GeorgeBredis)) to the [Nebius × Positronic Physical AI Competition](https://competition.phail.ai/).

[Write-up](https://huggingface.co/blog/rusrakhimov/top-5-of-142-physical-ai-competition) · [Checkpoints](https://huggingface.co/rusrakhimov/flux3-action-droid-phail) · [Results and replays](#results-and-replays) · [Rebuild the image](#check-submission-43247872e8543197) · [Citation](#citation)

The submitted policy predicts four of the base model's eight future video latents. It keeps their
original positions (1, 3, 5 and 7) and produces 32 robot commands per reply. The
[frame selection code](image/opt_phail_video/video_frames.py) shows how the forward pass preserves
those positions. You can [score the released policy on five practice scenes](#score-the-local-practice-set)
or [recompute the leaderboard comparisons](#recompute-the-ablations) on a CPU.

## Run directly on Linux

[The native launcher](image/run_native.py) extracts the server, inference libraries and encoders from the pinned image and verifies each archive before extracting it. Use x86-64 Linux, CPython 3.12.16, GNU tar, crane, the Hugging Face CLI, a compatible NVIDIA GPU and about 50 GB of free disk for the downloaded weights, compressed layers and extracted runtime. From the repository root, run

```bash
hf download rusrakhimov/flux3-action-droid-phail --include 'ht-6300/*' --local-dir weights &&
  (cd weights/ht-6300 && sed -n 's| ht6300/| |p' ../../image/weights/SHA256SUMS | sha256sum --strict -c -) &&
  python3.12 image/run_native.py --work "$HOME/phail-runtime" --checkpoint "$PWD/weights/ht-6300"
```

The checksum step should print three `OK` lines. Use a fresh `--work` directory if you have run a different checkout.
Once the server is listening on port 8000, run this from a second terminal in the repository.

```bash
python3.12 image/run_native.py --work "$HOME/phail-runtime" --check-request
```

The check prints `PASS: synthetic request returned 32 finite commands`. The documented Linux path passed on H100.
With the same policy files and weights, a separate native RTX PRO 6000 Blackwell run passed as well.
Each run served 96 synthetic requests from 12 clients without a failed session. Median reply time was
0.083 s on H100 and 0.128 s on RTX. These request checks exercise the released policy and API.
The [local practice evaluator](#score-the-local-practice-set) additionally scores simulator rollouts.

### Check repeated client reconnections

A server can pass one short load test and still retain connections. To test reconnections,
keep the H100 server warm and repeat the [load client](eval/load_test/measure_flux_load.py)
with 12 fresh WebSockets and eight requests each. After each wave, check for remaining
established sockets on the policy port. In 26 consecutive synthetic waves, all 2,496
requests completed across 312 sessions and no connections remained between waves.

Run the client from a Positronic environment. It keeps one instruction per connection in
this example, with about 2.13 seconds between replies and the next request.

```bash
python eval/load_test/measure_flux_load.py --host 127.0.0.1 --port 8000 --sessions 12 --calls 8 \
  --episode-calls 8 --long-every 3 --seed 22001 --out wave-01.json
```

Check that `all.n` is 96 and `failed_sessions` is empty in the JSON. The client also reports
the median, 99th percentile and maximum reply time. On the policy server's Linux host, use
`ss` from iproute2 to check connections before the first wave and after each wave.

```bash
ss -Htn state established sport = :8000
```

When the command succeeds and prints no rows, there are no established connections on the
policy port. If connections remain after five seconds, stop the test and inspect the server log.
To repeat the 26-wave check, keep the same server running and increment the seed and output
filename each wave. A successful wave checks both the completed requests and socket closure.

[![Three frames from an official robot replay as the gripper nests the orange and yellow cups inside the blue cup](assets/robot-cups.png)](https://competition.phail.ai/replay?robot=43247872e8543197)

A successful cup-nesting attempt from the official robot finale. Select the image to open the replay.

## Check submission `43247872e8543197`

The organisers ran submission `43247872e8543197` using this exact image. The build reproduces
its manifest, configuration and all 44 layer digests. Both checkpoints are required for
the image build. Only `ht-6300` is used at inference.

To verify the four added layers locally, install the Hugging Face CLI, GNU tar, jq, crane,
sha256sum and CPython 3.12.16 with zlib 1.3.2. Allow 15 GB of scratch space beyond the downloaded weights.

```bash
hf download rusrakhimov/flux3-action-droid-phail --local-dir weights
export S2_DIR="$PWD/weights/S2" HT_DIR="$PWD/weights/ht-6300"
bash image/build.sh check
```

For the full build, allow about 60 GB beyond the weights. Start a local registry in one terminal.

```bash
mkdir -p registry-store
crane registry serve --address 127.0.0.1:33095 --disk "$PWD/registry-store"
```

In another terminal, with the same weights and export paths, run

```bash
base_digest=sha256:909aa155295587c0a7e7de2096fc72da19ad780c40919e93dd73a734e4a40bed
crane copy -j 1 "docker.io/positro/flux3-action@$base_digest" 127.0.0.1:33095/phail-base:local
export BASE="127.0.0.1:33095/phail-base@$base_digest" IMAGE=127.0.0.1:33095/phail-rebuilt:exact
export S2_DIR="$PWD/weights/S2" HT_DIR="$PWD/weights/ht-6300"
bash image/build.sh
```

The expected manifest digest is `sha256:8de169ab7534d65cc70c489ca7aeb00b3ee58117ad198f26d9e2453453375cff`.
The original [manifest](image/submitted_manifest.json) is included. The build compresses the code layer
from the released source and verifies its digest. A successful full build prints
`PASS  submitted manifest digest`. The `check` mode validates layers 40–43 and exits with
`check done; nothing pushed`.

## Results and replays

- [Public simulation board](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=43247872e8543197) · Total 0.5444
- [Finale results](https://competition.phail.ai/finale.json) · Hidden-test Total 0.4894 · 124 successes in 180 robot attempts
- [Robot replay](https://competition.phail.ai/replay?robot=43247872e8543197)

### Recompute the ablations

The [task results](eval/results/task_results.csv) and [run labels](eval/results/runs.csv) cover 34 submissions.
Recompute the matched success differences, task-resampling intervals, the whole-submission interval
for frames, and the task flips between the closest repeated scores with

```bash
python3 eval/compare_versions.py --by-simulator
```

Read the two simulator rows separately. With four spaced frames, the pooled gain of 3.63 percentage
points combines +10.30 on MolmoSpaces and −3.04 on RoboLab. The whole-submission interval for the
pooled comparison is +0.93 to +6.34 points when keeping the tasks fixed and resampling entire runs.
Check per-task outcomes even when two repeated Totals are close. In the closest repeats here,
22 of 210 tasks changed to successes and 19 changed to failures.

## Score the local practice set

Keep the Linux policy server on port 8000. Install [uv](https://docs.astral.sh/uv/) and use the
[MolmoSpaces asset setup](https://github.com/Positronic-Robotics/positronic/blob/4ce985224690ccdbfd50d1d04163a2fa62777b9a/docs/local-molmospaces-eval.md#2-choose-where-the-molmospaces-assets-go).
For CPU rendering, install the system OSMesa library and set `MUJOCO_GL=osmesa` and
`PYOPENGL_PLATFORM=osmesa` in the evaluator shell. Use a fresh output directory for each run.

```bash
git clone https://github.com/Positronic-Robotics/positronic.git
cd positronic
git checkout 4ce985224690ccdbfd50d1d04163a2fa62777b9a
uv sync --frozen --no-dev --python 3.13
output=$(mktemp -d)/result
.venv/bin/python integration_tests/molmo_local_eval.py run \
  --eval_name=molmo.franka_pick_mini_strict_smoke --host=127.0.0.1 --port=8000 --output_dir="$output"
.venv/bin/python integration_tests/molmo_local_eval.py check \
  --eval_name=molmo.franka_pick_mini_strict_smoke --output_dir="$output"
```

On the native H100 run with the released weights, the official scorer returned
`PASS: score 0.400 over 5 episodes, 0 unscored`. The second command independently reproduced the score
from the recorded episodes. The five public practice scenes use `strict_v1`.
The competition scores above came from the organisers’ runs of the submitted image.

<details>
<summary>Recorded practice outcomes and command counts</summary>

| Episode | Official outcome | Joint commands | Gripper commands |
| --- | --- | ---: | ---: |
| 0 | Fail | 298 | 298 |
| 1 | Fail | 300 | 300 |
| 2 | Success | 129 | 129 |
| 3 | Success | 119 | 119 |
| 4 | Fail | 300 | 300 |

</details>

## Training and export

The [write-up](https://huggingface.co/blog/rusrakhimov/top-5-of-142-physical-ai-competition#final-recipe)
has the training settings and ablations.
For simulation data, use [the generator](data/datagen_shard.sh) with a prepared MolmoSpaces environment,
[convert trajectories](data/sim_to_droid.py) to the DROID layout, and [mix indexes](data/mix_index.py).
Training used [Flux Action](https://github.com/black-forest-labs/flux-action) at
`e2dd1d8dbc5977b54315d61f7548c63c043d6d4f`. The fixed-timestep patches apply in order,
[`freeze_trunk.diff`](train/patches/freeze_trunk.diff) followed by [`onestep_anchor.diff`](train/patches/onestep_anchor.diff).
The continuation uses the [data-change](train/patches/allow_data_change.diff) and
[loss-change](train/patches/allow_loss_change.diff) resume patches.

With Flux Action installed, export a compatible local checkpoint with

```bash
flux-action export-checkpoint --checkpoint "$CHECKPOINT" --output "$WORK/bf16" --profile model --dtype bfloat16
INFER_STEPS=1 bash train/export_preset.sh "$FLUX_ACTION_DIR/.venv/bin/python" "$WORK/bf16"
"$FLUX_ACTION_DIR/.venv/bin/python" -I train/export_to_fp8r.py "$WORK/bf16" "$WORK/fp8r"
```

## Licences

The code is licensed under Apache-2.0. Model weights are distributed separately on [Hugging Face](https://huggingface.co/rusrakhimov/flux3-action-droid-phail)
under the FLUX Kommunity licence v1.0, for non-commercial purposes only.

- Third-party code under Apache-2.0, with its notices kept: the patches in `train/patches` apply to
  [flux-action](https://github.com/black-forest-labs/flux-action); the policy-serving and evaluation harness is
  positronic; the simulator and benchmarks are MolmoSpaces.

This project is not affiliated with or endorsed by Black Forest Labs, Positronic Robotics or Nebius.

For the qualifying-user exception concerning outputs, see §2(a) of the [licence](https://huggingface.co/rusrakhimov/flux3-action-droid-phail/blob/main/LICENSE.md).

## Acknowledgement

The robot evaluations in this work ran on the Positronic Robotics platform (https://positronic.ro).

Positronic Robotics provided the robot data.

## Citation

If you use FLUX 3 Action, cite Black Forest Labs' `bfl2026flux3action` entry (https://bfl.ai/models/flux-3-action).

Cite the write-up using the entry below or GitHub’s citation menu. [CITATION.cff](CITATION.cff) also records the software authors.

```bibtex
@misc{rakhimov2026phailt,
  title        = {How Team T Finished 5th of 142 at the Physical AI Competition},
  author       = {Rakhimov, Ruslan and Bredis, George},
  year         = {2026},
  month        = dec,
  howpublished = {Hugging Face blog},
  url          = {https://huggingface.co/blog/rusrakhimov/top-5-of-142-physical-ai-competition},
  note         = {Code: https://github.com/rakhimovv/flux3-action-phail}
}
```
