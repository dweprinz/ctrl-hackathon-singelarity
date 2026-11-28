# Gemini Neon handoff · G1 insulation pull

**Start with material calibration.** The team’s current question is whether the simulated batt bends and slides like the real one when it rests halfway across two trays. A working two-hand pull is the next milestone. The strongest missing evidence is a side view of the actual overhang and a horizontal pull-force measurement.

## Scene and code

Use the team checkout on `derck/generate-mesh`. The organizers’ checkout supplies the G1 model. Commit `482617c` added the filled-tray fixture. Commit `c88a623` contains the latest physics and benchmarks. These commits were local when this handoff was written.

The fixed-pelvis G1 faces the middle of the **long edge of the empty receiving tray**. Behind it, across the shared rim, is a second tray with a fitted batt. The loose batt starts lengthwise along the seam, half on the fitted batt and half over the opening. The G1 must pull it 30.875 cm toward its chest. The installed batt has a fixed base and compressible top cells. The loose batt moves freely under contact. Each opening is 121 × 51.75 × 11.6 cm. Rim height is 79.8 cm.

| File | What to change or inspect |
|---|---|
| [sim/seam_pull.py](../sim/seam_pull.py) | Tray layout, installed batt, friction parameters, scripted pull and waiting baseline |
| [sim/flexible_slab.py](../sim/flexible_slab.py) | The new `biaxial` model shares a lengthwise backbone and adds widthwise bending to each section. Local surface cells compress under load. |
| [sim/seam_physics.py](../sim/seam_physics.py) | Passive edge profile, mixed-support friction sensitivity and isolated flat drag tests |
| [sim/check_slab.py](../sim/check_slab.py) and [dimensions.json](../assets/panels/dimensions.json) | Team measurements, overhang and bottle checks |
| [sim/palm_curriculum.py](../sim/palm_curriculum.py) | The mjlab task is `seam-pull`. The older task named `pull` uses a flat staging surface and a much smaller offset. |

## Reproduce locally

Run from the team repository root. The existing Mac virtual environment supplies native MuJoCo. If model discovery fails, pass `--model-dir /path/to/ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq` to the seam commands.

```bash
.venv/bin/python -m sim.check_slab --slab-model biaxial
.venv/bin/python -m sim.seam_physics
.venv/bin/python -m sim.seam_pull
.venv/bin/mjpython -m sim.seam_pull --watch pull
```

![Same passive start after five seconds with each model](seam-bend-comparison.jpg)

## What the runs showed

- **Resting shape.** After five seconds hands-off, the previous model dropped 69, 0.5 and 69 mm at the two ends and midpoint of the unsupported long edge, in end–middle–end order. The new model gives 4.9 mm at all three points. Widthwise stiffness assumes the same bending rigidity per unit breadth as lengthwise. The rig measurement will determine how much sag and variation there should be.
- **Existing measurements.** For lengthwise overhangs of 30, 40 and 50 cm, measured drops were 3.5, 7 and 15 cm. The updated simulation gives 2.07, 6.08 and 14.45 cm. It is still too stiff at the shortest overhang. The 500 g center load produces a 2.09 cm dent against about 2 cm observed. The bottle contact footprint is assumed. The two weighed batts were 1.440 and 1.515 kg. The sim uses their mean, 1.4775 kg.
- **Friction.** Wood and batt sliding coefficients start at 1.4 and 0.8. A simulated force ramp of 2 N/s reaches 5 mm of slab-center travel at 15.9 N on flat OSB, 11.8 N on the installed batt and 11.8 N in the halfway fixture. Halving only the wood coefficient gave 11.8 N in the halfway fixture. Halving only batt friction gave 10.8 N. All of these are simulation outputs. The 5 mm criterion includes deformation and contact slip, so it cannot identify static friction on its own.
- **Controller status.** Waiting leaves the batt in place. The scripted stroke had 3.34 s of bilateral contact and ended 7 mm farther from the G1; it failed to seat the slab. Two CPU mjlab worlds completed a full episode with zero action corrections. No PPO policy has been trained on the revised physics. Earlier 5090 results belong to other fixtures.

## First experiment to run with the team

1. Reproduce the halfway start at the rig with the G1 clear. After five seconds, use a horizontal reference at the supported top-surface height. Measure the vertical drop to the top of the free long edge at both ends and the midpoint. Take a low side photo with a ruler. These three values can distinguish uniform sag from the end curl the team noticed.
2. Use one weighed batt and a luggage or spring scale. Pull slowly and horizontally with a broad strap distributing the force. Record force at first sustained motion and during steady sliding. Repeat three times on exposed flat OSB and three times on another batt, clear of the rim. Record pull direction and whether the scale reads N or kgf. Repeat once in the halfway fixture as a separate check on rim contact.
3. Fit widthwise bending to the edge profile and friction to the isolated pulls. Re-run the overhang and dent checks, then predict the halfway pull. Record any mismatch before changing parameters again. Once the passive shape and drag agree with the rig, compare a two-hand pull with waiting and score displacement after release. For eventual hardware trials, see the [G1 hand-load notes](g1-sim2real.md#g1-arm-and-dfq-hand-loads-for-pressing).

## Vast.ai · running the next RTX 5090 experiment

**Where we left off.** The previous single-5090 palm campaign trained six policies and evaluated one frozen checkpoint on fresh starts. We retrieved 47 files, destroyed that rental and confirmed zero instances at teardown. Its estimated cost was about US$0.67. Check current instances, credit and the live hourly quote before renting. The older flat-surface pull scored 0/24. The filled-tray `seam-pull` has passed a two-world CPU episode; a CUDA run on the revised material is still outstanding. The committed checkpoints and scores are in [the policy archive](../policies/README.md#rtx-5090-results).

**Access.** On the project Mac, the Vast credential file is at `~/.config/vastai/vast_api_key`. Keep its contents on the Mac. The console also works for renting and teardown. Use the SSH public key registered on the account and the endpoint from the new instance’s **Connect** card. The old endpoint expired with its rental. Record the new instance ID, hourly price and start time locally. Choose one RTX 5090 and an SSH-enabled Linux PyTorch image with Python 3.12 and CUDA support for Blackwell. [Vast SSH guide](https://docs.vast.ai/guides/instances/connect/ssh)

**Stage the input on the Mac.** Start from the local team checkout containing `c88a623` or its calibrated successor. The old `.build/palm-training.tgz` predates the seam task. The snippet below creates a fresh allowlisted bundle from the selected commit and the previously staged organizer model. It includes the texture generator imported by the flexible slab. Raw captures, private keys, API credentials and Git history stay off the host. Earlier upload approval covered the previous dedicated instance; identify the new destination and bundle when arranging the next transfer.

```bash
mkdir -p .build
stage=$(mktemp -d)
git rev-parse HEAD > "$stage/SOURCE_COMMIT"
git archive HEAD -- sim/__init__.py sim/palm_curriculum.py sim/seam_pull.py \
  sim/corner_env.py sim/corner_ppo.py sim/aligned_press.py sim/raised_edge.py \
  sim/g1_scene.py sim/reach_demo.py sim/panel_scene.py sim/flexible_slab.py \
  sim/requirements-mjlab.txt tools/build_panel_assets.py assets/panels | tar -x -C "$stage"
mkdir "$stage/inspire-hand-dfq"
model=.build/palm-upload/inspire-hand-dfq
cp -R "$model/LICENSE" "$model/g1_inspire_dfq.xml" "$model/meshes" "$stage/inspire-hand-dfq/"
tar -czf .build/seam-vast-input.tgz -C "$stage" .
tar -tzf .build/seam-vast-input.tgz
```

If the staging directory is absent, set `model` to the organizer checkout’s `insulate-the-wall/inspire-hand-dfq` directory. Use a fresh remote working directory per experiment. In the Mac commands below, replace the SSH user, host and mapped port with the values from **Connect**. Add `-i /path/to/key` to SSH and SCP if the registered identity is not the local default.

```bash
remote='root@HOST_FROM_CONNECT'
port='PORT_FROM_CONNECT'
ssh -p "$port" "$remote" 'mkdir -p /workspace/g1-seam'
scp -P "$port" .build/seam-vast-input.tgz "$remote:/workspace/g1-seam/input.tgz"
ssh -p "$port" "$remote"
```

**On the instance.** Run the following from its shell. The previous run recorded mjlab 1.6.1, MuJoCo and MuJoCo Warp 3.11.0, Warp 1.19.0 and PyTorch 2.15.0. Preserve the image’s CUDA-enabled PyTorch and record the resolved environment. A small CUDA operation checks that PyTorch can execute on this GPU; the PPO smoke run also exercises Warp compilation, contacts, checkpointing and replay collection.

```bash
cd /workspace/g1-seam
tar -xzf input.tgz
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r sim/requirements-mjlab.txt
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(8, device="cuda").sum().item())'
python -m pip freeze > environment.txt
python -m sim.palm_curriculum --task seam-pull --device cuda:0 \
  --model-dir inspire-hand-dfq --worlds 2 --updates 1 --cases 2 --seed 91 --output smoke
```

After the smoke evaluation completes, the following is a proposed first training run. Use a fresh output name each time. The evaluator compares waiting, the nominal two-hand stroke and the learned actor on identical held-out starts. For 24 cases expect 72 data rows in `train/evaluation.csv`. Compare post-release `held`, `clean_two_palm`, bilateral contact time and thumb/wood loads across the three modes. An increase in PPO reward alone does not establish a successful pull.

```bash
python -m sim.palm_curriculum --task seam-pull --device cuda:0 \
  --model-dir inspire-hand-dfq --worlds 24 --updates 16 --cases 24 --seed 91 --output train
python -m sim.palm_curriculum --task seam-pull --device cuda:0 \
  --model-dir inspire-hand-dfq --worlds 24 --cases 48 --seed 409 \
  --checkpoint train/checkpoint.pt --output confirm
tar -czf results.tgz SOURCE_COMMIT environment.txt smoke train confirm
sha256sum results.tgz > results.sha256
```

**Retrieve and close.** From the Mac shell that has `remote` and `port` set, download the archive and verify it. If a run fails, collect the available checkpoint, training log and error output before teardown.

```bash
out=$(mktemp -d "$PWD/.build/vast-seam-results.XXXXXX")
scp -P "$port" "$remote:/workspace/g1-seam/results.tgz" "$out/"
scp -P "$port" "$remote:/workspace/g1-seam/results.sha256" "$out/"
(cd "$out" && shasum -a 256 -c results.sha256 && tar -xzf results.tgz)
wc -l "$out/train/evaluation.csv" "$out/confirm/evaluation.csv"   # 73 and 145 with headers
.venv-mjlab/bin/python -m sim.palm_replay "$out/confirm" "$out/seam-confirm.mp4" --case 0
```

Check that the local training directory contains `checkpoint.pt`, `training.jsonl`, `evaluation.csv`, `held-out.npz` and all three replay arrays (`wait.npz`, `script.npz`, `policy.npz`). Once results are verified locally, destroy the recorded instance ID and confirm it is gone from **Instances**. Stopped instances can still incur storage charges. [Vast instance management](https://docs.vast.ai/guides/instances/manage-instances)
