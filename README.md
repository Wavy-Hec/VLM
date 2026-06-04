# VLM — Active Object Search with Memory

VLM-guided navigation for legged robots (Unitree **Go2** quadruped, **G1** humanoid) in
MuJoCo. A frozen RL locomotion policy executes `(vel_x, heading)` commands while a frozen
**Qwen3-VL** vision-language model acts as the high-level navigator from egocentric RGB —
deciding where to steer, when to stop, and (the research focus) **how to search for a
target that is not currently visible** using memory.

The headline claim: *accumulate-only memory helps under static conditions but becomes a
liability under structural change; only a memory that can be **revised** stays robust.*

## Repository layout

| Path | What |
|---|---|
| `vlmrl/rl/` | PPO locomotion training (`train.py`, `train_amp.py`), env configs (`env_configs/{go2,g1_imitation,g1_amp}.yaml`), tracking verification/plots |
| `vlmrl/vlm/` | VLM navigator: predictors (`vlm_goal_predictor.py`), eval drivers (`eval_vlmrl_all_scenarios.py`, `eval_g1_imitation_scenarios.py`), GT-visibility validation, LoRA fine-tuning (`finetune/`) |
| `vlmrl/utils/` | Scenario generation, bbox drawing/projection, result plotting (`plot_*_by_difficulty.py`) |
| `job_scripts_rl/`, `job_scripts_vlm/` | SLURM (`sbatch`) launchers for training, verification, and evaluation |
| `models/` | Trained RL checkpoints kept under version control (e.g. the verified March Go2 policy) |
| `loco-mujoco/` | Vendored MuJoCo env + rollout loop (`play_policy`). A fork with its own `.git`; **gitignored** — install via `environment.yml` |
| `task_spec.md` | Design doc — the frozen-VLM, no-training **MVP** |
| `EVAL_SPEC.md` | Design doc — the **trained stretch** (recurrent baselines, structural-change axis, SBC/RT metrics) |

## Setup

```bash
conda env create -f environment.yml   # creates env "vlm" (Python 3.10)
conda activate vlm
```

The Qwen3-VL-8B-Instruct weights are pulled from the HuggingFace cache on first use.

## VLM navigator: memory variants

All variants share the same perception front-end, RL policy, and `(vel_x, heading)`
interface — **only the memory module differs** (selected with `--predictor`):

| `--predictor` | Memory | Role |
|---|---|---|
| `twopass` | none (current frame) | control; not-visible → stop |
| `search` | frame deque (image history) | the image-history baseline |
| `history` / `history_single` | frame deque on select passes | image-history variants |
| **`search_structured`** | **explicit, revisable belief store** | **the contribution** |

`search_structured` (see `task_spec.md §4`) replaces the frame deque with a text-rendered
store built from proprioception — explored headings, last-seen bearing, visited regions —
fired into one single-image prompt when the target is not visible. The belief is
**revisable**: re-facing the believed last-seen heading while the target is still absent
*contradicts* the belief and invalidates it. Ablation flags: `--memoryless` (blind-sweep
baseline), `--no_invalidation` (revision disabled).

## Running

Jobs are SLURM scripts — submit with `sbatch`. Examples:

```bash
# Train the Go2 locomotion policy
sbatch job_scripts_rl/train_go2.sh

# Smoke-test the structured-memory navigator on the out-of-FOV kitchen scene
sbatch job_scripts_vlm/inference_vlm_kitchen_search_structured.sh

# Full VLM+RL evaluation sweep across scenarios
sbatch job_scripts_vlm/run_vlm_sweep.sh
```

Eval episodes write an MP4 plus a `results.json` to the `--output_dir`.

## Status / roadmap

- **Done:** Go2 locomotion policy; two-pass / search / history navigators; the
  `search_structured` predictor with invalidation-on-contradiction; ground-truth
  visibility logging in the rollout.
- **Next (MVP, see `task_spec.md §9`):** GT-gated stop, metrics aggregator
  (SSR/RR/StR/SPL/ECS), out-of-FOV scenario generation across difficulty tiers.
- **Stretch (`EVAL_SPEC.md`):** structural-change axis (door/furniture/target edits),
  trained recurrent baseline, stale-belief-cost & recovery-time metrics.
