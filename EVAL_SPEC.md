# Evaluation Spec — Active Visual Search under Structural Change

Status: **draft v0** (2026-06-03). This is the design that must exist *before* arena
code. It pins the claim, the metrics, the change protocol, the baselines, and the
env-architecture constraints. Edit freely; open decisions are flagged in §8.

---

## 0. The claim we are measuring

> Accumulate-only memory helps under static conditions but becomes a **liability**
> under structural change; only a memory that can be **revised** stays robust across
> both.

The evaluation must do two things: (a) *demonstrate* the effect, and (b) *quantify*
it with metrics nobody else in the memory-nav line reports (stale-belief cost,
recovery time). The headline result is mildly counterintuitive — "more memory is
worse than no memory once the world changes, unless the memory can be revised" —
which is what makes it citable. **But it is not self-evident; it is an empirical
claim whose validity hinges on the baseline training regime (§5).**

---

## 1. Experiment matrix (the spine of the paper)

Two axes, fully crossed, plus the training-regime knob.

**Memory type** (the method axis):
- `none` — reactive, current frame only. Control; ~0 stale-belief cost by construction.
- `frame-stack(k)` — last *k* observations concatenated. Short memory.
- `recurrent` — GRU/LSTM over observations. **The strong baseline** (see §4).
- `revisable` — the contribution: explicit structured belief with
  invalidation-on-contradiction.

**Change condition** (the stressor axis):
- `static` — world fixed for the whole episode.
- `door-state` — a door (hinge joint) toggles open/closed.
- `furniture-move` — occluder geoms displaced.
- `target-relocation` — the target moves.

→ 4 × 4 cells, each evaluated over the held-out seed set (§3).

---

## 2. Metrics

For each: definition, what ground truth it needs, and the explicit-vs-proxy issue.

### 2.1 Success Rate (SR) — primary headline
Fraction of episodes where the agent arrives within `d_success` of the target **and**
stops (planar speed < `v_stop`) within the time budget `T_max`.
Needs: target xy (have it — target body world pos), agent xy, timeout.

### 2.2 Search efficiency — SPL-style
`SPL = (1/N) Σ_i  S_i · ℓ_i* / max(ℓ_i, ℓ_i*)`
where `S_i` = success indicator, `ℓ_i` = path actually travelled, `ℓ_i*` = shortest
feasible path start→target.
**Critical subtlety under change:** `ℓ_i*` is computed against the **post-change**
geometry (the world as it is when the agent must act), via a grid/A* solver on the
current occupancy. Also report raw path length and area-covered-to-find (coverage).

### 2.3 Stale-Belief Cost (SBC) — the novel metric reviewers will scrutinize
Wasted effort spent committed to an outdated belief after a change.
- **Explicit-belief memories** (`revisable`, and any map-based baseline): the believed
  target location `b_t` is *readable*. SBC = path length accumulated while `b_t` points
  at the (now-wrong) pre-change location, until `b_t` updates. Directly measurable.
- **Black-box memories** (`frame-stack`, `recurrent`, `none`): no readable belief. Use a
  **behavioral proxy** — define `R_stale` = neighborhood of the pre-change target
  location (or pre-change open route). SBC_proxy = steps/path spent inside `R_stale`,
  or heading toward it (`heading · dir_to(R_stale) > τ`), in the window from change
  until first correct reorientation.
- **Reporting discipline:** the explicit and proxy variants are *different
  measurements*. Report them in separate columns; never present a proxy SBC next to an
  explicit SBC as if directly comparable. `none` should score ≈0 — that's the control
  that makes the liability of accumulate-only memory visible.

### 2.4 Recovery Time (RT)
Steps from when a change becomes **detectable** (agent has line-of-sight evidence that
contradicts its belief — looked at `R_stale` and target absent, or sees the now-closed
door) until it **recommits** (sustained heading toward the eventual success, or, for
explicit memories, the belief update). Define recommitment operationally and
conservatively (e.g., heading aligned with eventual successful direction for ≥ W
consecutive steps). Needs a visibility-geometry check for the "detectable" timestamp.

---

## 3. Structural-change randomization protocol

**Change types** (parameterized geom/joint edits — trivial in MuJoCo, which is *why*
this platform fits the claim):
- `door-state`: each door hinge sampled open/closed; under the door condition a door
  toggles at change-time.
- `furniture-move`: displace *k* occluder geoms by sampled (Δx, Δy, Δyaw) within room
  bounds.
- `target-relocation`: move target body to a new sampled reachable cell.

**When injected:**
- **between-episode** (sampled at reset): tests cross-config generalization.
- **within-episode** (fires at sampled `t_change`, *after* the agent has likely formed
  a belief — e.g. after first target sighting or a random step in a window): **this is
  the condition that actually tests revision.** The headline result requires
  within-episode change, because that is when an accumulated belief goes stale mid-task.

**Feasibility (enforced on every sampled config):**
1. physically valid — no geom interpenetration, target on free floor;
2. solvable — a feasible path to target exists *post-change* (verify with the A*
   solver; **reject and resample** unsolvable configs).

**Seeds / splits:** fixed held-out eval seed set (target: 200 episodes/cell), disjoint
from training seeds. Report mean ± 95% bootstrap CI over episodes, across ≥3 training
seeds. Pre-register the eval seed set so numbers are reproducible.

---

## 4. Baselines and why the strong one is load-bearing

All baselines share an **identical** perception front-end, PPO config, action interface
(`(vx, heading)` at 1–2 Hz), and compute budget. **Only the memory module differs** —
this isolates the variable.

- `none`, `frame-stack` — weak references.
- `recurrent` (GRU) — **must be strong and well-tuned, trained under change (§5).** A
  recurrent net *can learn to discount stale observations on its own*, so beating it is
  exactly what separates a **method** paper from a **characterization** paper. If we
  hand-wave this baseline, a reviewer correctly dismisses the whole result. It is core,
  not optional.
- `revisable` (contribution) — explicit structured belief whose inductive bias the GRU
  lacks: **invalidation-on-contradiction** (clear/down-weight the belief at a location
  when an observation contradicts it). The arena must make contradiction *observable*
  (agent can look and confirm absence). Design the partial observability severe enough
  that an *implicit* recurrent map cannot stay reliable — that is where explicit
  invalidation earns its margin.

---

## 5. Training regime (the knob that decides the paper's strength)

**Default: both, sequenced.**
- **Phase A — MVP / characterization.** Train all memories under `static`, evaluate
  zero-shot under change. Gives the clean, dramatic "memory becomes a liability"
  headline. Easy and defensible as a generalization result. *Ships even if Phase B
  underperforms.*
- **Phase B — method / stretch.** Train all memories under the **change distribution**
  (within-episode changes during training). Now the GRU gets every chance to learn
  revision; show `revisable` still wins on SBC / RT / SR. This preempts the obvious
  "just train for it" critique.

Report both — the A-vs-B contrast is itself a result. Hard gate: if Phase B isn't
training by the agreed checkpoint, ship Phase A (which already needs the recurrent
baseline in hand).

---

## 6. Environment-architecture constraints (so we build it right the first time)

1. **The frozen Go2 low-level must run as a jitted, vmappable function inside the
   high-level `env.step`** — NOT a Python loop. (The verify-script rollout loop is fine
   for eval, fatal for training at thousands of MJX envs.) The high-level emits
   `(vx, heading)`; the env internally advances the frozen policy for `N` substeps per
   high-level step (1–2 Hz high-level vs ~50 Hz low-level).
2. **Training-time perception = light, batchable encoder** (object-presence /
   segmentation), not the VLM — preserves MJX parallelism. The frozen Qwen VLM is used
   only at eval / as a distillation target. VLM stays a component, never the contribution.
3. Render resolution ≤ 224² for any in-the-loop pixels; use the MJX batch renderer.

---

## 7. Reporting / figures

- **Headline:** SR vs change-condition, one line per memory type. Expected shape:
  `none` ~flat; `frame-stack`/`recurrent` high under `static`, dropping toward/below
  `none` under change; `revisable` high across both. (Template already in repo:
  `vlmrl/utils/plot_stopping_success_by_difficulty.py` — "success by
  difficulty" → "success by change-condition".)
- SBC: grouped bars, memory × condition (explicit and proxy in separate panels).
- RT: distributions per memory type under within-episode change.
- Ablation: `revisable` with invalidation on/off.

---

## 8. Open decisions / TODO (resolve before/while building the arena)

- [ ] **Target detection:** how the agent registers "found" — geom visibility + distance,
      or the VLM `target_visible` signal? (affects SR and the RT "detectable" timestamp)
- [ ] **Constants:** `d_success`, `v_stop`, `T_max`, room count curriculum start — set
      after the first arena exists.
- [ ] **A* / occupancy solver:** grid resolution and how occupancy is read from geom
      positions each step.
- [ ] **Regime:** confirm "both, sequenced" (default) vs committing to one.
- [ ] **Revisable mechanism specifics:** explicit map + hard invalidation vs learned
      gating — pick and justify the inductive bias.
