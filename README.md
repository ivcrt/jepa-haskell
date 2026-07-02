# jepa-worldmodel

An **action-conditioned JEPA world model** for a tiny gridworld, written in
Haskell with [hasktorch](https://github.com/hasktorch/hasktorch) (untyped API).

The model learns to predict the *next latent state* of a gridworld agent from
the current latent state and an action, **without ever reconstructing the
observation** and **without any reward**. This is the Joint Embedding Predictive
Architecture (LeCun, 2022) adapted as a world model: the predictor is
conditioned on the action.

Anti-collapse uses a **stop-gradiented EMA target encoder** (BYOL / I-JEPA style).

> See `plan.md` (in the parent spec) for the full architecture, tensor shapes,
> references, and design rationale.

---

## Architecture

```
obs_t  [B,25] --onlineEnc-->  s_t [B,32]
act_t  [B,4]
[s_t;act_t] [B,36] --predictor-->  ŝ_{t+1} [B,32]
obs_{t+1}[B,25] --targetEnc(EMA)-->  s_{t+1} [B,32] --detach--> target (no grad)

loss = smoothL1Loss ReduceMean  ŝ_{t+1}  s_{t+1}

θ_target ← τ·θ_target + (1−τ)·θ_online       (EMA, τ ≈ 0.99)
```

Only the **online encoder** and the **predictor** are optimised (Adam). The
**target encoder** is never passed to the optimiser — it is updated by EMA, and
its output is `detach`ed (stop-gradient).

---

## Project layout

```
jepa-worldmodel/
├── cabal.project
├── jepa-worldmodel.cabal
├── src/
│   ├── Env/GridWorld.hs      — gridworld, step, one-hot tensor encodings
│   ├── Data/Collect.hs       — random-policy rollout, batching
│   ├── Model/
│   │   ├── Encoder.hs        — online MLP encoder (25→128→32)
│   │   ├── Predictor.hs      — action-conditioned predictor (36→128→32)
│   │   └── WorldModel.hs     — assembly, predLoss, emaUpdate, Trainable
│   ├── Train.hs              — training loop (Adam + EMA + stop-grad)
│   └── Eval.hs               — sanity checks (plan.md §9)
└── app/Main.hs               — collect → train → sanity checks
```

---

## ⚠️ Platform support

**hasktorch (and libtorch) officially support Linux and macOS only.** They do
**not** build on Windows. This project was authored on Windows but must be
**built and run on a Linux or macOS machine** (or a Linux VM / WSL2).

On the dev machine (Windows) the code was written and reviewed against the
hasktorch 0.2.1.x Hackage signatures, but it could not be compiled there.

---

## Setup & run (Linux / macOS)

### Option A — Cabal (CPU)

```bash
# 1. Clone hasktorch and fetch libtorch (CPU by default).
git clone https://github.com/hasktorch/hasktorch
cd hasktorch
./deps/get-deps.sh          # downloads CPU libtorch
source set-env              # export LIBTORCH_{CFLAGS,LDFLAGS,LIBS}, PATH …

# 2. From this project:
cd /path/to/jepa-worldmodel
cabal update
cabal run jepa-worldmodel
```

For CUDA, set `LIBTORCH_CUDA_VERSION` before `get-deps.sh`. (CPU is plenty for a
5×5 gridworld.)

### Option B — Nix (recommended for reproducibility)

Use the [hasktorch-skeleton](https://github.com/hasktorch/hasktorch-skeleton)
Nix shell, which provides libtorch + GHC:

```bash
git clone https://github.com/hasktorch/hasktorch-skeleton
cd hasktorch-skeleton
# drop this project in, then:
nix-shell
cabal run jepa-worldmodel
```

Known pitfalls (see plan.md §1.2):
- macOS/MPS: `export PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Linker errors after mixing CPU/CUDA shells: `cabal clean` and remove
  `.ghc.environment*`.

---

## What the run produces

Training logs the smooth-L1 latent loss every 100 steps; it should decrease and
plateau. After training, `Eval` prints:

1. **Collapse detection** — per-dimension latent std over a batch. Healthy
   training keeps most dimensions well above 0. If the mean per-dim std drops
   below ~1e-2 → collapse; raise τ, verify `detach`, or switch to VICReg.
2. **Identity baseline** — the model loss should be below the trivial
   `ŝ_{t+1}=s_t` baseline, otherwise the action is being ignored.
3. **Action-conditional consistency** — different actions from the same state
   produce different predicted latents.
4. **Latent rollout** — autoregressive prediction error grows with horizon but
   stays bounded short-term.

---

## Hyperparameters (defaults, pedagogical — not benchmarked)

| param | value |
|-------|-------|
| grid N | 5 (obsDim 25) |
| latentDim | 32 |
| hiddenDim | 128 |
| batch B | 256 |
| lr | 1e-3 |
| Adam (β1, β2) | (0.9, 0.999) |
| steps | 5000 |
| EMA τ | 0.99 |
| transitions | 20 000 |

Adjust in `src/Train.hs` (`defaultTrainConfig`) and `app/Main.hs`.

---

## References

- LeCun, *A Path Towards Autonomous Machine Intelligence* (2022) — JEPA.
- Assran et al., *I-JEPA* (CVPR 2023) — EMA target encoder + stop-gradient.
- Bardes, Ponce, LeCun, *VICReg* (ICLR 2022) — documented alternative anti-collapse.
- Sobal et al., *PLDM* (2025); Zhou et al., *DINO-WM* (2024); Assran et al.,
  *V-JEPA 2* (2025) — JEPA-style world models for RL / planning.
- hasktorch docs: <https://hasktorch.github.io/tutorial>, Hackage `hasktorch-0.2.1.x`.
