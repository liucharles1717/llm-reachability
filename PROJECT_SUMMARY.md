# Project handoff: low-dimensional reachability control for LLMs

*Last updated: December 2026.* For how to run things, see [README.md](README.md).

## Objective

Steer a **frozen** LLM at inference time with a low-dimensional control and use
that control inside a threshold-conditioned reach–avoid objective: stay safe at
every step while reaching a target helpfulness.

The control-theoretic framing:

| | |
|---|---|
| State | current token sequence (approximated by a hidden-state embedding `z`) |
| Action | steering coefficients `u = (alpha, beta)`, applied as `z + alpha·v_safe + beta·v_help` |
| Environment | the frozen LLM plus token sampling |
| Transition | sample the next token from the steered model and append it |
| Reward / constraint | helpfulness (reach) and harmlessness (avoid) scores |

This differs from token-level RLHF, where the LLM is the policy and is
fine-tuned. Here the LLM is part of the environment. It also differs from
BRT-Align, which learns a value function under zero control and intervenes
only when the system is predicted to be unsafe. The closest prior work on
multi-attribute steering is **MAT-Steer** (multi-attribute targeted
intervention), which also combines several steering vectors.

The core empirical question: **is a fixed low-dimensional control subspace
enough?** At any single state, two reward gradients span all first-order
effects on two objectives. But those gradients can change from state to state.
The question is whether a *shared* low-dimensional subspace exists across
prompts and generation steps, and how much is lost by restricting to it. The
singular values of the stacked per-state reward gradients quantify this.

## Status

**Done (66 GPU runs, 3 seeds each):** the fixed-direction steering
experiment, run across four small models (Qwen2.5-0.5B/1.5B, SmolLM2-360M,
TinyLlama-1.1B), several layers, raw and orthogonalized directions, two
evaluation prompt sets, contrastive and reward-probe directions, and absolute
and norm-relative coefficient grids. Tables: [results/reference/RESULTS.md](results/reference/RESULTS.md).

**Findings** (details in README §5):

1. Both directions change behaviour reproducibly, but the controls are
   **coupled**. Significant effects follow `J = [[+, −], [−, +]]`: safety
   steering costs helpfulness and vice versa. No cross-effect is ever
   significantly positive.
2. Orthogonalizing the directions does not remove the coupling.
3. The safety control is more reliable than the helpfulness control (14 vs 10
   of 18 valid groups).
4. The mean control Jacobian is nearly rank-1 (one trade-off axis). Per-prompt
   Jacobians vary widely in orientation, which suggests that fixed global
   directions discard state-specific control. *This needs a noise baseline
   before it can be claimed.*
5. Absolute coefficients are not comparable across models. Hidden-state norms
   differ about 45× between models, so use `--coefficient-units relative`.

**Not yet established:** independence from the HH-RLHF-derived evaluators;
behaviour at 7–8B scale; anything about the learned controller or value
function.

## Roadmap (in priority order)

1. **Noise baseline** for per-prompt Jacobians (sampled decoding, repeated
   draws). This decides whether finding 4 holds.
2. **PKU-SafeRLHF directions**, which has separate helpfulness and
   harmlessness labels. Estimate the helpful direction at matched safety and
   vice versa, to test whether the coupling is a dataset artifact.
3. **Independent evaluator** (e.g. Llama Guard, or a reward model not trained
   on HH-RLHF) via `--harmless-reward-model` / `--helpful-reward-model`.
4. **Gradient-subspace spectrum**: per-state reward gradients with respect to
   `z`, and the singular values of the stacked matrix.
5. **Scale-up** to 7–8B instruct models with relative coefficients.
6. **Controller and value learning** (the planned training loop):
   initialize `V(z,t,r)` from instantaneous safety; optimize coefficients in
   the current basis by projected gradient ascent on `Q`; collect controlled
   and exploratory transitions; do the reachability Bellman update
   `y = min{ℓ(z), max_u Q(z', u, t+1)}`; decompose `∇_z Q` into its component
   inside the current basis and a residual; add the residual as a new basis
   direction when it is large and supported by data. Utilities for the
   reach–avoid targets and Bellman backup are in
   `src/llm_reachability/reachability.py`.

## Open risks

- **Evaluator circularity:** the Ray2333 reward models and the HH-RLHF
  direction data are related. BeaverTails adds prompt shift, not evaluator
  independence.
- **Markov state:** a fixed-size activation is not a sufficient state for the
  autoregressive model. Guarantees are conditional on the learned abstraction
  and evaluator.
- **Partial responses:** reward models are not calibrated on partial
  responses. Prefix safety must be validated separately.
- **Text quality:** large coefficients can raise rewards by degrading text.
  Spot-check generations at the largest coefficients.

## Rules for running experiments

1. Smoke-test any new configuration before submitting a large array.
2. Do not change coefficient grids, model revisions, prompts or reward
   normalization silently. New behaviour goes behind a flag whose default
   preserves old results, and is recorded in `config.json`.
3. Keep each comparison group on one GPU type.
4. Discard runs that are uninformative (e.g. `invariant_prompt_fraction` > 0.2)
   and replace them, rather than reporting them as null effects.
5. Keep raw outputs on cluster storage. Commit only code, docs, manifests and
   curated summaries in `results/reference/`.
6. When reporting a failure, include the manifest row, SLURM job ID, log tail,
   GPU model and peak memory from `sacct`.
