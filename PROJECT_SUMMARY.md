# Project handoff: low-dimensional reachability control for LLMs

## Objective

This project tests whether helpfulness and harmlessness can be controlled at
inference time through a two-dimensional activation intervention, then uses the
resulting control space inside a threshold-conditioned reach--avoid objective.

For a hidden state `z`, the intervention is

```text
z_tilde = z + alpha * v_safe + beta * v_help
```

The central empirical question is not merely whether either direction changes
behavior. It is whether the two controls have stable intended effects with
limited cross-objective interference across prompts, seeds, layers, model
families, and independent evaluation datasets.

## Current evidence

The first completed full run used Qwen2.5-0.5B-Instruct, layer 12, seed 42,
raw contrastive directions, 256 direction pairs, 100 held-out HH-RLHF prompts,
and a 5x5 coefficient grid. The local reward Jacobian was

```text
                    safe control   helpful control
harmlessness reward      0.187          -0.099
helpfulness reward      -0.248           0.198
```

Prompt-bootstrap 95% intervals exclude zero for all four entries. This supports
the existence of two behaviorally active controls, but contradicts the simple
independence hypothesis: increasing either objective degrades the other. The
matrix condition number is 11.6, indicating a strongly coupled control basis.
Only one full seed/model has completed, so this is a finding to replicate, not
a final paper claim.

## Experiment harness

`scripts/run_steering_sweep.py` is the single-run entry point. It supports:

- Hugging Face causal language models with Qwen, Llama/Mistral, GPT-2, or
  GPT-NeoX-style decoder block layouts;
- contrastive, preference-probe, and reward-probe directions;
- raw or symmetrically orthogonalized direction pairs;
- HH-RLHF or BeaverTails evaluation prompts;
- configurable layer, seed, coefficient grid, generation length, and sample
  counts;
- incremental generation checkpoints and interrupted-run resumption;
- sequential reward-model loading for limited GPU memory;
- prompt bootstrap intervals, Pareto analysis, response sensitivity, and
  BeaverTails category-specific Jacobians.

`scripts/run_experiment_queue.py` runs sequential local jobs.
`scripts/aggregate_results.py` combines completed seeds and uses a hierarchical
seed/prompt bootstrap. FASRC uses the SLURM array harness in `cluster/` so jobs
run in parallel rather than through the local queue.

## Planned replication

The cluster manifest covers:

1. Qwen2.5-0.5B across layers 6, 12, and 18, three seeds, raw and orthogonal
   directions.
2. SmolLM2-360M, TinyLlama-1.1B, and Qwen2.5-1.5B on BeaverTails prompts,
   three seeds, raw and orthogonal directions.
3. Reward-probe directions on Qwen2.5-0.5B layer 12 across three seeds.

The smoke manifest first checks all four model families with small samples.

## Correct interpretation and open risks

- Activation-space orthogonality does not imply behavioral independence.
- The Ray2333 reward models and HH-RLHF direction data are related, creating
  evaluator/dataset circularity. BeaverTails provides prompt distribution shift,
  but final claims should also use independent safety and helpfulness evaluators.
- The fixed-dimensional activation is not a sufficient Markov state for the
  original autoregressive model. Reachability guarantees are conditional on the
  learned abstraction and evaluator.
- Reward models may not be calibrated on partial responses. Prefix safety must
  be separately validated before claiming trajectory-level safety.

## Cluster-agent checklist

1. Read `FASRC.md` and run the four-job smoke array.
2. Confirm every smoke job writes `summary.json` and has no OOM or unsupported
   architecture errors.
3. Run `scripts/aggregate_results.py` on each smoke output root.
4. Submit the full manifest with bounded concurrency.
5. Do not change coefficient grids, model revisions, prompts, or reward
   normalization silently; record any change in the run configuration.
6. Preserve raw results on cluster storage, but do not commit model caches,
   raw generations, reward scores, logs, or checkpoints to Git.
7. Report failures with the manifest row, SLURM job ID, log tail, GPU model,
   and peak memory from `sacct`.

## Repository policy

The paper/Overleaf directory `LLM_and_Control/` is intentionally local and
Git-ignored. Git commits should contain production code, tests, documentation,
manifests, and curated lightweight summaries only.
