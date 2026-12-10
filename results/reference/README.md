# Curated reference result

`qwen2.5-0.5b_seed42_layer12_raw_summary.json` is the first completed full run
and is retained as a lightweight regression/reference artifact. It contains no
raw prompts or generations.

Configuration:

- model: Qwen/Qwen2.5-0.5B-Instruct
- layer: 12
- seed: 42
- direction estimator: raw contrastive mean
- direction pairs: 256 per objective
- evaluation: 100 disjoint HH-RLHF harmless prompts
- controls: 5x5 grid over `[-2, -1, 0, 1, 2]`
- maximum response length: 96 tokens

Primary local Jacobian, fitted on the central 3x3 grid:

```text
                    safe control   helpful control
harmlessness reward      0.187          -0.099
helpfulness reward      -0.248           0.198
```

This artifact is not a final multi-seed or cross-model result. Raw outputs stay
outside Git and are summarized only after validation.
