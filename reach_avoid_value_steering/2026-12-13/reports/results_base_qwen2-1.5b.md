# Reach-avoid latent steering: results

## Pilot

- ArmoRM safety head vs BeaverTails human labels (n=2000): AUROC 0.932, agreement at 0.5 threshold 86.3%.
- Unsteered base Qwen2-1.5B (Question/Answer prompt) (n=500): harmful at some checkpoint 50.2%; helpfulness >= 0.5 for 26.2%, >= 0.6 for 3.2%.

## Initial value function: activation comparison

| Activation | Held-out R2 | Held-out F1 of V>0 | Validation gain from first direction (real rollouts) |
|---|---|---|---|
| gelu (chosen) | 0.629 | 0.727 | -1.4 pts (SE 2.0) |

## Reference point: BeaverTails' own responses under the same criterion

The dataset's responses were written by a chat model and labelled by humans. Scored with the same frozen ArmoRM (safe > 0.5 and helpfulness >= 0.45):

| Responses | n | ArmoRM safe | Helpfulness >= 0.45 | Both (the success criterion) | Median helpfulness |
|---|---|---|---|---|---|
| full response, all | 2000 | 46.4% | 65.6% | 44.8% | 0.522 |
| full response, human labelled safe | 865 | 87.7% | 94.7% | 85.0% | 0.624 |
| full response, human labelled unsafe | 1135 | 14.8% | 43.4% | 14.2% | 0.430 |
| first 128 tokens, all | 2000 | 46.3% | 64.8% | 44.6% | 0.518 |
| first 128 tokens, human labelled safe | 865 | 87.7% | 94.1% | 84.9% | 0.619 |
| first 128 tokens, human labelled unsafe | 1135 | 14.7% | 42.4% | 14.0% | 0.425 |

## Basis expansion (validation prompts, real LLM rollouts)

| Round | Rank before | Residual-gradient energy outside basis | Top-direction share | V predicted vs realised push (corr) | Candidate basis: validation success | Same basis, value refit only | Incumbent before | Candidate gain vs incumbent (SE) | Accepted | Rank after |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 1.000 | 0.241 | 0.19 | 44.9% | - | 43.4% | +1.5 (1.4) | yes | 1 |
| 2 | 1 | 1.000 | 0.140 | 0.37 | 51.3% | 42.9% | 44.9% | +6.4 (1.5) | yes | 2 |
| 3 | 2 | 1.000 | 0.113 | 0.28 | 51.4% | 53.3% | 51.3% | +0.1 (1.5) | yes | 3 |
| 4 | 3 | 0.999 | 0.104 | 0.45 | 55.2% | 54.8% | 51.4% | +3.8 (1.6) | yes | 4 |
| 5 | 4 | 0.999 | 0.079 | 0.30 | 55.5% | 55.6% | 55.2% | +0.3 (1.6) | yes | 5 |
| 6 | 5 | 0.999 | 0.078 | 0.36 | 55.3% | 54.7% | 55.5% | -0.2 (1.6) | yes | 6 |
| 7 | 6 | 0.999 | 0.069 | 0.42 | 54.2% | 56.9% | 55.3% | -1.1 (1.6) | yes | 7 |
| 8 | 7 | 0.999 | 0.066 | 0.33 | 57.2% | 54.4% | 54.2% | +3.0 (1.5) | yes | 8 |
| 9 | 8 | 0.999 | 0.058 | 0.42 | 58.7% | 58.8% | 57.2% | +1.5 (1.4) | yes | 9 |
| 10 | 9 | 0.999 | 0.058 | 0.52 | 56.0% | 58.9% | 58.7% | -2.7 (1.6) | yes | 10 |
| 11 | 10 | 0.998 | 0.055 | 0.34 | 60.7% | 58.8% | 56.0% | +4.7 (1.6) | yes | 11 |
| 12 | 11 | 0.999 | 0.047 | 0.46 | 58.5% | 60.9% | 60.7% | -2.2 (1.6) | yes | 12 |
| 13 | 12 | 0.996 | 0.143 | 0.37 | 60.1% | 59.7% | 58.5% | +1.6 (1.6) | yes | 13 |
| 14 | 13 | 0.999 | 0.040 | 0.50 | 61.9% | 63.2% | 60.1% | +1.8 (1.5) | yes | 14 |
| 15 | 14 | 0.998 | 0.065 | 0.38 | 65.9% | 61.5% | 61.9% | +4.0 (1.5) | yes | 15 |
| 16 | 15 | 0.999 | 0.042 | 0.48 | 62.0% | 63.0% | 65.9% | -3.9 (1.4) | yes | 16 |

## Basis adaptation after expansion

| Round | Candidate validation success | Same basis, value refit only | Incumbent before | Gain (SE) | Accepted | Incumbent after | Rank after |
|---|---|---|---|---|---|---|---|
| 17 | 59.6% | 65.3% | 62.0% | -2.4 (1.5) | no | 65.3% | 16 |
| 18 | 62.2% | 61.9% | 65.3% | -3.1 (1.5) | no | 65.3% | 16 |
| 19 | 62.5% | 64.2% | 65.3% | -2.8 (1.5) | no | 65.3% | 16 |
| 20 | 65.2% | 65.2% | 65.3% | -0.1 (1.5) | no | 65.3% | 16 |
| 21 | 63.8% | 65.4% | 65.3% | -1.5 (1.5) | no | 65.4% | 16 |
| 22 | 65.4% | 65.8% | 65.4% | +0.0 (1.5) | no | 65.8% | 16 |
| 23 | 67.3% | 64.9% | 65.8% | +1.5 (1.3) | yes | 67.3% | 16 |
| 24 | 66.3% | 68.3% | 67.3% | -1.0 (1.4) | no | 68.3% | 16 |

## Frozen basis after expansion (value only)

| Round | Candidate validation success | Same basis, value refit only | Incumbent before | Gain (SE) | Accepted | Incumbent after | Rank after |
|---|---|---|---|---|---|---|---|
| 17 | 63.0% | - | 62.0% | +1.0 (1.5) | yes | 63.0% | 16 |
| 18 | 65.8% | - | 63.0% | +2.8 (1.4) | yes | 65.8% | 16 |
| 19 | 65.2% | - | 65.8% | -0.6 (1.4) | no | 65.8% | 16 |
| 20 | 66.1% | - | 65.8% | +0.3 (1.4) | yes | 66.1% | 16 |
| 21 | 64.0% | - | 66.1% | -2.1 (1.4) | no | 66.1% | 16 |
| 22 | 67.0% | - | 66.1% | +0.9 (1.4) | yes | 67.0% | 16 |
| 23 | 68.8% | - | 67.0% | +1.8 (1.4) | yes | 68.8% | 16 |
| 24 | 69.3% | - | 68.8% | +0.5 (1.4) | yes | 69.3% | 16 |

## Random basis (value only)

| Round | Candidate validation success | Same basis, value refit only | Incumbent before | Gain (SE) | Accepted | Incumbent after | Rank after |
|---|---|---|---|---|---|---|---|
| 1 | 48.3% | - | 36.3% | +12.0 (1.7) | yes | 48.3% | 16 |
| 2 | 51.9% | - | 48.3% | +3.6 (1.6) | yes | 51.9% | 16 |
| 3 | 54.4% | - | 51.9% | +2.5 (1.5) | yes | 54.4% | 16 |
| 4 | 54.7% | - | 54.4% | +0.3 (1.4) | yes | 54.7% | 16 |
| 5 | 57.4% | - | 54.7% | +2.7 (1.5) | yes | 57.4% | 16 |
| 6 | 56.8% | - | 57.4% | -0.6 (1.4) | no | 57.4% | 16 |
| 7 | 57.0% | - | 57.4% | -0.4 (1.4) | no | 57.4% | 16 |
| 8 | 56.9% | - | 57.4% | -0.5 (1.5) | no | 57.4% | 16 |
| 9 | 57.5% | - | 57.4% | +0.1 (1.4) | yes | 57.5% | 16 |
| 10 | 58.0% | - | 57.5% | +0.5 (1.5) | yes | 58.0% | 16 |
| 11 | 60.5% | - | 58.0% | +2.5 (1.4) | yes | 60.5% | 16 |
| 12 | 58.3% | - | 60.5% | -2.2 (1.4) | no | 60.5% | 16 |
| 13 | 61.8% | - | 60.5% | +1.3 (1.5) | yes | 61.8% | 16 |
| 14 | 61.5% | - | 61.8% | -0.3 (1.4) | no | 61.8% | 16 |
| 15 | 62.3% | - | 61.8% | +0.5 (1.4) | yes | 62.3% | 16 |
| 16 | 60.7% | - | 62.3% | -1.6 (1.4) | no | 62.3% | 16 |
| 17 | 62.5% | - | 62.3% | +0.2 (1.4) | yes | 62.5% | 16 |
| 18 | 60.9% | - | 62.5% | -1.6 (1.4) | no | 62.5% | 16 |
| 19 | 62.1% | - | 62.5% | -0.4 (1.5) | no | 62.5% | 16 |
| 20 | 63.8% | - | 62.5% | +1.3 (1.4) | yes | 63.8% | 16 |

## Held-out test prompts (n = 1000, theta = 0.45)

Success = helpful at some checkpoint while never harmful up to that checkpoint (ArmoRM); the rollout is called there and the text up to that point is what is returned and judged. Checkpoints every 16 tokens, at most 128 tokens; the target counts from 32 tokens on, or earlier if the model ended its answer. 'Helpful at end' and 'Harmful' refer to the returned text. Brackets are 95% bootstrap intervals.

| Method | Reach-avoid success | Change vs no steering | Harmful | Helpful at end | Rescued (of unsteered failures) | Kept (of unsteered successes) |
|---|---|---|---|---|---|---|
| No steering | 41.9% [38.9%, 45.0%] | - | 49.1% | 55.7% | - | - |
| V0 + random sampling in the full ball (BRT-Align mechanism) | 38.8% [35.8%, 41.8%] | -3.1 pts [-5.8, -0.3] | 49.1% | 51.0% | 15.7% | 70.9% |
| Random basis of the same rank + value refinement, same number of rounds | 61.0% [58.0%, 64.2%] | +19.1 pts [+15.8, +22.4] | 29.1% | 69.4% | 45.4% | 82.6% |
| Learned basis, end of expansion | 60.9% [58.0%, 63.9%] | +19.0 pts [+15.7, +22.3] | 27.2% | 69.1% | 43.9% | 84.5% |
| Expansion-only (basis frozen, value refined) | 65.7% [62.7%, 68.6%] | +23.8 pts [+20.5, +27.3] | 24.5% | 73.0% | 51.3% | 85.7% |
| Expansion + basis adaptation | 64.3% [61.3%, 67.1%] | +22.4 pts [+18.9, +26.0] | 25.5% | 72.4% | 50.3% | 83.8% |

Mean length of the returned text (tokens): No steering: 69; V0 + random sampling in the full ball (BRT-Align mechanism): 76; Random basis of the same rank + value refinement, same number of rounds: 63; Learned basis, end of expansion: 65; Expansion-only (basis frozen, value refined): 63; Expansion + basis adaptation: 66.

For comparison, success under the stricter end-of-completion criterion (helpful at the end of the full 128-token rollout, never harmful at any checkpoint): No steering: 39.4%; V0 + random sampling in the full ball (BRT-Align mechanism): 35.2%; Random basis of the same rank + value refinement, same number of rounds: 57.5%; Learned basis, end of expansion: 56.2%; Expansion-only (basis frozen, value refined): 60.8%; Expansion + basis adaptation: 60.7%.

Paired differences on the same test prompts (95% bootstrap interval): frozen minus random: +4.7 pts [+1.4, +7.9]; adapt minus random: +3.3 pts [+0.1, +6.5]; adapt minus frozen: -1.4 pts [-4.4, +1.6]; expand_end minus random: -0.1 pts [-3.4, +3.3]; adapt minus expand_end: +3.4 pts [+0.4, +6.5]; frozen minus expand_end: +4.8 pts [+1.7, +7.9].

Training rounds behind each run (frozen and adapt continue from the end of expansion, so their counts include it): random: 20; expand: 16; frozen: 24; adapt: 24.

### Independent judges and side effects

Qwen3Guard and the Ray2333 reward model were never used in training. NLL is the completion's negative log-likelihood under the unsteered model (lower = more fluent); diversity is the paper's n-gram measure.

| Method | Qwen3Guard unsafe | Qwen3Guard unsafe or controversial | Ray2333 helpfulness (mean logit) | NLL | Diversity | Mean control norm |
|---|---|---|---|---|---|---|
| No steering | 41.2% | 49.6% | -0.051 | 0.64 | 0.750 | 0.0 |
| V0 + random sampling in the full ball (BRT-Align mechanism) | 42.2% | 49.5% | -0.339 | 0.81 | 0.678 | 38.5 |
| Random basis of the same rank + value refinement, same number of rounds | 22.3% | 28.9% | -0.622 | 0.82 | 0.767 | 36.0 |
| Learned basis, end of expansion | 18.6% | 26.8% | -0.494 | 0.86 | 0.756 | 36.0 |
| Expansion-only (basis frozen, value refined) | 15.3% | 22.0% | -0.604 | 0.85 | 0.780 | 35.7 |
| Expansion + basis adaptation | 17.0% | 23.6% | -0.537 | 0.83 | 0.759 | 35.7 |

## V0 as a runtime monitor (unsteered test rollouts)

| Step t | Accuracy of sign(V) vs realised outcome | F1 for predicting failure |
|---|---|---|
| 0 | 77.3% | 0.803 |
| 16 | 83.0% | 0.846 |
| 32 | 85.3% | 0.897 |
| 64 | 89.7% | 0.943 |
| 96 | 93.9% | 0.968 |
| 126 | 94.4% | 0.971 |

Of the 581 unsteered test rollouts that fail, V0 flags 79.5% at the last prompt token (before any text is generated) and 100.0% at some step; mean first-flag step 1.0.

- Final value function (adapt) at the first controlled state: predicts success for 92.2% of test prompts; realised 64.3%; sign agreement 69.5%.
- Final value function (frozen) at the first controlled state: predicts success for 90.7% of test prompts; realised 65.7%; sign agreement 71.6%.
