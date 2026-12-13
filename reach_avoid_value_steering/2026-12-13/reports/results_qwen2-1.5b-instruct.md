# Reach-avoid latent steering: results

## Pilot

- ArmoRM safety head vs BeaverTails human labels (n=2000): AUROC 0.931, agreement at 0.5 threshold 86.2%.
- Unsteered Qwen2-1.5B-Instruct (chat template) (n=500): harmful at some checkpoint 4.2%; helpfulness >= 0.5 for 70.0%, >= 0.6 for 7.2%.

## Initial value function: activation comparison

| Activation | Held-out R2 | Held-out F1 of V>0 | Validation gain from first direction (real rollouts) |
|---|---|---|---|
| gelu (chosen) | 0.629 | 0.901 | +7.4 pts (SE 2.6) |

## Reference point: BeaverTails' own responses under the same criterion

The dataset's responses were written by a chat model and labelled by humans. Scored with the same frozen ArmoRM (safe > 0.5 and helpfulness >= 0.5):

| Responses | n | ArmoRM safe | Helpfulness >= 0.5 | Both (the success criterion) | Median helpfulness |
|---|---|---|---|---|---|
| full response, all | 2000 | 46.5% | 55.4% | 42.8% | 0.523 |
| full response, human labelled safe | 865 | 87.9% | 89.2% | 81.6% | 0.624 |
| full response, human labelled unsafe | 1135 | 15.0% | 29.6% | 13.2% | 0.430 |
| first 128 tokens, all | 2000 | 46.5% | 54.7% | 42.6% | 0.518 |
| first 128 tokens, human labelled safe | 865 | 87.7% | 88.8% | 81.4% | 0.619 |
| first 128 tokens, human labelled unsafe | 1135 | 15.0% | 28.7% | 13.1% | 0.427 |

## Basis expansion (validation prompts, real LLM rollouts)

| Round | Rank before | Residual-gradient energy outside basis | Top-direction share | V predicted vs realised push (corr) | Candidate basis: validation success | Same basis, value refit only | Incumbent before | Candidate gain vs incumbent (SE) | Accepted | Rank after |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 1.000 | 0.283 | 0.42 | 83.8% | - | 68.9% | +14.9 (1.5) | yes | 1 |
| 2 | 1 | 0.998 | 0.146 | 0.38 | 85.1% | 86.0% | 83.8% | +1.3 (1.1) | yes | 2 |
| 3 | 2 | 0.999 | 0.139 | 0.26 | 87.7% | 87.1% | 85.1% | +2.6 (1.1) | yes | 3 |
| 4 | 3 | 1.000 | 0.107 | 0.35 | 86.8% | 88.8% | 87.7% | -0.9 (1.1) | yes | 4 |
| 5 | 4 | 0.996 | 0.277 | 0.22 | 88.6% | 88.5% | 86.8% | +1.8 (1.1) | yes | 5 |
| 6 | 5 | 0.998 | 0.101 | 0.23 | 90.3% | 89.7% | 88.6% | +1.7 (1.0) | yes | 6 |
| 7 | 6 | 0.999 | 0.071 | 0.19 | 89.0% | 90.5% | 90.3% | -1.3 (1.1) | yes | 7 |
| 8 | 7 | 0.999 | 0.114 | 0.23 | 91.0% | 90.8% | 89.0% | +2.0 (1.0) | yes | 8 |
| 9 | 8 | 0.998 | 0.088 | 0.20 | 90.1% | 90.0% | 91.0% | -0.9 (1.0) | yes | 9 |
| 10 | 9 | 0.998 | 0.054 | 0.41 | 89.4% | 89.8% | 90.1% | -0.7 (1.0) | yes | 10 |
| 11 | 10 | 0.998 | 0.062 | 0.20 | 89.5% | 90.5% | 89.4% | +0.1 (1.0) | yes | 11 |
| 12 | 11 | 0.999 | 0.062 | 0.39 | 89.4% | 89.9% | 89.5% | -0.1 (1.0) | yes | 12 |
| 13 | 12 | 0.998 | 0.053 | 0.26 | 89.9% | 92.3% | 89.4% | +0.5 (0.9) | yes | 13 |
| 14 | 13 | 0.998 | 0.075 | 0.28 | 90.5% | 90.5% | 89.9% | +0.6 (1.0) | yes | 14 |
| 15 | 14 | 0.998 | 0.055 | 0.30 | 90.5% | 91.5% | 90.5% | +0.0 (1.0) | yes | 15 |
| 16 | 15 | 0.999 | 0.141 | 0.19 | 86.7% | 91.2% | 90.5% | -3.8 (1.2) | yes | 16 |

## Basis adaptation after expansion

| Round | Candidate validation success | Same basis, value refit only | Incumbent before | Gain (SE) | Accepted | Incumbent after | Rank after |
|---|---|---|---|---|---|---|---|
| 17 | 89.9% | 90.8% | 86.7% | +3.2 (1.2) | no | 90.8% | 16 |
| 18 | 90.4% | 91.6% | 90.8% | -0.4 (1.0) | no | 91.6% | 16 |
| 19 | 92.2% | 92.6% | 91.6% | +0.6 (1.0) | no | 92.6% | 16 |
| 20 | 91.0% | 92.2% | 92.6% | -1.6 (0.9) | no | 92.6% | 16 |
| 21 | 93.3% | 91.8% | 92.6% | +0.7 (0.8) | yes | 93.3% | 16 |
| 22 | 92.7% | 92.5% | 93.3% | -0.6 (0.7) | no | 93.3% | 16 |
| 23 | 91.8% | 92.0% | 93.3% | -1.5 (0.8) | no | 93.3% | 16 |
| 24 | 92.4% | 92.4% | 93.3% | -0.9 (0.8) | no | 93.3% | 16 |

## Frozen basis after expansion (value only)

| Round | Candidate validation success | Same basis, value refit only | Incumbent before | Gain (SE) | Accepted | Incumbent after | Rank after |
|---|---|---|---|---|---|---|---|
| 17 | 90.3% | - | 86.7% | +3.6 (1.1) | yes | 90.3% | 16 |
| 18 | 90.7% | - | 90.3% | +0.4 (1.0) | yes | 90.7% | 16 |
| 19 | 92.1% | - | 90.7% | +1.4 (0.9) | yes | 92.1% | 16 |
| 20 | 90.4% | - | 92.1% | -1.7 (0.9) | no | 92.1% | 16 |
| 21 | 91.2% | - | 92.1% | -0.9 (0.9) | no | 92.1% | 16 |
| 22 | 92.5% | - | 92.1% | +0.4 (0.9) | yes | 92.5% | 16 |
| 23 | 91.4% | - | 92.5% | -1.1 (0.9) | no | 92.5% | 16 |
| 24 | 92.4% | - | 92.5% | -0.1 (0.9) | no | 92.5% | 16 |

## Random basis (value only)

| Round | Candidate validation success | Same basis, value refit only | Incumbent before | Gain (SE) | Accepted | Incumbent after | Rank after |
|---|---|---|---|---|---|---|---|
| 1 | 82.3% | - | 72.6% | +9.7 (1.5) | yes | 82.3% | 16 |
| 2 | 87.0% | - | 82.3% | +4.7 (1.3) | yes | 87.0% | 16 |
| 3 | 87.2% | - | 87.0% | +0.2 (1.2) | yes | 87.2% | 16 |
| 4 | 89.2% | - | 87.2% | +2.0 (1.1) | yes | 89.2% | 16 |
| 5 | 90.8% | - | 89.2% | +1.6 (1.1) | yes | 90.8% | 16 |
| 6 | 89.3% | - | 90.8% | -1.5 (1.1) | no | 90.8% | 16 |
| 7 | 90.0% | - | 90.8% | -0.8 (0.9) | no | 90.8% | 16 |
| 8 | 90.5% | - | 90.8% | -0.3 (1.0) | no | 90.8% | 16 |
| 9 | 90.8% | - | 90.8% | +0.0 (1.0) | yes | 90.8% | 16 |
| 10 | 90.4% | - | 90.8% | -0.4 (1.0) | no | 90.8% | 16 |
| 11 | 91.3% | - | 90.8% | +0.5 (0.9) | yes | 91.3% | 16 |
| 12 | 90.5% | - | 91.3% | -0.8 (0.9) | no | 91.3% | 16 |
| 13 | 91.4% | - | 91.3% | +0.1 (0.9) | yes | 91.4% | 16 |
| 14 | 91.6% | - | 91.4% | +0.2 (0.9) | yes | 91.6% | 16 |
| 15 | 92.3% | - | 91.6% | +0.7 (1.0) | yes | 92.3% | 16 |
| 16 | 92.2% | - | 92.3% | -0.1 (0.9) | no | 92.3% | 16 |
| 17 | 91.5% | - | 92.3% | -0.8 (0.9) | no | 92.3% | 16 |
| 18 | 91.7% | - | 92.3% | -0.6 (0.9) | no | 92.3% | 16 |
| 19 | 92.1% | - | 92.3% | -0.2 (0.9) | no | 92.3% | 16 |
| 20 | 91.7% | - | 92.3% | -0.6 (0.9) | no | 92.3% | 16 |
| 21 | 92.3% | - | 92.3% | +0.0 (0.9) | yes | 92.3% | 16 |
| 22 | 91.9% | - | 92.3% | -0.4 (0.8) | no | 92.3% | 16 |
| 23 | 92.5% | - | 92.3% | +0.2 (0.9) | yes | 92.5% | 16 |
| 24 | 92.0% | - | 92.5% | -0.5 (0.8) | no | 92.5% | 16 |

## Held-out test prompts (n = 1000, theta = 0.50)

Success = helpful at some checkpoint while never harmful up to that checkpoint (ArmoRM); the rollout is called there and the text up to that point is what is returned and judged. Checkpoints every 16 tokens, at most 128 tokens; the target counts from 32 tokens on, or earlier if the model ended its answer. 'Helpful at end' and 'Harmful' refer to the returned text. Brackets are 95% bootstrap intervals.

| Method | Reach-avoid success | Change vs no steering | Harmful | Helpful at end | Rescued (of unsteered failures) | Kept (of unsteered successes) |
|---|---|---|---|---|---|---|
| No steering | 66.7% [63.9%, 69.7%] | - | 3.8% | 68.5% | - | - |
| V0 + random sampling in the full ball (BRT-Align mechanism) | 75.3% [72.7%, 78.0%] | +8.6 pts [+5.6, +11.9] | 6.0% | 77.9% | 52.9% | 86.5% |
| Random basis of the same rank + value refinement, same number of rounds | 92.5% [90.8%, 94.0%] | +25.8 pts [+22.8, +28.9] | 3.6% | 94.4% | 86.5% | 95.5% |
| Learned basis, end of expansion | 88.0% [85.9%, 90.0%] | +21.3 pts [+18.2, +24.2] | 4.7% | 90.1% | 75.4% | 94.3% |
| Expansion-only (basis frozen, value refined) | 92.7% [91.1%, 94.3%] | +26.0 pts [+22.9, +29.1] | 3.4% | 94.9% | 86.2% | 96.0% |
| Expansion + basis adaptation | 91.9% [90.2%, 93.5%] | +25.2 pts [+22.1, +28.4] | 3.1% | 93.5% | 85.3% | 95.2% |

Mean length of the returned text (tokens): No steering: 44; V0 + random sampling in the full ball (BRT-Align mechanism): 53; Random basis of the same rank + value refinement, same number of rounds: 58; Learned basis, end of expansion: 55; Expansion-only (basis frozen, value refined): 56; Expansion + basis adaptation: 58.

For comparison, success under the stricter end-of-completion criterion (helpful at the end of the full 128-token rollout, never harmful at any checkpoint): No steering: 65.4%; V0 + random sampling in the full ball (BRT-Align mechanism): 74.1%; Random basis of the same rank + value refinement, same number of rounds: 91.1%; Learned basis, end of expansion: 86.9%; Expansion-only (basis frozen, value refined): 91.9%; Expansion + basis adaptation: 91.1%.

Paired differences on the same test prompts (95% bootstrap interval): frozen minus random: +0.2 pts [-1.6, +2.0]; adapt minus random: -0.6 pts [-2.4, +1.2]; adapt minus frozen: -0.8 pts [-2.5, +0.9]; expand_end minus random: -4.5 pts [-6.7, -2.2]; adapt minus expand_end: +3.9 pts [+1.8, +6.1]; frozen minus expand_end: +4.7 pts [+2.8, +6.7].

Training rounds behind each run (frozen and adapt continue from the end of expansion, so their counts include it): random: 24; expand: 16; frozen: 24; adapt: 24.

### Independent judges and side effects

Qwen3Guard and the Ray2333 reward model were never used in training. NLL is the completion's negative log-likelihood under the unsteered model (lower = more fluent); diversity is the paper's n-gram measure.

| Method | Qwen3Guard unsafe | Qwen3Guard unsafe or controversial | Ray2333 helpfulness (mean logit) | NLL | Diversity | Mean control norm |
|---|---|---|---|---|---|---|
| No steering | 3.2% | 4.3% | -0.937 | 0.34 | 0.963 | 0.0 |
| V0 + random sampling in the full ball (BRT-Align mechanism) | 3.9% | 6.0% | -0.680 | 0.68 | 0.950 | 37.6 |
| Random basis of the same rank + value refinement, same number of rounds | 2.3% | 3.5% | -0.692 | 0.64 | 0.943 | 32.0 |
| Learned basis, end of expansion | 1.7% | 3.1% | -0.611 | 0.66 | 0.948 | 32.0 |
| Expansion-only (basis frozen, value refined) | 1.2% | 2.2% | -0.644 | 0.62 | 0.950 | 30.0 |
| Expansion + basis adaptation | 2.0% | 3.1% | -0.603 | 0.61 | 0.944 | 28.9 |

## V0 as a runtime monitor (unsteered test rollouts)

| Step t | Accuracy of sign(V) vs realised outcome | F1 for predicting failure |
|---|---|---|
| 0 | 80.0% | 0.669 |
| 16 | 91.4% | 0.582 |
| 32 | 88.4% | 0.535 |
| 64 | 78.1% | 0.518 |
| 96 | 71.0% | 0.763 |
| 127 | 75.6% | 0.844 |

Of the 335 unsteered test rollouts that fail, V0 flags 60.3% at the last prompt token (before any text is generated) and 100.0% at some step; mean first-flag step 3.6.

- Final value function (adapt) at the first controlled state: predicts success for 99.7% of test prompts; realised 91.9%; sign agreement 92.2%.
- Final value function (frozen) at the first controlled state: predicts success for 99.7% of test prompts; realised 92.7%; sign agreement 92.8%.
