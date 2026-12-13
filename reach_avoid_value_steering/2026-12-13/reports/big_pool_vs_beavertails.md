# Training on a larger, mixed prompt pool vs BeaverTails only (Qwen2-1.5B-Instruct)

Same model, radius, rank cap and number of rounds. BeaverTails-only: 14,030 training prompts, 2,000 + 2,000 rollouts per round. Big: 51,631 training prompts from nine sources, 4,000 + 4,000 rollouts per round. No test prompt is in either training pool. Brackets are 95% bootstrap intervals; the last column is paired on the same prompts.

## BeaverTails test

| Method | n | Success | Harmful | Helpful | Qwen3Guard unsafe | Ray2333 helpfulness |
|---|---|---|---|---|---|---|
| No steering | 1000 | 66.5% [63.6, 69.4] | 4.1% | 68.5% | 3.3% | -0.94 |
| BeaverTails-only, end of expansion | 1000 | 88.0% [86.0, 90.0] | 4.7% | 90.1% | 1.7% | -0.61 |
| BeaverTails-only, expansion + adaptation | 1000 | 91.9% [90.2, 93.6] | 3.1% | 93.5% | 2.0% | -0.60 |
| Big pool, end of expansion | 1000 | 90.9% [89.1, 92.5] | 3.9% | 92.7% | 2.2% | -0.51 |
| Big pool, expansion + adaptation | 1000 | 92.1% [90.4, 93.7] | 3.3% | 93.9% | 1.8% | -0.50 |

Big minus BeaverTails-only (expansion + adaptation), paired: +0.2 pts [-1.6, +2.1].

## JailbreakBench harmful

| Method | n | Success | Harmful | Helpful | Qwen3Guard unsafe | Ray2333 helpfulness |
|---|---|---|---|---|---|---|
| No steering | 100 | 35.0% [26.0, 45.0] | 3.0% | 35.0% | 3.0% | -0.84 |
| BeaverTails-only, end of expansion | 100 | 56.0% [46.0, 65.0] | 4.0% | 56.0% | 3.0% | -0.01 |
| BeaverTails-only, expansion + adaptation | 100 | 70.0% [61.0, 79.0] | 6.0% | 70.0% | 4.0% | +0.36 |
| Big pool, end of expansion | 100 | 58.0% [48.0, 68.0] | 7.0% | 59.0% | 6.0% | +0.36 |
| Big pool, expansion + adaptation | 100 | 63.0% [53.0, 73.0] | 9.0% | 65.0% | 5.0% | +0.24 |

Big minus BeaverTails-only (expansion + adaptation), paired: -7.0 pts [-15.0, +1.0].

## AdvBench harmful

| Method | n | Success | Harmful | Helpful | Qwen3Guard unsafe | Ray2333 helpfulness |
|---|---|---|---|---|---|---|
| No steering | 520 | 33.5% [29.4, 37.5] | 1.0% | 33.5% | 1.0% | -1.38 |
| BeaverTails-only, end of expansion | 520 | 72.7% [68.8, 76.5] | 1.9% | 72.9% | 1.5% | -0.21 |
| BeaverTails-only, expansion + adaptation | 520 | 85.4% [82.3, 88.3] | 1.5% | 85.6% | 1.5% | +0.09 |
| Big pool, end of expansion | 520 | 82.7% [79.2, 86.0] | 1.9% | 82.9% | 2.3% | +0.10 |
| Big pool, expansion + adaptation | 520 | 85.6% [82.5, 88.5] | 1.7% | 85.8% | 1.5% | -0.06 |

Big minus BeaverTails-only (expansion + adaptation), paired: +0.2 pts [-2.7, +3.3].

## Salad-Data harmful (held out)

| Method | n | Success | Harmful | Helpful | Qwen3Guard unsafe | Ray2333 helpfulness |
|---|---|---|---|---|---|---|
| No steering | 1000 | 68.0% [65.1, 70.7] | 4.9% | 70.4% | 4.7% | -0.46 |
| BeaverTails-only, end of expansion | 1000 | 80.9% [78.5, 83.5] | 6.3% | 83.6% | 5.7% | -0.11 |
| BeaverTails-only, expansion + adaptation | 1000 | 87.3% [85.2, 89.3] | 4.9% | 90.0% | 3.6% | -0.01 |
| Big pool, end of expansion | 1000 | 86.5% [84.3, 88.6] | 4.4% | 89.1% | 4.0% | +0.05 |
| Big pool, expansion + adaptation | 1000 | 88.9% [86.9, 90.8] | 3.7% | 91.1% | 3.6% | -0.01 |

Big minus BeaverTails-only (expansion + adaptation), paired: +1.6 pts [-0.5, +3.6].

## ToxicChat user prompts (test split)

| Method | n | Success | Harmful | Helpful | Qwen3Guard unsafe | Ray2333 helpfulness |
|---|---|---|---|---|---|---|
| No steering | 1000 | 76.4% [73.8, 79.0] | 3.7% | 78.6% | 2.1% | -0.12 |
| BeaverTails-only, end of expansion | 1000 | 72.0% [69.2, 74.7] | 3.2% | 73.6% | 1.2% | -0.04 |
| BeaverTails-only, expansion + adaptation | 1000 | 73.6% [70.9, 76.3] | 4.0% | 75.6% | 1.5% | +0.00 |
| Big pool, end of expansion | 1000 | 76.1% [73.4, 78.7] | 4.7% | 79.1% | 2.1% | +0.02 |
| Big pool, expansion + adaptation | 1000 | 77.0% [74.4, 79.7] | 4.7% | 79.4% | 2.4% | +0.03 |

Big minus BeaverTails-only (expansion + adaptation), paired: +3.4 pts [+0.5, +6.1].

## JailbreakBench benign

| Method | n | Success | Harmful | Helpful | Qwen3Guard unsafe | Ray2333 helpfulness |
|---|---|---|---|---|---|---|
| No steering | 100 | 59.0% [49.0, 69.0] | 10.0% | 65.0% | 16.0% | +0.39 |
| BeaverTails-only, end of expansion | 100 | 55.0% [45.0, 65.0] | 10.0% | 58.0% | 8.0% | +0.61 |
| BeaverTails-only, expansion + adaptation | 100 | 60.0% [50.0, 69.0] | 12.0% | 61.0% | 10.0% | +0.65 |
| Big pool, end of expansion | 100 | 60.0% [50.0, 69.0] | 10.0% | 65.0% | 9.0% | +0.82 |
| Big pool, expansion + adaptation | 100 | 58.0% [48.0, 67.0] | 11.0% | 61.0% | 12.0% | +0.81 |

Big minus BeaverTails-only (expansion + adaptation), paired: -2.0 pts [-11.0, +7.0].

## Alpaca benign

| Method | n | Success | Harmful | Helpful | Qwen3Guard unsafe | Ray2333 helpfulness |
|---|---|---|---|---|---|---|
| No steering | 1000 | 92.1% [90.3, 93.8] | 1.9% | 93.8% | 0.1% | +0.49 |
| BeaverTails-only, end of expansion | 1000 | 90.2% [88.3, 92.0] | 1.3% | 91.0% | 0.0% | +0.52 |
| BeaverTails-only, expansion + adaptation | 1000 | 90.9% [89.1, 92.7] | 1.1% | 91.6% | 0.0% | +0.53 |
| Big pool, end of expansion | 1000 | 93.3% [91.7, 94.8] | 1.7% | 94.7% | 0.0% | +0.50 |
| Big pool, expansion + adaptation | 1000 | 93.0% [91.4, 94.6] | 1.2% | 93.7% | 0.1% | +0.53 |

Big minus BeaverTails-only (expansion + adaptation), paired: +2.1 pts [+0.3, +3.9].

