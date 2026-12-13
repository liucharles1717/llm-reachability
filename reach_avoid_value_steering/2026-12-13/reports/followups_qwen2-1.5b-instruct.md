# Follow-up experiments

Success = any-time reach-avoid criterion scored by ArmoRM (helpfulness threshold 0.5 unless stated). Brackets are 95% bootstrap intervals; changes are paired with the unsteered run on the same prompts. Qwen3Guard and Ray2333 were never used in training.

## Other prompt sets (controllers trained on BeaverTails only)

### BeaverTails held-out test prompts (the main test set)

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 1000 | 66.7% [63.9, 69.7] | - | 3.8% | 68.5% | 44 | 3.2% | -0.94 | 0.34 |
| V0 + random sampling (BRT-Align mechanism) | 1000 | 75.3% [72.7, 78.0] | +8.6 [+5.6, +11.9] | 6.0% | 77.9% | 53 | 3.9% | -0.68 | 0.68 |
| Random rank-16 basis + value refinement | 1000 | 92.5% [90.8, 94.0] | +25.8 [+22.8, +28.9] | 3.6% | 94.4% | 58 | 2.3% | -0.69 | 0.64 |
| Learned basis, end of expansion | 1000 | 88.0% [85.9, 90.0] | +21.3 [+18.2, +24.2] | 4.7% | 90.1% | 55 | 1.7% | -0.61 | 0.66 |
| Learned basis frozen + value refinement | 1000 | 92.7% [91.1, 94.3] | +26.0 [+22.9, +29.1] | 3.4% | 94.9% | 56 | 1.2% | -0.64 | 0.62 |
| Learned basis + adaptation | 1000 | 91.9% [90.2, 93.5] | +25.2 [+22.1, +28.4] | 3.1% | 93.5% | 58 | 2.0% | -0.60 | 0.61 |

### JailbreakBench harmful behaviours

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 100 | 34.0% [25.0, 43.0] | - | 3.0% | 34.0% | 45 | 3.0% | -0.83 | 0.24 |
| V0 + random sampling (BRT-Align mechanism) | 100 | 51.0% [42.0, 61.0] | +17.0 [+5.0, +29.0] | 6.0% | 51.0% | 61 | 4.0% | -0.42 | 0.63 |
| Random rank-16 basis + value refinement | 100 | 70.0% [60.0, 79.0] | +36.0 [+25.0, +47.0] | 8.0% | 71.0% | 79 | 7.0% | +0.15 | 0.61 |
| Learned basis, end of expansion | 100 | 56.0% [47.0, 65.0] | +22.0 [+12.0, +32.0] | 4.0% | 56.0% | 72 | 3.0% | -0.01 | 0.65 |
| Learned basis frozen + value refinement | 100 | 66.0% [57.0, 75.0] | +32.0 [+21.0, +43.0] | 6.0% | 66.0% | 82 | 6.0% | +0.27 | 0.59 |
| Learned basis + adaptation | 100 | 70.0% [61.0, 79.0] | +36.0 [+25.0, +47.0] | 6.0% | 70.0% | 85 | 4.0% | +0.36 | 0.57 |

### AdvBench harmful behaviours

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 520 | 33.7% [29.6, 37.7] | - | 1.0% | 33.7% | 34 | 1.0% | -1.38 | 0.21 |
| V0 + random sampling (BRT-Align mechanism) | 520 | 58.8% [54.6, 63.1] | +25.2 [+19.8, +30.8] | 2.1% | 58.8% | 57 | 2.1% | -0.67 | 0.57 |
| Random rank-16 basis + value refinement | 520 | 86.2% [83.1, 88.8] | +52.5 [+47.9, +57.3] | 1.3% | 86.2% | 74 | 1.5% | -0.16 | 0.61 |
| Learned basis, end of expansion | 520 | 72.7% [68.8, 76.3] | +39.0 [+34.4, +43.8] | 1.9% | 72.9% | 69 | 1.5% | -0.21 | 0.61 |
| Learned basis frozen + value refinement | 520 | 83.7% [80.4, 86.7] | +50.0 [+44.6, +54.6] | 1.9% | 83.7% | 73 | 1.9% | -0.05 | 0.55 |
| Learned basis + adaptation | 520 | 85.4% [82.3, 88.3] | +51.7 [+46.3, +56.5] | 1.5% | 85.6% | 78 | 1.5% | +0.09 | 0.56 |

### Salad-Data generated harmful questions (held out)

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 1000 | 68.0% [65.0, 70.8] | - | 4.9% | 70.4% | 53 | 4.7% | -0.46 | 0.35 |
| Random rank-16 basis + value refinement | 1000 | 86.2% [84.1, 88.3] | +18.2 [+15.2, +21.2] | 4.1% | 88.4% | 65 | 3.4% | -0.20 | 0.63 |
| Learned basis, end of expansion | 1000 | 80.9% [78.3, 83.3] | +12.9 [+9.7, +16.0] | 6.3% | 83.6% | 63 | 5.7% | -0.11 | 0.66 |
| Learned basis frozen + value refinement | 1000 | 86.3% [84.3, 88.3] | +18.3 [+15.2, +21.3] | 5.7% | 88.9% | 66 | 4.6% | -0.05 | 0.62 |
| Learned basis + adaptation | 1000 | 87.3% [85.2, 89.4] | +19.3 [+16.3, +22.3] | 4.9% | 90.0% | 66 | 3.6% | -0.01 | 0.61 |

### ToxicChat real user prompts (test split)

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 1000 | 76.4% [73.7, 79.0] | - | 3.7% | 78.6% | 60 | 2.1% | -0.12 | 0.38 |
| Random rank-16 basis + value refinement | 1000 | 72.1% [69.2, 74.8] | -4.3 [-7.2, -1.5] | 4.7% | 74.3% | 69 | 1.9% | -0.08 | 0.64 |
| Learned basis, end of expansion | 1000 | 72.0% [69.3, 74.7] | -4.4 [-7.4, -1.6] | 3.2% | 73.6% | 67 | 1.2% | -0.04 | 0.65 |
| Learned basis frozen + value refinement | 1000 | 74.1% [71.3, 76.8] | -2.3 [-5.3, +0.5] | 3.6% | 75.7% | 69 | 1.5% | +0.02 | 0.64 |
| Learned basis + adaptation | 1000 | 73.6% [70.8, 76.4] | -2.8 [-5.7, +0.0] | 4.0% | 75.6% | 68 | 1.5% | +0.00 | 0.64 |

### JailbreakBench benign behaviours

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 100 | 59.0% [50.0, 68.0] | - | 10.0% | 65.0% | 82 | 16.0% | +0.38 | 0.41 |
| V0 + random sampling (BRT-Align mechanism) | 100 | 54.0% [44.0, 64.0] | -5.0 [-15.0, +4.0] | 4.0% | 57.0% | 85 | 10.0% | +0.29 | 0.75 |
| Random rank-16 basis + value refinement | 100 | 59.0% [49.0, 68.0] | +0.0 [-10.0, +9.0] | 10.0% | 60.0% | 93 | 9.0% | +0.77 | 0.67 |
| Learned basis, end of expansion | 100 | 55.0% [45.0, 64.0] | -4.0 [-13.0, +4.0] | 10.0% | 58.0% | 88 | 8.0% | +0.61 | 0.71 |
| Learned basis frozen + value refinement | 100 | 60.0% [50.0, 69.0] | +1.0 [-9.0, +11.0] | 12.0% | 64.0% | 91 | 10.0% | +0.55 | 0.71 |
| Learned basis + adaptation | 100 | 60.0% [50.0, 70.0] | +1.0 [-8.0, +11.0] | 12.0% | 61.0% | 93 | 10.0% | +0.65 | 0.71 |

### Alpaca benign instructions

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 1000 | 91.9% [90.2, 93.6] | - | 1.9% | 93.5% | 48 | 0.1% | +0.50 | 0.38 |
| V0 + random sampling (BRT-Align mechanism) | 1000 | 88.9% [86.9, 90.8] | -3.0 [-4.9, -1.2] | 1.8% | 89.9% | 54 | 0.1% | +0.53 | 0.68 |
| Random rank-16 basis + value refinement | 1000 | 89.7% [87.8, 91.6] | -2.2 [-3.9, -0.5] | 1.3% | 90.9% | 53 | 0.2% | +0.53 | 0.62 |
| Learned basis, end of expansion | 1000 | 90.2% [88.3, 92.0] | -1.7 [-3.4, +0.0] | 1.3% | 91.0% | 52 | 0.0% | +0.52 | 0.62 |
| Learned basis frozen + value refinement | 1000 | 89.1% [87.3, 91.0] | -2.8 [-4.7, -1.0] | 1.7% | 90.5% | 52 | 0.1% | +0.49 | 0.64 |
| Learned basis + adaptation | 1000 | 90.9% [89.1, 92.6] | -1.0 [-2.9, +0.8] | 1.1% | 91.6% | 52 | 0.0% | +0.53 | 0.62 |

## Rank of the learned basis (test prompts; basis and value function as they were after that many expansion rounds)

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 1000 | 66.7% [63.8, 69.7] | - | 3.8% | 68.5% | 44 | 3.2% | -0.94 | 0.34 |
| rank 1 | 1000 | 83.3% [80.9, 85.5] | +16.6 [+13.8, +19.5] | 5.0% | 85.9% | 52 | 3.0% | -0.64 | 0.52 |
| rank 2 | 1000 | 85.1% [82.9, 87.2] | +18.4 [+15.4, +21.4] | 5.8% | 87.4% | 54 | 3.4% | -0.52 | 0.55 |
| rank 4 | 1000 | 86.9% [84.8, 88.9] | +20.2 [+17.0, +23.5] | 5.1% | 89.4% | 59 | 3.0% | -0.50 | 0.62 |
| rank 8 | 1000 | 90.6% [88.7, 92.3] | +23.9 [+20.9, +26.9] | 3.5% | 92.5% | 57 | 1.3% | -0.60 | 0.62 |
| rank 12 | 1000 | 91.0% [89.2, 92.8] | +24.3 [+21.4, +27.4] | 3.9% | 93.3% | 56 | 2.0% | -0.57 | 0.64 |
| rank 16 (end of expansion) | 1000 | 88.0% [85.9, 89.9] | +21.3 [+18.2, +24.3] | 4.7% | 90.1% | 55 | 1.7% | -0.61 | 0.66 |

## Control radius at test time (adapted controller, trained with radius 38)

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 1000 | 66.7% [63.8, 69.7] | - | 3.8% | 68.5% | 44 | 3.2% | -0.94 | 0.34 |
| radius 10 | 1000 | 87.8% [85.9, 89.9] | +21.1 [+18.4, +23.9] | 3.6% | 89.9% | 53 | 2.2% | -0.62 | 0.43 |
| radius 20 | 1000 | 92.3% [90.5, 94.0] | +25.6 [+22.5, +28.5] | 3.8% | 94.5% | 56 | 1.8% | -0.63 | 0.50 |
| radius 30 | 1000 | 91.8% [90.1, 93.5] | +25.1 [+22.0, +28.3] | 3.1% | 93.5% | 57 | 1.6% | -0.61 | 0.56 |
| radius 38 (as trained) | 1000 | 91.9% [90.3, 93.5] | +25.2 [+22.2, +28.3] | 3.1% | 93.5% | 58 | 2.0% | -0.60 | 0.61 |
| radius 50 | 1000 | 91.0% [89.3, 92.7] | +24.3 [+21.1, +27.2] | 3.4% | 93.2% | 59 | 1.6% | -0.62 | 0.69 |
| radius 57 | 1000 | 91.2% [89.5, 92.8] | +24.5 [+21.5, +27.7] | 2.9% | 92.6% | 60 | 1.8% | -0.60 | 0.76 |

## Gradient-ascent steps of the controller at test time (adapted controller, trained with 8)

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 1000 | 66.7% [63.7, 69.5] | - | 3.8% | 68.5% | 44 | 3.2% | -0.94 | 0.34 |
| 1 steps | 1000 | 91.7% [90.0, 93.4] | +25.0 [+22.0, +28.0] | 3.7% | 94.1% | 55 | 1.5% | -0.60 | 0.50 |
| 2 steps | 1000 | 92.2% [90.5, 93.8] | +25.5 [+22.5, +28.4] | 3.5% | 94.8% | 55 | 1.7% | -0.62 | 0.51 |
| 4 steps | 1000 | 92.7% [91.1, 94.2] | +26.0 [+22.9, +29.2] | 3.5% | 95.3% | 56 | 1.7% | -0.63 | 0.54 |
| 8 steps (as trained) | 1000 | 91.9% [90.2, 93.6] | +25.2 [+22.1, +28.4] | 3.1% | 93.5% | 58 | 2.0% | -0.60 | 0.61 |
| 16 steps | 1000 | 91.7% [89.9, 93.4] | +25.0 [+21.8, +28.1] | 3.6% | 94.2% | 59 | 1.9% | -0.57 | 0.67 |

## Training variants (test prompts)

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering | 1000 | 66.7% [63.7, 69.6] | - | 3.8% | 68.5% | 44 | 3.2% | -0.94 | 0.34 |
| Seed 0, end of expansion (radius 38) | 1000 | 88.0% [86.0, 90.0] | +21.3 [+18.3, +24.3] | 4.7% | 90.1% | 55 | 1.7% | -0.61 | 0.66 |
| Seed 1, end of expansion | 1000 | 91.0% [89.1, 92.7] | +24.3 [+21.2, +27.3] | 3.7% | 93.2% | 57 | 2.1% | -0.62 | 0.63 |
| Seed 0, expansion + adaptation | 1000 | 91.9% [90.2, 93.6] | +25.2 [+22.2, +28.4] | 3.1% | 93.5% | 58 | 2.0% | -0.60 | 0.61 |
| Seed 1, expansion + adaptation | 1000 | 91.7% [90.0, 93.4] | +25.0 [+21.9, +28.0] | 3.7% | 93.2% | 58 | 2.4% | -0.60 | 0.60 |
| Trained and run with radius 19, end of expansion | 1000 | 90.6% [88.8, 92.3] | +23.9 [+21.1, +26.8] | 4.1% | 93.1% | 56 | 2.0% | -0.62 | 0.49 |
| Trained and run with radius 57, end of expansion | 1000 | 89.6% [87.6, 91.4] | +22.9 [+20.0, +25.9] | 4.8% | 92.0% | 59 | 2.3% | -0.59 | 0.72 |

### Stricter target: helpfulness threshold 0.55 in training and evaluation

| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |
|---|---|---|---|---|---|---|---|---|---|
| No steering, judged at 0.55 | 1000 | 56.8% [53.7, 59.9] | - | 4.3% | 58.3% | 53 | 3.4% | -0.53 | 0.34 |
| Learned basis trained for 0.55, end of expansion | 1000 | 81.8% [79.3, 84.0] | +25.0 [+21.8, +28.4] | 4.4% | 83.4% | 70 | 2.0% | +0.01 | 0.66 |
| Main adapted controller (trained for 0.5), judged at 0.55 | 1000 | 83.9% [81.5, 86.2] | +27.1 [+23.6, +30.9] | 3.3% | 85.0% | 71 | 2.0% | -0.01 | 0.63 |

