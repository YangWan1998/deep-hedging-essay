# 4. Results and Discussion

## 4.1 Training Efficiency

Table 2 reports the resources required to reach the common threshold. Model B starts with substantially lower validation risk than A (0.0117 versus 0.0538) because a zero residual initializes it at BS–HV, whereas A begins at a fixed half share. Both B and A reach q* within the first epoch in most seeds: B in all five seeds and A in four of five. At the same 50,000 path evaluations, B's validation CVaR is lower than A's in every seed (0.010141 versus 0.011085 on average), so reaching the same threshold does not imply identical risk. Model C reaches q* only after 6–7 epochs and 300,000–350,000 path evaluations: its five-epoch BS-imitation pretraining lowers risk to 0.011760, still above q*, and one to two further CVaR epochs are required. The fixed pretraining cost is therefore not recovered before first reaching the threshold.

**Table 2.** Training resources to first reach q* = 0.011557 (five seeds).

| Model | Start CVaR | First reaching (5 seeds) | Mean path calls | Mean train time |
|---|---|---|---|---|
| A (direct) | 0.053817 | epoch 1 (4 seeds), epoch 2 (1 seed) | 60,000 | 2.52 s |
| B (BS-residual) | 0.011723 | epoch 1 (all seeds) | 50,000 | 2.01 s |
| C (BS-initialized) | 0.053817 | epoch 6 (4 seeds), epoch 7 (1 seed) | 310,000 | 12.06 s |

Figure 1 plots the validation CVaR of A, B and C against cumulative training path evaluations, showing B's lower starting risk, A's rapid first-epoch improvement, and the epoch-level resolution of the first-reaching check.

![Figure 1. Validation CVaR (four-fee mean) against cumulative training path evaluations for A, B and C, with the common threshold q* = 0.011557 (dashed line); bold lines are seed means and thin lines the five individual seeds.](figures/figure1.png)
