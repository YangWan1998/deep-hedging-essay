## 4.2 Hedging Risk Across Fee Levels

Table 3 reports terminal-risk CVaR on the shared 30%-volatility test set. Every learned policy is worse than the two classical benchmarks at every fee rate: at zero cost the learned CVaRs span 0.037–0.042, against 0.0295 for BS–HV and the no-transaction band. The 20%-to-30% volatility shift drives this outcome. Historical volatility adapts to the 30% market, so BS–HV holds a near-correct delta, whereas the learned adjustments were optimised for 20% paths and do not transfer. Within the learned models the BS-residual structure helps. Model B achieves a lower mean CVaR than A at all four fee rates, with relative reductions of 1.77% to 3.88% and a paired-bootstrap interval for the five-seed mean difference that excludes zero at every rate. The improvement is uniform across seeds at zero and 1 bps (five of five seeds), but at 5 and 10 bps only three of five seeds favour B. B also shows a lower cross-seed standard deviation than A at every fee rate, suggesting that the residual anchor stabilises training in addition to lowering average risk, though five seeds are too few to attribute this to a mechanism. GRU model E is the best learned policy (0.0375), and model C, which reverts to a direct policy after BS imitation, is the worst (0.0420). CVaR rises with the fee rate for every policy.

**Table 3.** CVaR on the 30% test set (learned policies: five-seed mean; classical policies computed once on the same paths).

| Policy | 0 bps | 1 bps | 5 bps | 10 bps |
|---|---|---|---|---|
| BS–HV | 0.02947 | 0.02979 | 0.03112 | 0.03281 |
| No-transaction band | 0.02946 | 0.02975 | 0.03096 | 0.03265 |
| A (direct MLP) | 0.04002 | 0.04020 | 0.04030 | 0.04137 |
| B (BS-residual) | 0.03850 | 0.03878 | 0.03874 | 0.04064 |
| C (BS-initialized) | 0.04197 | 0.04225 | 0.04251 | 0.04348 |
| D (return-window MLP) | 0.03914 | 0.03951 | 0.04047 | 0.04213 |
| E (GRU residual) | 0.03745 | 0.03780 | 0.03912 | 0.04062 |

Three extensions, proposed after Table 3 was obtained, isolate how much of B's shortfall under the shift is removed by (i) re-expressing the same information, (ii) widening the training market, and (iii) retaining more history. They are evaluated on two new hold-out sets that were not used to form the methods; Table 4 reports the 30% set and Table 5 the 20% set.

Re-expressing the same inputs (B_scale) gives only a small average improvement on the 30% set — 2.4%, 2.9% and 4.4% lower CVaR at 0, 5 and 10 bps, with paired-bootstrap intervals excluding zero — while the 20% risk is numerically indistinguishable (absolute differences near 0.00003). The 30% improvement is not uniform across seeds: three of five improve at zero cost. Input representation alone therefore accounts for little of the shortfall.

Training on the 15%/20%/25% mixture (B_mix) has the clearest effect. On the 30% set B_mix lowers B's CVaR by about 20% at every fee rate; on the 20% set it raises B's CVaR by about 19% at zero cost and about 12% at 5 and 10 bps, all five seeds agreeing on the sign. The network therefore trades in-distribution specialisation for out-of-distribution robustness.

The extended-window rule, which uses all returns observed so far instead of only the latest 20, is the best classical policy on the 30% set at zero cost (0.02913 versus 0.02946 for BS–HV, interval excluding zero), while the 0.75 interpolation is marginally better at 5 and 10 bps. On the 20% set its advantage over BS–HV is small and not significant, and at 10 bps it is slightly worse. In this study's constant-volatility GBM, retaining more history modestly reduces tail risk in the 30% market; whether this carries to real markets is left to the historical validation.

**Table 4.** CVaR on the new 30% hold-out set (learned policies: five-seed mean; classical policies computed once on the same paths).

| Policy | 0 bps | 1 bps | 5 bps | 10 bps |
|---|---|---|---|---|
| Extended-window delta | 0.02913 | 0.02947 | 0.03083 | 0.03256 |
| 0.75 interpolation | 0.02914 | 0.02947 | 0.03081 | 0.03253 |
| BS–HV | 0.02946 | 0.02978 | 0.03109 | 0.03276 |
| No-transaction band | 0.02950 | 0.02979 | 0.03099 | 0.03276 |
| B_mix | 0.03077 | 0.03110 | 0.03187 | 0.03326 |
| B_scale | 0.03750 | 0.03786 | 0.03762 | 0.03888 |
| B | 0.03843 | 0.03872 | 0.03875 | 0.04067 |

**Table 5.** CVaR on the new 20% hold-out set (learned policies: five-seed mean; classical policies computed once on the same paths).

| Policy | 0 bps | 1 bps | 5 bps | 10 bps |
|---|---|---|---|---|
| B | 0.00862 | 0.00890 | 0.01003 | 0.01143 |
| B_scale | 0.00859 | 0.00886 | 0.01000 | 0.01140 |
| B_mix | 0.01027 | 0.01041 | 0.01125 | 0.01278 |
| 0.75 interpolation | 0.01041 | 0.01074 | 0.01208 | 0.01381 |
| Extended-window delta | 0.01043 | 0.01077 | 0.01213 | 0.01388 |
| BS–HV | 0.01053 | 0.01085 | 0.01215 | 0.01383 |
| No-transaction band | 0.01054 | 0.01083 | 0.01202 | 0.01355 |

Taken together, on the new 30% hold-out set at zero cost mixed-volatility training lowers B's CVaR from 0.03843 to 0.03077, narrowing its gap to BS–HV (0.02946) from about 30.4% to 4.4%, while the same change raises B's CVaR on the new 20% hold-out set from 0.00862 to 0.01027.
