# Black–Scholes Guidance for Neural Hedging under Transaction Costs and Volatility Estimation Error

*Author Name (to be confirmed)*
*Department, Affiliation, City, Country, Postal Code (to be confirmed)*
*Email (to be confirmed)*

**Abstract.** *To be written after experimental results are available.*

**Keywords.** *To be written after experimental results are available.*

# 1. Introduction

Black and Scholes [1] provide a classical benchmark for option pricing and delta hedging. With discrete rebalancing, frequent adjustment to an estimated delta incurs transaction costs, while volatility-estimation noise can influence trading decisions. Deep hedging [2] optimizes trading policies against terminal profit-and-loss risk under market frictions. Related work investigates no-transaction-band architectures [3] and hedging under parameter uncertainty [4]. Qiao and Wan [5] report improvements from learning adjustments to the implied Black–Scholes delta under a one-step squared-error objective, and subsequent work examines multi-period residual hedging with transaction costs [6].

This study examines three questions under rolling 20-day historical volatility estimation, daily rebalancing opportunities and proportional transaction costs. First, with identical observable feature types and maximum training budgets, how many complete-path evaluations and how much training time do direct MLP A, BS-residual MLP B and BS-initialized MLP C require to reach a common validation CVaR [7]? Model C helps assess the contribution of the starting policy. Second, after training at 20% volatility, how do policies compare in CVaR, mean net profit and loss, and turnover on common 30%-volatility test paths, and how does the value of the BS adjustment vary with costs? D and GRU model E [8] follow the same testing protocol. Third, how does performance differ when initial historical volatility estimates are low or high relative to generator volatility? B–D comparisons assess additional historical inputs, while D–E comparisons assess sequence encoding using the same ordered 20-day return window. A paired-history test varies initial histories while holding subsequent prices fixed. An explicit-volatility-input ablation provides a supplementary comparison. Historical market-data validation will supplement the simulation evidence.

# 2. Market, Hedging Policies and Training Objective

## 2.1 Market and Observable Inputs

The study considers a short, cash-settled European call with initial underlying price and strike \(S_0=K=100\). There are \(N=30\) daily trading intervals of length \(\Delta t=1/252\) years, giving maturity \(T=N\Delta t\). Interest rates and the underlying drift are zero. Prices follow an exactly discretised geometric Brownian motion, with daily log returns

\[
r_t=\log\frac{S_t}{S_{t-1}}
=
\left(\mu-\frac12\sigma^2\right)\Delta t
+\sigma\sqrt{\Delta t}\,Z_t,
\qquad
\mu=0,\quad Z_t\overset{\mathrm{iid}}{\sim}N(0,1).
\] (1)

Generator volatility is 20% for training and validation and 30% for testing. Each sample contains 51 prices, covering 20 pre-hedging returns and 30 hedging-period returns, with the initial decision price normalised to 100. The split's generator volatility applies to both the pre-hedging history and subsequent prices.

At decision dates \(t=0,\ldots,N-1\), remaining maturity is \(\tau_t=(N-t)\Delta t\). Historical volatility is estimated from the latest 20 available returns,

\[
\widehat{\sigma}_t
=
\sqrt{252}
\left[
\frac1{19}
\sum_{i=t-19}^{t}(r_i-\bar r_t)^2
\right]^{1/2},
\qquad
\bar r_t=\frac1{20}\sum_{i=t-19}^{t}r_i.
\] (2)

The BS–HV delta \(\widehat{\Delta}_t\) is computed using \(\widehat{\sigma}_t\) and \(\tau_t\). Models A, B and C receive the same six feature types,

\[
o_t=
\left(
\log(S_t/K),\,
\tau_t/T,\,
h_{t-1},\,
\widehat{\sigma}_t,\,
10^4c,\,
\widehat{\Delta}_t
\right),
\] (3)

where \(h_{t-1}\) is each policy's own previous holding and \(c\) is the one-way proportional transaction cost rate. Models D and E additionally receive the same chronologically ordered return window. Generator volatility is reserved for simulation and diagnostics. Estimation errors arise naturally from the finite history.

Training-set means and standard deviations are used to standardise log-moneyness, historical volatility and the input delta. These parameters remain fixed for validation and testing. Remaining maturity fraction, previous holdings and fee rates retain their natural units. The transformed base input is denoted by \(\widetilde{o}_t\). D and E use identical return-window preprocessing, specified in Section 3.

## 2.2 Classical and Learned Policies

All strategies start with zero shares and maintain holdings in \([0,1]\). BS–HV holds \(\widehat{\Delta}_t\). A cost-sensitive baseline retains the previous holding inside a band around this delta and otherwise trades to the nearest boundary. Band boundaries are restricted to \([0,1]\), and the width is selected separately for each fee rate using validation CVaR.

Model A directly predicts holdings,

\[
h_t^{A}=\operatorname{clip}
\bigl(f_\theta(\widetilde{o}_t),0,1\bigr),
\]

whereas model B predicts a signed adjustment,

\[
h_t^{B}=\operatorname{clip}
\bigl(\widehat{\Delta}_t+
u_\theta(\widetilde{o}_t),0,1\bigr).
\]

The added delta remains in unscaled share units, so a zero adjustment recovers BS–HV. Each learned model has its own parameters. The specified architectures are summarised in Table 1.

**Table 1.** Learned policy architectures and outputs.

| Model | Architecture | Output |
|---|---|---|
| A: Direct MLP | 6 → 64 → 64 → 1 | Target holding |
| B: BS-residual MLP | 6 → 64 → 64 → 1 | Signed BS adjustment |
| C: BS-initialized MLP | Same as A | Target holding |
| D: Return-window MLP | 26 → 55 → 55 → 1 | Signed BS adjustment |
| E: GRU residual | Single-layer GRU, hidden size 32, then 38 → 32 → 1 | Signed BS adjustment |

Direct outputs are initialized near 0.5 shares and residual outputs near zero. Model C first imitates BS–HV using supervised holding labels for at most five epochs, then optimizes terminal CVaR using its own holding trajectory. Pretraining counts towards its total training budget. Holding labels are used only during C's pretraining.

Model D concatenates the six base inputs with 20 returns in chronological order. Model E encodes the same returns with a GRU whose hidden state starts at zero for every window. Its final 32-dimensional state is concatenated with the six base inputs. MLP hidden layers use ReLU and output heads are linear. The GRU uses standard sigmoid gates and a hyperbolic-tangent candidate activation [8].

A supplementary B variant is retrained without the explicit historical-volatility input while retaining the BS–HV delta, assessing the incremental value of that explicit feature.

## 2.3 Portfolio Accounting and Training Objective

All simulated strategies receive the same premium \(p_0\), calculated using the BS formula at 20% volatility, including in the 30% test market. Borrowing and lending occur at zero interest. With \(h_{-1}=0\), terminal net profit and loss is

\[
\Pi
=
p_0-(S_N-K)^+
+\sum_{t=0}^{N-1}h_t(S_{t+1}-S_t)-C_N,
\] (4)

where

\[
C_N
=
c\left[
\sum_{t=0}^{N-1}S_t|h_t-h_{t-1}|
+S_N|h_{N-1}|
\right].
\] (5)

Holding \(h_t\) shares generates the next interval's stock gain. Changing the holding incurs a cost proportional to traded notional. Equation (5) includes initial acquisition, subsequent rebalancing and terminal liquidation. Accounting uses original prices and holdings in share units.

The normalised terminal loss is \(L_{\theta,c}=-\Pi/S_0\). Using the CVaR optimization representation [7], the objective for a batch \(\mathcal B\) of complete paths at fee rate \(c\) is

\[
\widehat J_c(\theta,w_c)
=
w_c+
\frac{1}{(1-\alpha)|\mathcal B|}
\sum_{j\in\mathcal B}
\left(L_{\theta,c}^{(j)}-w_c\right)^+,
\qquad \alpha=0.95.
\] (6)

Within each learned model, policy parameters are shared across \(\mathcal C=\{0,\;0.0001,\;0.0005,\;0.001\}\), corresponding to 0, 1, 5 and 10 basis points. Each rate has a separate trainable threshold \(w_c\). The overall target is

\[
\min_\theta
\frac14\sum_{c\in\mathcal C}
\operatorname{CVaR}_{0.95}(L_{\theta,c}).
\] (7)

Complete-path IDs are shuffled between epochs, while dates within each path retain their order. Each batch uses one fixed fee rate, with rates cycled evenly. The same policy parameters are used across all 30 decisions, and each decision uses only information available at that date. After settlement, the batch objective is backpropagated once, preserving the dependence of subsequent holdings and costs on earlier decisions. Validation and testing freeze network parameters while updating historical estimates and holdings along each path.

# 3. Experimental Design and Evaluation

## 3.1 Data Splits, Tuning and Training Budgets

This study simulates 50,000 training, 10,000 validation, and 20,000 test paths, with generator volatility 20%, 20%, and 30%, respectively. The splits are generated independently and shared by all policies, and standardization is fitted on the training set only. Four one-way fee rates C = {0, 0.0001, 0.0005, 0.001} are used. One epoch shuffles the 50,000 training paths and processes them once; each batch uses a single fee rate, with the four rates cycled evenly. A validation pass evaluates the full 10,000-path validation set at all four rates, i.e. 40,000 path–fee evaluations, and is reported separately from training. For each model, six configurations (learning rates 0.0001, 0.0003, 0.001 with batch sizes 256 and 1024) are tuned for at most 20 epochs. Formal training then runs five initialization seeds for at most 50 epochs with early stopping after five epochs without validation improvement. Model C first imitates BS–HV for five supervised epochs and then optimizes CVaR for at most 15 further epochs in tuning and 45 in formal training. The no-transaction band selects its width from seven candidates per fee rate on the validation set; the common RQ1 threshold q* is the equal-weighted mean of the four resulting validation CVaRs (q* = 0.011557).

## 3.2 Comparisons and Uncertainty

Three primary comparisons answer the research questions, with several supplementary comparisons. RQ1 compares the training resources required for A, B and C to reach q*. RQ2 freezes all models and evaluates them on the shared 20,000 test paths at each fee rate, reporting CVaR, mean net profit and loss, and turnover. RQ3 groups test paths by their initial historical volatility and, at 5 bps, re-runs A, B and BS–HV with an alternative 20-day history on the same future prices. The comparisons B–D, D–E and the explicit-HV ablation isolate the value of additional historical inputs, sequence encoding, and the explicit volatility feature. Uncertainty from initialization is reported as the spread across five seeds; sampling uncertainty within a seed is estimated by 2,000 paired bootstrap resamples of path identifiers with 95% percentile intervals.

## 3.3 Historical Validation

Frozen models are additionally replayed on real index data, computing historical volatility from the preceding 20 returns and treating the option as hypothetical. When authorized option quotes are available, the same rules select near-the-money contracts and compare BS–HV with BS–IV. Overlapping 30-day windows are handled by calendar-date blocks rather than independent paths.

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

## 4.2 Hedging Risk Across Fee Levels

*To be written after B8 (RQ2).*

## 4.3 Sensitivity to Starting History

*To be written after B9 (RQ3).*

## 4.4 Historical Validation

*To be written after X1 (real data).*

# 5. Conclusion

*To be written after all results are available.*

# References

*Provisional list (final numbering and Word formatting at W7).*
