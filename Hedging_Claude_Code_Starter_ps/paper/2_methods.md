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
\tag{1}
\]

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
\tag{2}
\]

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
\tag{3}
\]

where \(h_{t-1}\) is each policy's own previous holding and \(c\) is the one-way proportional transaction cost rate. Models D and E additionally receive the same chronologically ordered return window. Generator volatility is reserved for simulation and diagnostics. Estimation errors arise naturally from the finite history.

Training-set means and standard deviations are used to standardise log-moneyness, historical volatility and the input delta. These parameters remain fixed for validation and testing. Remaining maturity fraction, previous holdings and fee rates retain their natural units. The transformed base input is denoted by \(\widetilde{o}_t\). D and E use identical return-window preprocessing, specified in Section 3.

## 2.2 Classical and Learned Policies

All strategies start with zero shares and maintain holdings in \([0,1]\). BS–HV holds \(\widehat{\Delta}_t\). A cost-sensitive baseline retains the previous holding inside a band around this delta and otherwise trades to the nearest boundary. Band boundaries are restricted to \([0,1]\), and the width is selected separately for each fee rate using validation CVaR.

Model A directly predicts holdings,

\[
h_t^{A}=\operatorname{clip}
\bigl(f_{\theta_A}(\widetilde{o}_t),0,1\bigr),
\]

whereas model B predicts a signed adjustment,

\[
h_t^{B}=\operatorname{clip}
\bigl(\widehat{\Delta}_t+
u_{\theta_B}(\widetilde{o}_t),0,1\bigr).
\]

The added delta remains in unscaled share units, so a zero adjustment recovers BS–HV. Each learned model has its own parameters. The specified architectures are summarised in Table 1.

**Table 1.** Learned policy architectures and outputs.

| Model | Architecture | Output |
|---|---|---|
| A: Direct MLP | \(6\rightarrow64\rightarrow64\rightarrow1\) | Target holding |
| B: BS-residual MLP | \(6\rightarrow64\rightarrow64\rightarrow1\) | Signed BS adjustment |
| C: BS-initialized MLP | Same architecture as A | Target holding |
| D: Return-window MLP | \(26\rightarrow55\rightarrow55\rightarrow1\) | Signed BS adjustment |
| E: GRU residual policy | Single-layer, unidirectional GRU with hidden size 32, followed by \(38\rightarrow32\rightarrow1\) | Signed BS adjustment |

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
\tag{4}
\]

where

\[
C_N
=
c\left[
\sum_{t=0}^{N-1}S_t|h_t-h_{t-1}|
+S_N|h_{N-1}|
\right].
\tag{5}
\]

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
\tag{6}
\]

Within each learned model, policy parameters are shared across

\[
\mathcal C=\{0,\;0.0001,\;0.0005,\;0.001\},
\]

corresponding to 0, 1, 5 and 10 basis points. Each rate has a separate trainable threshold \(w_c\). The overall target is

\[
\min_\theta
\frac14\sum_{c\in\mathcal C}
\operatorname{CVaR}_{0.95}(L_{\theta,c}).
\tag{7}
\]

Complete-path IDs are shuffled between epochs, while dates within each path retain their order. Each batch uses one fixed fee rate, with rates cycled evenly. The same policy parameters are used across all 30 decisions, and each decision uses only information available at that date. After settlement, the batch objective is backpropagated once, preserving the dependence of subsequent holdings and costs on earlier decisions. Validation and testing freeze network parameters while updating historical estimates and holdings along each path.

---

**Format notes (W7):** equations (1)–(7) are LaTeX → convert to native Word equations (`m:oMath`) with right-aligned numbers; Table 1 → three-line table (top/bottom rules + header rule), caption above. Times New Roman 12 pt, single spacing. §2 is part of the 1,500–2,000-word main body. No first-person pronouns.
