"""Run each hand-calc example and print the ACTUAL result vs the expected value.

This is a human-readable companion to the pytest suite: it prints the numbers
so they can be eyeballed against plan §6.
"""
import numpy as np
import torch
from hedging import market, accounting, risk, policies

def show(name, actual, expected, tol=1e-9):
    ok = np.allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), atol=tol)
    a = np.asarray(actual, dtype=float).ravel()
    e = np.asarray(expected, dtype=float).ravel()
    mark = "OK " if ok else "MISMATCH"
    print(f"[{mark}] {name:32s} 实际={a}  期望={e}")

print("=" * 78)
print("B2 · 市场")
print("=" * 78)
price = market.bs_call_price(100.0, 100.0, 30/252, 0.20)
delta = market.bs_call_delta(100.0, 100.0, 30/252, 0.20)
show("BS call (S=K=100, 20%, 30d)", price, 2.7524, tol=1e-3)
show("BS delta", delta, 0.51376, tol=1e-3)

rng = np.random.default_rng(0)
prices = market.generate_gbm_prices(rng, 3, 0.20)
print(f"     GBM 路径形状={prices.shape}（期望 (3, 51)）")
print(f"     锚点 prices[:,20]={prices[:,20]}（期望全 100）")

print()
print("=" * 78)
print("B3 · 记账（两日手算例：100→105→110，持仓 0.50→0.70，K=100，权利金4，5bps）")
print("=" * 78)
S2 = np.array([[100.0, 105.0, 110.0]])
H2 = np.array([[0.50, 0.70]])
r = accounting.ledger_numpy(S2, H2, 0.0005, 4.0, 100.0)
show("hedge_gain 股票收益", r["hedge_gain"], 6.0)
show("turnover_notional 名义", r["turnover_notional"], 148.0)
show("cost 手续费", r["cost"], 0.074)
show("payoff 赔付", r["payoff"], 10.0)
show("pnl 净损益", r["pnl"], -0.074)
show("loss 归一化亏损", r["loss"], 0.00074)
show("turnover_shares 股数", r["turnover_shares"], 1.40)

print()
print("=" * 78)
print("B3 · 风险（40 个损失：8、4、其余 0）")
print("=" * 78)
losses = np.zeros(40); losses[0] = 8.0; losses[1] = 4.0
show("empirical_cvar 经验 CVaR", risk.empirical_cvar(losses), 6.0)
show("cvar_objective(w=4)", risk.cvar_objective(losses, 4.0), 6.0)
losses2 = np.zeros(43); losses2[0] = 8.0; losses2[1] = 4.0; losses2[2] = 2.0
show("非整尾 CVaR (n=43)", risk.empirical_cvar(losses2), (8.0+4.0+0.15*2.0)/2.15)

print()
print("=" * 78)
print("B4 · 策略")
print("=" * 78)
h = policies.no_transaction_band_holding(
    np.array([0.60, 0.60, 0.60]), np.array([0.62, 0.40, 0.80]), 0.05)
show("不交易区间 .62/.40/.80", h, [0.62, 0.55, 0.65])

A = policies.DirectMLP(); B = policies.ResidualMLP(); C = policies.make_model("C")
x6 = torch.randn(3, 6)
show("A 初始输出(该是0.5)", A.forward(x6).detach().numpy(), [0.5, 0.5, 0.5])
show("B 初始调整量(该是0)", B.forward(x6).detach().numpy(), [0.0, 0.0, 0.0])
show("A 参数数", policies.count_parameters(A), 4673)
show("B 参数数", policies.count_parameters(B), 4673)
show("C 参数数", policies.count_parameters(C), 4673)

print()
print("=" * 78)
print("B5 · 序列模型")
print("=" * 78)
D = policies.make_model("D"); E = policies.make_model("E"); Bn = policies.make_model("B_noHV")
show("D 参数数", policies.count_parameters(D), 4621)
show("E 参数数", policies.count_parameters(E), 4641)
show("B_noHV 参数数", policies.count_parameters(Bn), 4609)

x6b = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
show("drop_hv 删 HV 列(下标3)", policies.drop_hv(x6b).numpy(), [[0.1, 0.2, 0.3, 0.5, 0.6]])

ret = torch.randn(2, 20)
raw_delta = torch.tensor([0.5, 0.6])
show("D 初始持仓(还原BS-HV)", D.act(x6b.expand(2, -1), raw_delta=raw_delta, return_window=ret).detach().numpy(), [0.5, 0.6])
show("E 初始持仓(还原BS-HV)", E.act(x6b.expand(2, -1), raw_delta=raw_delta, return_window=ret).detach().numpy(), [0.5, 0.6])

print()
print("全部核对完成。若有 MISMATCH 会显示在上面。")
