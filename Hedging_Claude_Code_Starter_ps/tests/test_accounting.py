import numpy as np
import torch
from hedging import accounting


# --- Plan §6 hand example: 100 -> 105 -> 110, holdings 0.50 -> 0.70 ----------
S2 = np.array([[100.0, 105.0, 110.0]])     # S0, S1, S2 (2 decision days)
H2 = np.array([[0.50, 0.70]])              # h0, h1
PREMIUM = 4.0
K = 100.0
FEE = 0.0005                               # 5 bps


def test_two_day_ledger_hand_example():
    r = accounting.ledger_numpy(S2, H2, FEE, PREMIUM, K)
    assert np.allclose(r["hedge_gain"], [6.0], atol=1e-12)
    assert np.allclose(r["turnover_notional"], [148.0], atol=1e-12)
    assert np.allclose(r["cost"], [0.074], atol=1e-12)
    assert np.allclose(r["payoff"], [10.0], atol=1e-12)
    assert np.allclose(r["pnl"], [-0.074], atol=1e-12)
    assert np.allclose(r["loss"], [0.00074], atol=1e-12)
    assert np.allclose(r["turnover_shares"], [1.40], atol=1e-12)
    # per-day trades: open 0.50, rebalance 0.20
    assert np.allclose(r["trades"], [[0.50, 0.20]], atol=1e-12)


def test_zero_fee():
    r = accounting.ledger_numpy(S2, H2, 0.0, PREMIUM, K)
    # pnl = premium + hedge_gain - payoff = 4 + 6 - 10 = 0
    assert np.allclose(r["pnl"], [0.0], atol=1e-12)
    assert np.allclose(r["cost"], [0.0], atol=1e-12)


def test_zero_holding():
    H0 = np.zeros((1, 2))
    r = accounting.ledger_numpy(S2, H0, FEE, PREMIUM, K)
    assert np.allclose(r["cost"], [0.0], atol=1e-12)
    assert np.allclose(r["hedge_gain"], [0.0], atol=1e-12)
    assert np.allclose(r["turnover_shares"], [0.0], atol=1e-12)


def test_constant_holding_only_open_and_close():
    Hc = np.array([[0.50, 0.50]])          # never rebalanced
    r = accounting.ledger_numpy(S2, Hc, FEE, PREMIUM, K)
    # open: 100*0.50 = 50 ; close: 110*0.50 = 55 ; total notional 105, cost 0.0525
    assert np.allclose(r["turnover_notional"], [105.0], atol=1e-12)
    assert np.allclose(r["cost"], [0.0525], atol=1e-12)
    assert np.allclose(r["trades"], [[0.50, 0.0]], atol=1e-12)


def test_out_of_the_money_payoff_zero():
    S_otm = np.array([[100.0, 95.0, 90.0]])   # S_T = 90 < K = 100
    r = accounting.ledger_numpy(S_otm, H2, FEE, PREMIUM, K)
    assert np.allclose(r["payoff"], [0.0], atol=1e-12)


def test_full_path_wrapper_matches_general():
    # Build a full 51-price path whose hedging slice equals the hand example and
    # stays flat afterwards, with holdings zeroed after day 1.
    prices = np.full((1, 51), 110.0)
    prices[:, 20] = 100.0
    prices[:, 21] = 105.0
    prices[:, 22] = 110.0
    holdings = np.zeros((1, 30))
    holdings[:, 0] = 0.50
    holdings[:, 1] = 0.70
    r_full = accounting.ledger_from_paths(prices, holdings, FEE, PREMIUM, K)
    r_gen = accounting.ledger_numpy(prices[:, 20:51], holdings, FEE, PREMIUM, K)
    for key in ("pnl", "loss", "hedge_gain", "cost", "payoff",
                "turnover_shares", "turnover_notional"):
        assert np.allclose(r_full[key], r_gen[key], atol=1e-12)


def test_torch_matches_numpy():
    S = torch.tensor(S2, dtype=torch.float64)
    H = torch.tensor(H2, dtype=torch.float64, requires_grad=True)
    loss_t, pnl_t = accounting.pnl_torch(S, H, FEE, PREMIUM, K)
    r = accounting.ledger_numpy(S2, H2, FEE, PREMIUM, K)
    assert np.allclose(pnl_t.detach().numpy(), r["pnl"], atol=1e-12)
    assert np.allclose(loss_t.detach().numpy(), r["loss"], atol=1e-12)


def test_torch_gradient_flows():
    S = torch.tensor(S2, dtype=torch.float64)
    H = torch.tensor(H2, dtype=torch.float64, requires_grad=True)
    loss, _ = accounting.pnl_torch(S, H, FEE, PREMIUM, K)
    loss.sum().backward()
    assert H.grad is not None
    assert torch.isfinite(H.grad).all()
