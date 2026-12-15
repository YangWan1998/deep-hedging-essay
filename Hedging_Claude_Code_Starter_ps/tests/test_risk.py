import numpy as np
import torch
from hedging import risk


def test_empirical_cvar_40():
    losses = np.zeros(40)
    losses[0] = 8.0
    losses[1] = 4.0
    # worst 5% = 2 paths -> (8 + 4) / 2 = 6
    assert np.allclose(risk.empirical_cvar(losses, alpha=0.95), 6.0, atol=1e-12)


def test_cvar_objective_w4():
    losses = np.zeros(40)
    losses[0] = 8.0
    losses[1] = 4.0
    # w=4, B=40: 4 + (1/(0.05*40))*(max(8-4,0)+max(4-4,0)) = 4 + 2 = 6
    assert np.allclose(risk.cvar_objective(losses, 4.0, alpha=0.95), 6.0, atol=1e-12)


def test_fractional_tail():
    # n=43 -> a = 0.05*43 = 2.15, k=2, frac=0.15
    losses = np.zeros(43)
    losses[0] = 8.0
    losses[1] = 4.0
    losses[2] = 2.0
    expected = (8.0 + 4.0 + 0.15 * 2.0) / 2.15
    assert np.allclose(risk.empirical_cvar(losses, alpha=0.95), expected, atol=1e-12)


def test_torch_objective_matches_numpy():
    losses = np.zeros(40); losses[0] = 8.0; losses[1] = 4.0
    w = 4.0
    np_val = risk.cvar_objective(losses, w, alpha=0.95)
    t_val = risk.cvar_objective_torch(torch.tensor(losses, dtype=torch.float64), w, alpha=0.95)
    assert np.allclose(np_val, t_val.item(), atol=1e-12)
