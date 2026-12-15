import numpy as np
import torch

from hedging import policies


# --- Classical baselines -----------------------------------------------------
def test_band_logic_keep_and_adjust():
    # delta=0.60, band=0.05 -> [0.55, 0.65]; from .62/.40/.80 -> .62/.55/.65
    h = policies.no_transaction_band_holding(
        np.array([0.60, 0.60, 0.60]),
        np.array([0.62, 0.40, 0.80]),
        0.05,
    )
    assert np.allclose(h, [0.62, 0.55, 0.65], atol=1e-12)


def test_zero_bandwidth_recovers_bs_hv():
    h = policies.no_transaction_band_holding(
        np.array([0.60]), np.array([0.30]), 0.0
    )
    assert np.allclose(h, [0.60], atol=1e-12)


def test_band_boundaries_clipped_to_unit():
    # delta=0.98, b=0.1 -> hi=1.08 -> clipped to 1.0
    h = policies.no_transaction_band_holding(
        np.array([0.98]), np.array([0.5]), 0.1
    )
    assert np.allclose(h, [0.88], atol=1e-12)  # below lo=0.88 -> 0.88
    h2 = policies.no_transaction_band_holding(
        np.array([0.98]), np.array([0.95]), 0.1
    )
    assert np.allclose(h2, [0.95], atol=1e-12)  # inside [0.88, 1.0] -> keep


# --- Learned policies --------------------------------------------------------
def test_abc_parameter_count_4673():
    a = policies.DirectMLP()
    b = policies.ResidualMLP()
    c = policies.make_model("C")
    assert policies.count_parameters(a) == 4673
    assert policies.count_parameters(b) == 4673
    assert policies.count_parameters(c) == 4673


def test_abc_six_input_consistent():
    a = policies.DirectMLP()
    b = policies.ResidualMLP()
    c = policies.make_model("C")
    assert a.layers[0].in_features == 6
    assert b.layers[0].in_features == 6
    assert c.layers[0].in_features == 6


def test_a_initial_output_is_half_share():
    a = policies.DirectMLP()
    x6 = torch.randn(5, 6)
    out = a.forward(x6)
    assert torch.allclose(out, torch.full((5,), 0.5), atol=1e-6)


def test_b_initial_adjustment_is_zero():
    b = policies.ResidualMLP()
    x6 = torch.randn(5, 6)
    adj = b.forward(x6)
    assert torch.allclose(adj, torch.zeros(5), atol=1e-6)


def test_b_zero_residual_recovers_bs_hv():
    b = policies.ResidualMLP()
    with torch.no_grad():
        for p in b.parameters():
            p.zero_()
    x6 = torch.randn(4, 6)
    raw_delta = torch.tensor([0.40, 0.60, 0.55, 0.70])
    h = b.act(x6, raw_delta=raw_delta)
    assert torch.allclose(h, raw_delta, atol=1e-6)


def test_c_is_direct_not_residual():
    c = policies.make_model("C")
    a = policies.make_model("A")
    assert isinstance(c, policies.DirectMLP)
    assert isinstance(a, policies.DirectMLP)
    assert not isinstance(c, policies.ResidualMLP)
    # C ignores raw_delta (direct output): with init bias 0.5, output = 0.5,
    # NOT 0.3 + 0.5 = 0.8
    x6 = torch.randn(1, 6)
    c_out = c.act(x6, raw_delta=torch.tensor([0.3]))
    assert torch.allclose(c_out, torch.tensor([0.5]), atol=1e-6)


def test_b_adds_raw_delta_not_standardized():
    b = policies.ResidualMLP()
    with torch.no_grad():
        for p in b.parameters():
            p.zero_()
    x6 = torch.randn(2, 6)
    # raw delta 0.3 and 0.7 -> holding = clip(0.3+0) and clip(0.7+0)
    h = b.act(x6, raw_delta=torch.tensor([0.3, 0.7]))
    assert torch.allclose(h, torch.tensor([0.3, 0.7]), atol=1e-6)
