import numpy as np
import torch

from hedging import policies


# --- D: return-window MLP ----------------------------------------------------
def test_d_parameter_count_4621():
    d = policies.ReturnWindowMLP()
    assert policies.count_parameters(d) == 4621


def test_d_output_shape_and_residual():
    d = policies.ReturnWindowMLP()
    x6 = torch.randn(4, 6)
    ret = torch.randn(4, 20)
    raw_delta = torch.tensor([0.5, 0.6, 0.4, 0.7])
    h = d.act(x6, raw_delta=raw_delta, return_window=ret)
    assert h.shape == (4,)
    # init adjustment zero -> holding = clip(raw_delta + 0) = raw_delta
    assert torch.allclose(h, raw_delta, atol=1e-6)


def test_d_concatenates_26_inputs():
    d = policies.ReturnWindowMLP()
    assert d.layers[0].in_features == 26   # 6 + 20


# --- E: GRU residual ---------------------------------------------------------
def test_e_parameter_count_4641():
    e = policies.GRUResidual()
    assert policies.count_parameters(e) == 4641


def test_e_output_shape_and_residual():
    e = policies.GRUResidual()
    x6 = torch.randn(4, 6)
    ret = torch.randn(4, 20)
    raw_delta = torch.tensor([0.5, 0.6, 0.4, 0.7])
    h = e.act(x6, raw_delta=raw_delta, return_window=ret)
    assert h.shape == (4,)
    assert torch.allclose(h, raw_delta, atol=1e-6)


def test_e_zero_hidden_state_per_window():
    # E is stateless across calls: same input -> same output (no carried hidden state)
    e = policies.GRUResidual()
    x6 = torch.randn(3, 6)
    ret = torch.randn(3, 20)
    out1 = e.forward(x6, ret)
    out2 = e.forward(x6, ret)
    assert torch.allclose(out1, out2)


def test_d_and_e_receive_same_return_window():
    # Both D and E take the same [N, 20] return window and output residuals;
    # with zero initial adjustment both recover BS-HV.
    d = policies.ReturnWindowMLP()
    e = policies.GRUResidual()
    x6 = torch.randn(2, 6)
    ret = torch.randn(2, 20)
    raw_delta = torch.tensor([0.5, 0.6])
    hd = d.act(x6, raw_delta=raw_delta, return_window=ret)
    he = e.act(x6, raw_delta=raw_delta, return_window=ret)
    assert torch.allclose(hd, raw_delta, atol=1e-6)
    assert torch.allclose(he, raw_delta, atol=1e-6)


# --- B without explicit HV (ablation) ---------------------------------------
def test_drop_hv_removes_column_3():
    x6 = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])  # [logS/K, tau/T, h_prev, HV, fee, delta]
    x5 = policies.drop_hv(x6)
    assert x5.shape == (1, 5)
    # HV (index 3) removed, delta (index 5) kept
    assert torch.allclose(x5, torch.tensor([[0.1, 0.2, 0.3, 0.5, 0.6]]))


def test_ablation_has_five_inputs():
    b = policies.make_model("B_noHV")
    assert b.layers[0].in_features == 5
    assert policies.count_parameters(b) == 4609


def test_ablation_still_provides_bs_delta():
    b = policies.make_model("B_noHV")
    x5 = torch.randn(2, 5)
    raw_delta = torch.tensor([0.5, 0.6])
    h = b.act(x5, raw_delta=raw_delta)
    # init adjustment zero -> holding = raw_delta (BS-HV still accessible)
    assert torch.allclose(h, raw_delta, atol=1e-6)


def test_make_model_factory_d_e():
    assert isinstance(policies.make_model("D"), policies.ReturnWindowMLP)
    assert isinstance(policies.make_model("E"), policies.GRUResidual)
    assert isinstance(policies.make_model("B_noHV"), policies.ResidualMLP)
