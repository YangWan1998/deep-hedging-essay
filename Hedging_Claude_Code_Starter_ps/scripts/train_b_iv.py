"""B-IV 单日对冲误差模型骨架（X1）。

模型：2 → 64 → 64 → 1，输入 (tau, delta_iv)，输出原始调整量（不 clip）。
持仓：h = delta_iv + f_theta(tau, delta_iv)。
损失：(h * d_spx - d_option)^2，0 bps。
- tau       : 今天以年计的剩余期限            [B]
- delta_iv  : 今天原始单位的 BS-IV Delta       [B]
- d_spx     : 到下一交易日的指数点数变化        [B]
- d_option  : 同一合约报价中点到下一交易日的变化 [B]
只有前两列决定持仓；后两列仅用于打分。
"""
import numpy as np
import torch
import torch.nn as nn


class BIVNet(nn.Module):
    """Two-input MLP outputting a raw adjustment to the BS-IV delta."""

    def __init__(self, hidden=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(2, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        with torch.no_grad():          # 零初始化：初始调整量 = 0，即起步 = BS-IV
            self.layers[-1].weight.zero_()
            self.layers[-1].bias.fill_(0.0)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def holding(model, tau, delta_iv):
    x = torch.stack([tau, delta_iv], dim=1)
    return delta_iv + model(x)          # 不 clip


def mse_loss(model, tau, delta_iv, d_spx, d_option):
    h = holding(model, tau, delta_iv)
    err = h * d_spx - d_option
    return (err ** 2).mean()


def train_step(model, opt, tau, delta_iv, d_spx, d_option):
    opt.zero_grad()
    loss = mse_loss(model, tau, delta_iv, d_spx, d_option)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


def self_test():
    """用教授手算样例验收损失口径。

    样例：delta_iv=0.55，网络调整 +0.03 → h=0.58；d_spx=10，d_option=6。
    BS-IV 误差 = 0.55*10-6 = -0.5，MSE=0.25；
    B-IV  误差 = 0.58*10-6 = -0.2，MSE=0.04。
    """
    tau = torch.tensor([0.08, 0.08])
    delta_iv = torch.tensor([0.55, 0.55])
    d_spx = torch.tensor([10.0, 10.0])
    d_option = torch.tensor([6.0, 6.0])

    # 1) 零初始化 → h = delta_iv，B-IV 起步等于 BS-IV
    m0 = BIVNet()
    h0 = holding(m0, tau, delta_iv)
    assert torch.allclose(h0, delta_iv, atol=1e-6), h0
    loss_bsiv = float(mse_loss(m0, tau, delta_iv, d_spx, d_option))
    assert abs(loss_bsiv - 0.25) < 1e-6, loss_bsiv
    print(f"零初始化校验通过：初始 h=delta_iv，BS-IV 基准 MSE={loss_bsiv:.4f} (应 0.2500)")

    # 2) 手动把输出层 bias 设为 +0.03 → h=0.58
    m1 = BIVNet()
    with torch.no_grad():
        m1.layers[-1].weight.zero_()
        m1.layers[-1].bias.fill_(0.03)
    h1 = holding(m1, tau, delta_iv)
    assert torch.allclose(h1, torch.tensor([0.58, 0.58]), atol=1e-6), h1
    loss_biv = float(mse_loss(m1, tau, delta_iv, d_spx, d_option))
    assert abs(loss_biv - 0.04) < 1e-6, loss_biv
    print(f"手算样例校验通过：h=0.58，B-IV MSE={loss_biv:.4f} (应 0.0400)")
    print(f"相对改善 1-MSE_BIV/MSE_BSIV = {1 - loss_biv/loss_bsiv:.4f}")

    # 3) 训练一步能跑通（梯度 + 下降方向）
    m2 = BIVNet()
    opt = torch.optim.Adam(m2.parameters(), lr=1e-3)
    before = float(mse_loss(m2, tau, delta_iv, d_spx, d_option))
    for _ in range(50):
        train_step(m2, opt, tau, delta_iv, d_spx, d_option)
    after = float(mse_loss(m2, tau, delta_iv, d_spx, d_option))
    print(f"训练一步冒烟：50 步后 MSE {before:.4f} -> {after:.4f} (应下降)")
    assert after < before
    print("ALL B-IV SKELETON TESTS PASSED")


if __name__ == "__main__":
    self_test()
