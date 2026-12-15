import numpy as np

from hedging import market


def test_bs_anchor():
    # S=K=100, r=0, sigma=20%, T=30/252 years (plan §6 hand anchor)
    S = K = 100.0
    tau = 30.0 / 252.0
    price = market.bs_call_price(S, K, tau, 0.20)
    delta = market.bs_call_delta(S, K, tau, 0.20)
    assert abs(price - 2.7524) < 1e-3, price
    assert abs(delta - 0.51376) < 1e-3, delta


def test_price_anchor():
    rng = np.random.default_rng(0)
    prices = market.generate_gbm_prices(rng, 7, 0.20)
    assert prices.shape == (7, 51)
    assert np.allclose(prices[:, 20], 100.0)


def test_log_returns_shape():
    rng = np.random.default_rng(0)
    prices = market.generate_gbm_prices(rng, 5, 0.20)
    assert market.log_returns(prices).shape == (5, 50)


def test_rolling_hv_window_matches_manual():
    rng = np.random.default_rng(1)
    prices = market.generate_gbm_prices(rng, 3, 0.20)
    rets = market.log_returns(prices)
    hv0 = market.rolling_hv(rets, 0)
    manual = np.std(rets[:, 0:20], axis=1, ddof=1) * np.sqrt(252.0)
    assert np.allclose(hv0, manual)


def test_no_future_leak_at_interior_day():
    rng = np.random.default_rng(2)
    prices = market.generate_gbm_prices(rng, 4, 0.20)
    t = 10
    before = market.observable_features(prices, t, K=100.0, fee_bps=5)
    modified = prices.copy()
    modified[:, 31:] += 100.0  # strictly future prices (day 10 is index 30)
    after = market.observable_features(modified, t, K=100.0, fee_bps=5)
    assert np.allclose(before, after)


def test_t0_uses_past_only():
    rng = np.random.default_rng(3)
    prices = market.generate_gbm_prices(rng, 4, 0.20)
    before = market.observable_features(prices, 0, K=100.0, fee_bps=1)
    modified = prices.copy()
    modified[:, 21:] += 100.0  # any price after decision day 0
    after = market.observable_features(modified, 0, K=100.0, fee_bps=1)
    assert np.allclose(before, after)


def test_feature_shape_and_columns():
    rng = np.random.default_rng(4)
    prices = market.generate_gbm_prices(rng, 6, 0.20)
    f = market.observable_features(prices, 5, K=100.0, fee_bps=5)
    assert f.shape == (6, 5)
    assert np.allclose(f[:, 1], (30 - 5) / 30.0)   # tau/T
    assert np.allclose(f[:, 3], 5.0)               # fee_bps


def test_gbm_reproducible_with_same_seed():
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    a = market.generate_gbm_prices(rng1, 5, 0.20)
    b = market.generate_gbm_prices(rng2, 5, 0.20)
    assert np.array_equal(a, b)
