import importlib.util

import numpy as np

from app.config import ROOT

spec = importlib.util.spec_from_file_location("p17fe", ROOT / "scripts" / "run_p17_forecast_eval.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_boot_detects_signal_and_ci_covers_estimate():
    n = np.full(200, 10.0)
    h = np.random.default_rng(0).binomial(10, 0.7, 200).astype(float)
    obs, lo, hi, p = m.cluster_boot(h, n, 0.5, b=2000)
    assert lo <= obs <= hi and 0.6 < obs < 0.8 and p < 0.01


def test_boot_null_not_significant_and_deterministic():
    x = np.random.default_rng(1).normal(0, 1, 150)
    a = m.cluster_boot(x, np.ones(150), 0.0, b=2000)
    assert a == m.cluster_boot(x, np.ones(150), 0.0, b=2000) and a[3] > 0.05


def test_boot_too_few_clusters_nan():
    assert np.isnan(m.cluster_boot([1.0], [1.0], 0.0)[0])
