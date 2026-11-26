"""Lightweight unit tests for the OpenSeesPy nonlinear column model."""

from model_opensees import ColumnSample, run_column_analysis


def test_default_column_converges_and_dissipates_energy():
    res = run_column_analysis(ColumnSample(), dt=0.01, return_history=False)
    assert res["converged"] is True
    assert res["T1_s"] > 0.1
    assert res["peak_drift_pct"] > 0.1
    assert res["hysteretic_energy_kj"] > 0.0
    assert res["residual_drift_pct"] >= 0.0
