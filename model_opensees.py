"""
Nonlinear Fiber-Section Bridge Column Model in OpenSeesPy.

Builds a 2D nonlinear cantilever reinforced-concrete bridge column using
force-based beam-column elements, Concrete02/Steel02 fiber discretization,
P-Delta geometric nonlinearity, and an adaptive time-history convergence loop.
Extracts elastic Sa(T1), peak drift, cumulative hysteretic energy, and
residual drift under parametric near-field pulse-like ground motions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import openseespy.opensees as ops


@dataclass
class ColumnSample:
    """Design and hazard parameters for one nonlinear bridge-column simulation."""
    height_m: float = 6.5        # Column clear height H (m)
    diameter_m: float = 1.10     # Circular column diameter D (m)
    fc_mpa: float = 35.0         # Unconfined concrete strength f'c (MPa)
    fy_mpa: float = 450.0        # Reinforcing steel yield strength fy (MPa)
    rho_l: float = 0.020         # Longitudinal reinforcement ratio
    pgv_ms: float = 0.70         # Near-field pulse peak ground velocity (m/s)
    tp_s: float = 1.40           # Near-field pulse period Tp (s)
    axial_ratio: float = 0.10    # Axial load ratio P / (f'c * Ag)


def generate_pulse_record(
    pgv_ms: float,
    tp_s: float,
    dt: float = 0.01,
    duration_s: float = 16.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a parametric near-field Gabor-wavelet pulse acceleration record (m/s^2)
    followed by a zero-input free-vibration tail to capture residual drift.
    """
    t = np.arange(0.0, duration_s, dt)
    t0 = 3.0 + 0.5 * tp_s
    gamma = 2.5
    fp = 1.0 / tp_s
    envelope = np.exp(-((np.pi * fp * (t - t0) / gamma) ** 2))
    vel = envelope * np.cos(2.0 * np.pi * fp * (t - t0))
    vel = vel * (pgv_ms / (np.max(np.abs(vel)) + 1e-12))

    acc = np.gradient(vel, dt)
    tail_mask = t > (t0 + 2.6 * tp_s)
    acc[tail_mask] = 0.0
    return t, acc


def compute_elastic_sa(acc: np.ndarray, dt: float, period_s: float, zeta: float = 0.05) -> float:
    """Compute 5%-damped elastic pseudo-spectral acceleration Sa(T1) in g via Newmark-beta."""
    omega = 2.0 * np.pi / max(period_s, 1e-3)
    c = 2.0 * zeta * omega
    k = omega ** 2
    gamma, beta = 0.5, 0.25
    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = 0.5 * dt * (gamma / beta - 2.0)
    k_eff = k + a0 + a1 * c

    u = 0.0
    v = 0.0
    a = -acc[0]
    u_max = 0.0
    for ag in acc[1:]:
        p_eff = -ag + (a0 * u + a2 * v + a3 * a) + c * (a1 * u + a4 * v + a5 * a)
        u_new = p_eff / k_eff
        a_new = a0 * (u_new - u) - a2 * v - a3 * a
        v_new = v + dt * ((1.0 - gamma) * a + gamma * a_new)
        u, v, a = u_new, v_new, a_new
        if abs(u) > u_max:
            u_max = abs(u)
    return float((omega ** 2 * u_max) / 9.81)


def run_column_analysis(
    sample: ColumnSample,
    dt: float = 0.01,
    return_history: bool = False,
) -> Dict[str, object]:
    """Run gravity + nonlinear dynamic time-history analysis in OpenSeesPy."""
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)

    # Units: kN, m, kPa
    H = sample.height_m
    D = sample.diameter_m
    R = 0.5 * D
    cover = 0.05
    R_core = R - cover
    Ag = np.pi * R ** 2

    fc = sample.fc_mpa * 1000.0
    fy = sample.fy_mpa * 1000.0
    P_axial = sample.axial_ratio * fc * Ag
    mass_top = P_axial / 9.81

    ops.node(1, 0.0, 0.0)
    ops.node(2, 0.0, H)
    ops.fix(1, 1, 1, 1)
    ops.mass(2, mass_top, 1e-6, 1e-6)

    fpc_core = -1.25 * fc
    epsc0_core = -0.004
    fpcu_core = -0.25 * fc
    epsu_core = -0.020
    ft_conc = 0.10 * fc
    Ets = 0.05 * (2.0 * fc / 0.002)

    ops.uniaxialMaterial("Concrete02", 1, fpc_core, epsc0_core, fpcu_core, epsu_core, 0.1, ft_conc, Ets)
    ops.uniaxialMaterial("Concrete02", 2, -fc, -0.002, -0.15 * fc, -0.006, 0.1, ft_conc, Ets)
    ops.uniaxialMaterial("Steel02", 3, fy, 200e6, 0.015, 18.0, 0.925, 0.15)

    n_bars = 16
    A_bar = (sample.rho_l * Ag) / n_bars
    ops.section("Fiber", 1)
    ops.patch("circ", 1, 12, 6, 0.0, 0.0, 0.0, R_core, 0.0, 360.0)
    ops.patch("circ", 2, 12, 2, 0.0, 0.0, R_core, R, 0.0, 360.0)
    ops.layer("circ", 3, n_bars, A_bar, 0.0, 0.0, R_core - 0.015, 0.0, 360.0)

    ops.geomTransf("PDelta", 1)
    ops.beamIntegration("Lobatto", 1, 1, 5)
    ops.element("forceBeamColumn", 1, 1, 2, 1, 1)

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0.0, -P_axial, 0.0)

    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-8, 25)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    if ops.analyze(10) != 0:
        raise RuntimeError("Gravity analysis failed to converge.")
    ops.loadConst("-time", 0.0)

    lam = ops.eigen("-fullGenLapack", 1)[0]
    omega1 = float(np.sqrt(max(lam, 1e-6)))
    T1 = 2.0 * np.pi / omega1
    ops.rayleigh(0.0, 0.0, 0.0, 2.0 * 0.03 / omega1)

    t, acc = generate_pulse_record(sample.pgv_ms, sample.tp_s, dt=dt, duration_s=16.0)
    sa_t1_g = compute_elastic_sa(acc, dt, T1, zeta=0.05)
    sa_band = [compute_elastic_sa(acc, dt, c * T1, zeta=0.05) for c in (0.5, 1.0, 1.5, 2.0, 2.5)]
    sa_avg_g = float(np.exp(np.mean(np.log(np.maximum(sa_band, 1e-6)))))

    ops.timeSeries("Path", 2, "-dt", dt, "-values", *acc.tolist(), "-factor", 1.0)
    ops.pattern("UniformExcitation", 2, 1, "-accel", 2)

    ops.wipeAnalysis()
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-6, 40)
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")

    n_steps = len(t)
    disp = np.zeros(n_steps, dtype=np.float64)
    base_shear = np.zeros(n_steps, dtype=np.float64)

    converged = True
    for i in range(n_steps):
        ok = ops.analyze(1, dt)
        if ok != 0:
            for algo in ("KrylovNewton", "ModifiedNewton"):
                ops.algorithm(algo)
                ok = ops.analyze(1, dt)
                if ok == 0:
                    ops.algorithm("Newton")
                    break
            if ok != 0:
                ops.algorithm("KrylovNewton")
                for _ in range(4):
                    ok = ops.analyze(1, dt / 4.0)
                    if ok != 0:
                        break
                ops.algorithm("Newton")
        if ok != 0:
            converged = False
            break
        ops.reactions()
        disp[i] = ops.nodeDisp(2, 1)
        base_shear[i] = -ops.nodeReaction(1, 1)

    ops.wipe()

    drift_pct = 100.0 * disp / H
    peak_drift_pct = float(np.max(np.abs(drift_pct)))
    tail_pts = max(10, int(1.0 / dt))
    residual_drift_pct = float(np.abs(np.mean(drift_pct[-tail_pts:])))

    du = np.diff(disp)
    v_mid = 0.5 * (base_shear[:-1] + base_shear[1:])
    cum_energy_kj = np.concatenate(([0.0], np.cumsum(v_mid * du)))
    total_energy_kj = float(max(cum_energy_kj[-1], 1e-6))

    out: Dict[str, object] = {
        "converged": converged,
        "T1_s": T1,
        "sa_t1_g": sa_t1_g,
        "sa_avg_g": sa_avg_g,
        "peak_drift_pct": peak_drift_pct,
        "residual_drift_pct": residual_drift_pct,
        "hysteretic_energy_kj": total_energy_kj,
    }
    if return_history:
        out.update({
            "time_s": t,
            "drift_pct": drift_pct,
            "base_shear_kn": base_shear,
            "cum_energy_kj": cum_energy_kj,
        })
    return out


if __name__ == "__main__":
    res = run_column_analysis(ColumnSample(), return_history=False)
    print(
        f"Converged={res['converged']} | T1={res['T1_s']:.3f} s | Sa(T1)={res['sa_t1_g']:.2f} g | "
        f"Peak Drift={res['peak_drift_pct']:.2f}% | Energy={res['hysteretic_energy_kj']:.1f} kJ | "
        f"Residual={res['residual_drift_pct']:.3f}%"
    )
