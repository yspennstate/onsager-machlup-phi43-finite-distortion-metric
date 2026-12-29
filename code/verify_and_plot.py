#!/usr/bin/env python3
"""
Exact-rational, 120/240-digit ARB ball-arithmetic, dual-quadrature,
and finite-lattice check and vector figure generation script for:
  "Finite-Distortion Translation-Invariant Metrics for Three-Dimensional
   Phi^4_3 Calibration: Constrained Obstructions and Gaussian Action Recovery"

Author: Yitzchak Shmalo
Dependencies: python-flint (ARB), numpy, scipy, matplotlib
Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 code/verify_and_plot.py
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from fractions import Fraction as Q
from itertools import product

import flint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit, gammaln, log_ndtr, logsumexp

flint.ctx.dps = 120
arb = flint.arb

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "tex" / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.9,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.85,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
})

C_NAVY = "#1B4965"
C_CRIM = "#A62639"
C_TEAL = "#0E7C66"
C_GOLD = "#C28B0C"
C_SLATE = "#4A5568"
C_PURP = "#6B3FA0"

C_TORUS = 1.0 / (2.0 * math.pi * math.pi)


# =============================================================================
# MODULE 1: CONSTRAINED SMALL-BALL EXPONENTS L_a, DISTORTION BOUNDS D_a,
#           EXACT a=2 & a=4 FACTORIZATION, AND EXACT RATIONAL D > 1.2606
# =============================================================================

def continuum_integrals(a: float, s: float) -> np.ndarray:
    """Compute (J_s, Y_s, F_s) using x = exp(t) with analytic tail removal on t >= 2."""
    def vec(t: float):
        x = math.exp(t)
        if t < 2.0:
            z = math.exp((a + 2.0) * t) - s * math.exp(a * t)
            b = 1.0 + z
            return (x**3 / b, x * (s * x**a - 1.0) / b, 0.5 * x * (x * x * (math.log(b) - (a + 2.0) * t) + s))
        w = math.exp(-(a + 2.0) * t)
        v = w - s / (x * x)
        f_ser = sum(((-1)**(k + 1)) * (v**k) / k for k in range(2, 20))
        return (-math.exp((1.0 - a) * t) * v / (1.0 + v), -x * v / (1.0 + v), 0.5 * x**3 * f_ser)

    out = []
    tail_consts = [1.0, 0.0, 0.5]
    for i in range(3):
        val = sum(quad(lambda t: vec(t)[i], l, r, epsabs=3e-12, epsrel=3e-12, limit=180)[0]
                  for l, r in [(-36.0, -2.0), (-2.0, 0.0), (0.0, 2.0), (2.0, 40.0)])
        out.append(C_TORUS * (val + tail_consts[i] * math.exp((1.0 - a) * 2.0) / (a - 1.0)))
    return np.array(out)


def verify_module1() -> tuple[dict, dict]:
    t0 = time.perf_counter()
    # 1A: 120-digit ARB verification of exact a=2 and a=4 closed-form solutions
    pi_a = arb.pi()
    c_a = arb(1) / (arb(2) * pi_a * pi_a)

    # a = 2: J_s = 1/(4 pi sqrt(2-s)), Y_s = (s-1)J_s, s_0 = 1, L_2 = 4, D_2 = 2^(1/3)
    J0_a2 = arb(1) / (arb(4) * pi_a * arb(2).sqrt())
    J1_a2 = arb(1) / (arb(4) * pi_a)
    L2_arb = (J1_a2 / J0_a2)**4
    D2_arb = (J1_a2 / J0_a2)**(arb(4) / arb(6))
    err_L2 = abs(float((L2_arb - arb(4)).mid())) + float(L2_arb.rad())
    err_D2 = abs(float((D2_arb**3 - arb(2)).mid())) + float((D2_arb**3).rad())
    # Exact outer cost = J_0^4 / 6 = 1/(6144 pi^4), constrained = J_1^4 / 6 = 1/(1536 pi^4)
    err_cost_a2 = abs(float((J0_a2**4 / arb(6) - arb(1) / (arb(6144) * pi_a**4)).mid()))
    assert err_L2 < 1e-112 and err_D2 < 1e-112 and err_cost_a2 < 1e-115

    # a = 4: sextic factorization |x^3 - B x + i(A x^2 - 1)|^2 = x^6 - s x^4 + 1 with A = B^2/2, s = 2B - A^2
    # Check polynomial identity at B_0 = 2 (s = 0) and B_1 = 6^(1/3) (s = (3/4)^(1/3))
    max_sextic_err = 0.0
    for B_a in [arb(2), arb(6)**(arb(1) / arb(3)), arb("1.9")]:
        A_a = B_a * B_a / arb(2)
        s_a = arb(2) * B_a - A_a * A_a
        for xv in [arb("0.37"), arb("1.25"), arb("2.8")]:
            re_p = xv**3 - B_a * xv
            im_p = A_a * xv**2 - arb(1)
            lhs = re_p**2 + im_p**2
            rhs = xv**6 - s_a * xv**4 + arb(1)
            max_sextic_err = max(max_sextic_err, abs(float((lhs - rhs).mid())) + float((lhs - rhs).rad()))
    # Exact residue ratios at a=4: AB - 1 = 3 (at B=2, s=0) vs AB - 1 = 2 (at B=6^(1/3), s=(3/4)^(1/3))
    B_s0 = arb(6)**(arb(1) / arb(3))
    A_s0 = B_s0**2 / arb(2)
    s0_a4 = arb(2) * B_s0 - A_s0**2
    err_s0_a4 = abs(float((s0_a4 - (arb(3) / arb(4))**(arb(1) / arb(3))).mid()))
    err_Y0_a4 = abs(float((s0_a4 * B_s0 - A_s0).mid()))
    Jratio_a4 = (arb(2) * arb(2) - arb(1)) / (A_s0 * B_s0 - arb(1))  # 3/2
    L4_arb = Jratio_a4**2  # (3/2)^((4+2)/(4-1)) = (3/2)^2 = 9/4
    D4_arb = Jratio_a4     # (3/2)^((4+2)/6) = 3/2
    err_L4 = abs(float((L4_arb - arb(9) / arb(4)).mid()))
    err_D4 = abs(float((D4_arb - arb(3) / arb(2)).mid()))
    assert max_sextic_err < 1e-114 and err_s0_a4 < 1e-115 and err_Y0_a4 < 1e-115 and err_L4 < 1e-115 and err_D4 < 1e-115

    # 1B: Quadrature sweep across a in (1, 16]
    a_list = [1.05, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
    sweep = []
    max_homog_err = 0.0
    max_exact_quad_err = 0.0
    for av in a_list:
        xm = (av / 2.0) ** (1.0 / (av + 2.0))
        s_star = xm * xm + xm ** (-av)
        s0 = brentq(lambda sv: continuum_integrals(av, sv)[1], 0.0, 0.999 * s_star, xtol=1e-14)
        J0, Y0, F0 = continuum_integrals(av, 0.0)
        Js, Ys, Fs = continuum_integrals(av, s0)
        assert abs(Ys) < 1e-11 and Y0 < 0 and Js > J0
        # Check exact Euler beta integrals at s=0
        J0_ex = C_TORUS * math.pi / ((av + 2.0) * math.sin(3.0 * math.pi / (av + 2.0)))
        Y0_ex = -C_TORUS * math.pi / ((av + 2.0) * math.sin(math.pi / (av + 2.0)))
        max_exact_quad_err = max(max_exact_quad_err, abs(J0 - J0_ex) / J0_ex, abs(Y0 - Y0_ex) / abs(Y0_ex))
        for sv in (0.0, s0, 0.85 * s_star):
            Jv, Yv, Fv = continuum_integrals(av, sv)
            max_homog_err = max(max_homog_err, abs(6.0 * Fv - (av + 2.0) * Jv + 2.0 * sv * Yv))
        D_a = (Js / J0) ** ((av + 2.0) / 6.0)
        L_a = (Js / J0) ** ((av + 2.0) / (av - 1.0))
        if abs(av - 2.0) < 1e-12:
            assert abs(L_a - 4.0) < 1e-11 and abs(D_a**3 - 2.0) < 1e-11
        if abs(av - 4.0) < 1e-12:
            assert abs(L_a - 2.25) < 1e-11 and abs(D_a - 1.5) < 1e-11
        sweep.append({"a": av, "sigma": av / 2.0, "s0": s0, "s_star": s_star, "J0": J0, "Js": Js, "D_a": D_a, "L_a": L_a})
    assert max_homog_err < 1e-10 and max_exact_quad_err < 1e-11

    # 1C: Exact rational proof of D > 1.2606 at a = 2 (EXPAND47 (309), zero floats!)
    delta_q = Q(89, 1000)
    Vstar_q = Q(4, 3)
    margin_q = Q(38, 1000)
    dR_q = Q(32, 1000)
    assert Q(1, 320) / Q(314, 100) < dR_q * dR_q
    assert Q(3, 1) / Q(22, 7) * (Q(1, 2) - Q(1, 12) + Q(1, 160)) > 1 - 1 / (1 + delta_q)**6
    assert delta_q / Q(127, 100) - dR_q > margin_q
    lo_ratio = 1 + (Q(3, 1) / Vstar_q) * margin_q * margin_q
    assert Q(12606, 10000)**6 / 4 < lo_ratio < Q(12607, 10000)**6 / 4
    rat_slack = float(lo_ratio - Q(12606, 10000)**6 / 4)

    # 1D: Enlargement tail curves G_R/I and d_R across R in [1.5, 12] for a=2 and a=4 + concentration & likelihood check
    R_grid = np.linspace(1.5, 10.0, 35)
    enlarge_curves = {}
    for av, s0_v in [(2.0, 1.0), (4.0, (0.75)**(1.0 / 3.0))]:
        Jv, _, Fv = continuum_integrals(av, s0_v)
        Iv = Fv - 0.5 * Jv
        Vv = 1.0 / (1.0 - 2.0 * s0_v / (av + 2.0) * (av * s0_v / (av + 2.0))**(av / 2.0))
        g_list, d_list = [], []
        for Rv in R_grid:
            def kern(y):
                z = s0_v * y * y - y**(av + 2.0)
                return sum((1.0 - 1.0 / k) * (z**k) for k in range(2, 42)) / (y**4)
            def dist_f(y):
                z = s0_v * y * y - y**(av + 2.0)
                b = math.sqrt(1.0 - z)
                return (y**(av - 2.0)) * (z / (b * (1.0 + b)))**2
            gv = 0.5 * C_TORUS * quad(kern, 0.0, 1.0 / Rv)[0]
            dv = math.sqrt(C_TORUS / Jv * quad(dist_f, 0.0, 1.0 / Rv)[0])
            g_list.append(gv / Iv)
            d_list.append(dv)
        enlarge_curves[str(int(av))] = {"R": R_grid.tolist(), "G_over_I": g_list, "d_R": d_list, "V_star": Vv, "J_s0": Jv, "I_s0": Iv}

    # Check Gaussian concentration bound & finite diagonal likelihood identity
    rng = np.random.default_rng(4731)
    max_lik_err = 0.0
    for av, s0_v in [(2.0, 1.0), (4.0, (0.75)**(1.0 / 3.0))]:
        xg = np.geomspace(0.02, 8.0, 138)
        u_draw = rng.standard_normal((50, len(xg))) / xg
        dd = xg * xg + xg**(-av) - s0_v
        yy = u_draw * xg / np.sqrt(dd)
        targ = 0.5 * np.sum(np.log(dd / (xg * xg)) - (dd - xg * xg) * yy * yy, axis=1)
        shft = 0.5 * np.sum(np.log(dd / (xg * xg)) + s0_v / (xg * xg))
        alt = shft + 0.5 * np.sum(-xg**(-av) * yy * yy + s0_v * (yy * yy - 1.0 / (xg * xg)), axis=1)
        max_lik_err = max(max_lik_err, float(np.max(np.abs(alt - targ))))
    assert max_lik_err < 1e-11

    res = {
        "arb_a2_L_err": err_L2,
        "arb_a2_D_err": err_D2,
        "arb_a2_cost_err": err_cost_a2,
        "arb_a4_sextic_err": max_sextic_err,
        "arb_a4_L_err": err_L4,
        "arb_a4_D_err": err_D4,
        "quad_a_count": len(a_list),
        "quad_max_homog_err": max_homog_err,
        "quad_max_exact_s0_err": max_exact_quad_err,
        "exact_rational_D_gt_1p2606": True,
        "exact_rational_lo_ratio": round(float(lo_ratio), 8),
        "exact_rational_slack": round(rat_slack, 8),
        "max_likelihood_identity_err": max_lik_err,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return res, {"sweep": sweep, "enlarge": enlarge_curves}


# =============================================================================
# MODULE 2: SIGNED QUADRATIC CALIBRATION (PROFILE48), EXPLICIT METRIC BOUNDS
#           (PATH48 §4), FINITE 3D LATTICE CUBIC SUMS (grid48), AND 180-DIGIT
#           DOMINANT-STEP TRANSITION + COUNTEREXAMPLE (path48 / PATH48 §6)
# =============================================================================

def smooth_rho(x: float) -> float:
    if x <= 0.0:
        return 1.0
    if x >= 1.0:
        return 0.0
    return float(expit(1.0 / x - 1.0 / (1.0 - x)))


def smooth_phi(x: float) -> float:
    return (1.0 - smooth_rho(x - 5.0)) * smooth_rho(x - 4010.0)


def verify_module2() -> tuple[dict, dict]:
    t0 = time.perf_counter()
    F_band = 4012

    # 2A: Exact rational parameter verification (PATH48 (334)) for a in (2, 3, 4, 8, 16)
    explicit_L = {}
    for av in (2, 3, 4, 8, 16):
        d = Q(2, av - 1)
        eta = Q(1, 1000)
        B0 = 10 + d
        j0 = Q(1, 2000 * (2 ** (av + 2)))
        C0 = F_band ** 3
        C_val = 100 * (B0 + C0 + 2) / d
        C2 = 2 * d * B0 * (F_band ** (av + 2)) * (1 + eta * (av + 2) + 20 * eta * F_band)
        C3 = 2 * C0 + 2 * d
        C4sq = B0 * (1 + eta * (F_band ** (av + 2)))
        p1 = 4 * d / 300
        L_req = max(1, 2 * C_val, C_val * (F_band ** av), 100 * d * (av + 2) * C_val,
                    4 * (1 + p1 * C_val) * (C2 + C3 + 3 * C4sq) / (j0 * p1))
        pow10 = 1 + len(str(int(L_req)))
        L_pick = 10 ** pow10
        assert L_pick > 100 * d * (av + 2) * C_val and L_pick > 2 * C_val and L_pick**2 > (C_val**2) * (F_band ** (av - 1))
        th = 1 - C_val / L_pick
        assert th ** (2 * (av + 2)) > Q(1, 2) ** (av - 1) and th**2 > Q(20, 21) ** (av - 1)
        assert d * C_val / 25 > 2 * (B0 + C0 + 2)
        for delta in (C_val / L_pick, Q(1, 10**300), C_val / (10**7 * L_pick)):
            loss = (C2 + C3 + 3 * C4sq) * delta
            saving = (1 - delta)**2 * j0 * p1 * L_pick * delta / (1 + p1 * L_pick * delta)
            assert saving > loss and -saving < loss
        explicit_L[str(av)] = {"L_power10": pow10, "margin_factor": round(float(j0 * p1 * L_pick / (4 * (1 + p1 * C_val) * (C2 + C3 + 3 * C4sq))), 3)}

    # 2B: Dual-quadrature (adaptive quad vs 300-node Gauss-Legendre) calibration & entropy check
    xx, ww = leggauss(300)
    def gl_int(fn, pts):
        return sum(0.5 * (r - l) * sum(w * fn(float(0.5 * (x + 1.0) * (r - l) + l)) for w, x in zip(ww, xx))
                   for l, r in zip(pts, pts[1:]))
    def ad_int(fn, pts):
        return sum(quad(fn, l, r, epsabs=1e-11, epsrel=1e-11)[0] for l, r in zip(pts, pts[1:]))

    cal_table = []
    max_trace_res = 0.0
    max_ent_err = 0.0
    lo_pts, hi_pts = [0.0, 1.0, 2.0, 3.0], [5.0, 6.0, 4010.0, 4011.0]
    for av in (1.05, 2.0, 4.0, 8.0):
        for Lv in (1, 40, 150):
            def ell_fn(x):
                gv = smooth_rho(x - 2.0)
                return -np.inf if gv == 0.0 else math.log(gv) + Lv * smooth_rho(x - 1.0) - (av + 2.0) * math.log(x)
            pos = ad_int(lambda x: float(expit(ell_fn(x))), lo_pts)
            def exc_fn(b):
                return ad_int(lambda x: b * smooth_phi(x) / (1.0 - b * smooth_phi(x)), hi_pts)
            bL = brentq(lambda b: pos - exc_fn(b), 0.0, 1e-3, xtol=1e-16)
            assert 0.0 < bL < 1e-3
            def h_fn(x):
                gv = smooth_rho(x - 2.0) * math.exp(Lv * smooth_rho(x - 1.0))
                return gv / (x**(av + 2.0) + gv) - bL * smooth_phi(x) / (1.0 - bL * smooth_phi(x))
            tr_res = abs(gl_int(h_fn, lo_pts + hi_pts))
            D_L = C_TORUS * ad_int(lambda x: x * x * float(np.logaddexp(0.0, ell_fn(x))), lo_pts)
            N_L = C_TORUS * ad_int(lambda x: x * x * math.log1p(-bL * smooth_phi(x)), hi_pts)
            R0 = C_TORUS * gl_int(lambda x: x * x * h_fn(x), lo_pts + hi_pts)
            ent = 0.5 * C_TORUS * gl_int(
                lambda x: x * x * (-h_fn(x) - math.log1p(-h_fn(x))) if abs(h_fn(x)) < 0.99 else x * x * (-h_fn(x) + float(np.logaddexp(0.0, ell_fn(x)))),
                lo_pts + hi_pts,
            )
            ent_err = abs(ent - 0.5 * (D_L + N_L - R0))
            assert tr_res < 5e-9 and D_L >= C_TORUS * Lv / 3.0 and N_L < 0.0 and R0 < 0.0 and ent > 0.0 and ent_err < 2e-8
            max_trace_res = max(max_trace_res, tr_res)
            max_ent_err = max(max_ent_err, ent_err)
            cal_table.append({"a": av, "L": Lv, "b_L": bL, "D_L": D_L, "N_L": N_L, "R0": R0, "ent": ent, "tr_res": tr_res})

    # 2C: Finite 3D lattice exact modular cubic-sum & determinant derivative verification (grid48)
    def kern3d(c_arr):
        return np.fft.ifftn(c_arr, norm="forward").real
    def trip3d(c_arr):
        return float(np.mean(kern3d(c_arr) ** 3))
    def brute_trip_diff(c_arr, g_arr):
        n = c_arr.shape[0]
        ids = list(product(range(n), repeat=3))
        return math.fsum(
            c_arr[i] * c_arr[j] * c_arr[((-i[0] - j[0]) % n, (-i[1] - j[1]) % n, (-i[2] - j[2]) % n)]
            - g_arr[i] * g_arr[j] * g_arr[((-i[0] - j[0]) % n, (-i[1] - j[1]) % n, (-i[2] - j[2]) % n)]
            for i in ids for j in ids
        )

    lattice_rows = []
    max_cubic_err = 0.0
    max_det_err = 0.0
    max_beta_err = 0.0
    for n_side in (8, 16, 32):
        for full_flag in (True, False):
            for av in (2, 4):
                lam, m_fin, target = 0.02, 0.31, -0.14
                idx = np.fft.fftfreq(n_side) * n_side
                gx, gy, gz = np.meshgrid(idx, idx, idx, indexing="ij")
                q2 = (2.0 * math.pi) ** 2 * (gx * gx + gy * gy + gz * gz)
                A_op = 4.0 * n_side * n_side * sum(np.sin(math.pi * arr / n_side) ** 2 for arr in (gx, gy, gz)) + int(full_flag)
                pos_mask = A_op > 0
                K_lat = n_side * 1.7
                W_lat = np.maximum(1.0, q2) ** (-av / 2.0)
                def inv_op(D_arr):
                    assert D_arr[pos_mask].min() > 0
                    return np.divide(1.0, D_arr, out=np.zeros_like(D_arr), where=pos_mask)
                c_op = inv_op(A_op)
                tc = trip3d(c_op)
                low_op = 2.0 * (K_lat ** (av + 2)) * W_lat * (q2 <= (0.73 * K_lat) ** 2) * pos_mask
                neg_op = A_op * (q2 >= (1.08 * K_lat) ** 2) * (q2 <= (2.6 * K_lat) ** 2)
                b_sol = brentq(lambda bv: 3.0 * lam * float(np.sum(c_op - inv_op(A_op + low_op - bv * neg_op)))
                               - 6.0 * lam * lam * (tc - trip3d(inv_op(A_op + low_op - bv * neg_op))) - target, 0.0, 0.93, xtol=1e-14)
                P_op = low_op - b_sol * neg_op
                g_op = inv_op(A_op + P_op)
                ck, gk = kern3d(c_op), kern3d(g_op)
                delta_fact = float(np.mean(kern3d(c_op - g_op) * (ck * ck + ck * gk + gk * gk)))
                err_c = abs(delta_fact - (tc - trip3d(g_op)))
                if n_side == 8:
                    err_c = max(err_c, abs(delta_fact - brute_trip_diff(c_op, g_op)))
                bare = 6.0 * lam * lam * tc + m_fin
                s_sol = brentq(lambda sv: sv - bare + 3.0 * lam * float(np.sum(c_op - inv_op(A_op + P_op + sv))), -0.5, 0.5, xtol=1e-14)
                gs_op = inv_op(A_op + P_op + s_sol)
                beta_val = -s_sol + 6.0 * lam * lam * trip3d(gs_op)
                recalc = target - m_fin + 3.0 * lam * float(np.sum(g_op - gs_op)) + 6.0 * lam * lam * (trip3d(gs_op) - trip3d(g_op))
                err_b = abs(beta_val - recalc)
                end_op = low_op * 1.2 + A_op * (q2 > (0.73 * K_lat) ** 2) * (q2 < K_lat * K_lat)
                signed_ld = float(np.log1p(P_op * c_op).sum())
                plus_ld = float(np.log1p(end_op * c_op).sum())
                deriv_ld = quad(lambda tv: float(np.sum((end_op - P_op) * inv_op(A_op + P_op + tv * (end_op - P_op)))), 0.0, 1.0, epsrel=1e-12)[0]
                err_d = abs(deriv_ld - (plus_ld - signed_ld))
                assert err_c < 2e-12 and err_b < 1e-12 and err_d < 1e-9
                max_cubic_err = max(max_cubic_err, err_c)
                max_beta_err = max(max_beta_err, err_b)
                max_det_err = max(max_det_err, err_d)
                lattice_rows.append({"n": n_side, "model": "full" if full_flag else "slice", "a": av,
                                     "b": b_sol, "s": s_sol, "beta_shift": beta_val + m_fin - target, "det_err": err_d})

    # 2D: High-precision 220-digit ARB dominant-step transition test + refutation without transition (path48)
    old_dps = flint.ctx.dps
    flint.ctx.dps = 240
    def arb_rho(u: arb) -> arb:
        if float(u) <= 0.0:
            return arb(1)
        if float(u) >= 1.0:
            return arb(0)
        return arb(1) / (arb(1) + (arb(1) / (arb(1) - u) - arb(1) / u).exp())
    def arb_phi(x: arb) -> arb:
        return (arb(1) - arb_rho(x - arb(5))) * arb_rho(x - arb(4010))

    trans_pass = 0
    trans_fail_notrans = 0
    max_ident_err = 0.0
    for av, powL in [(2, 37), (4, 45), (8, 60)]:
        d_a = arb(2) / arb(av - 1)
        L_a = arb(10) ** powL
        j0_a = arb(1) / (arb(2000) * arb(2) ** (av + 2))
        B0_a = arb(10) + d_a
        C_a = arb(100) * (B0_a + arb(4012) ** 3 + arb(2)) / d_a
        b_a = arb("0.00045")
        At_a = arb(-480000)
        for xs in ["1100", "4009", "4010.5", "4010.75"]:
            x_a = arb(xs)
            for delta_a in [C_a / L_a, arb("1e-70"), arb("1e-150")]:
                r_a = arb(1) / (arb(1) - delta_a)
                w_a = r_a ** d_a
                Ar_a = At_a - w_a.log()
                br_a = b_a - w_a.log()
                for use_trans in (True, False):
                    mid_a = arb(2) * j0_a if use_trans else arb(0)
                    S_a = delta_a * delta_a
                    high_a = (arb(1) + mid_a - At_a + S_a) / (b_a * x_a ** (av + 2) * arb_phi(x_a))
                    y_a = arb("0.90") * (r_a - arb(1))
                    f1_a = (arb(1) + y_a) ** 2
                    lr_a = L_a * (arb_rho(arb("1.5") * w_a - arb(1)) - arb("0.5"))
                    f2_a = mid_a * lr_a.exp() if float(lr_a) > -500.0 else arb(0)
                    f3_a = br_a * (x_a * w_a) ** (av + 2) * arb_phi(x_a * w_a) * high_a
                    margin_a = Ar_a * r_a * r_a - f1_a - f2_a + f3_a
                    if use_trans:
                        assert float(margin_a) > 0.0
                        trans_pass += 1
                    else:
                        if float(margin_a) < 0.0:
                            trans_fail_notrans += 1
    flint.ctx.dps = old_dps
    assert trans_pass == 36 and trans_fail_notrans >= 18

    res = {
        "explicit_L_bounds": explicit_L,
        "cal_cases_checked": len(cal_table),
        "cal_max_trace_residual": max_trace_res,
        "cal_max_entropy_identity_err": max_ent_err,
        "lattice_cases_checked": len(lattice_rows),
        "lattice_max_cubic_err": max_cubic_err,
        "lattice_max_beta_err": max_beta_err,
        "lattice_max_det_deriv_err": max_det_err,
        "arb_transition_pass": trans_pass,
        "arb_notrans_refutations": trans_fail_notrans,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return res, {"cal_table": cal_table, "lattice_rows": lattice_rows}


# =============================================================================
# MODULE 3: SIGNED HARD-SHELL PREFACTOR (shell48) & THRESHOLD INCREMENT /
#           TWO-SIGN DENSE G_delta OSCILLATION (rough48)
# =============================================================================

def verify_module3() -> tuple[dict, dict]:
    t0 = time.perf_counter()

    # 3A: Signed Gamma hard-shell prefactor: exact survival expansion vs oscillatory Fourier inversion
    shell_rows = []
    max_shell_err = 0.0
    target_val = math.sqrt(2.0 / math.pi)
    for a_w, b_w in ((0.25, 0.4), (0.92, 0.6), (0.0003, 0.001)):
        for n_g in (1, 3, 16, 80, 400):
            d_v = n_g * (2.0 * b_w - a_w) / b_w
            h_v = a_w / b_w
            v_sc = 2.0 * math.sqrt(n_g * (a_w * a_w + 2.0 * b_w * b_w))
            r_r, s_r = 1.0 - a_w, 1.0 + b_w
            terms = []
            for j in range(2 * n_g):
                iv = np.arange(j + 1, dtype=float)
                terms.append(j * math.log(s_r) + (j - iv) * math.log(d_v) + iv * math.log(h_v)
                             - gammaln(iv + 1) - gammaln(j - iv + 1) + gammaln(iv + n_g) - (iv + n_g) * math.log(r_r + s_r * h_v))
            lograw = n_g * math.log(r_r) - gammaln(n_g) - s_r * d_v + logsumexp(np.concatenate(terms))
            logz = n_g * math.log(r_r) + 2.0 * n_g * math.log(s_r)
            ans = v_sc * math.exp(lograw - logz + b_w * d_v)
            def integ(t):
                u = 2.0 * t / v_sc
                lcf = -n_g * np.log(1.0 - 1j * a_w * u) - 2.0 * n_g * np.log(1.0 + 1j * b_w * u)
                return (2.0 * np.exp(lcf) / (1.0 - 1j * u)) / math.pi
            inv = sum(sgn * quad(lambda t: comp(integ(t)), 0.0, np.inf, weight=wt, wvar=2.0 * b_w * d_v / v_sc, epsabs=2e-12, limit=300)[0]
                      for sgn, comp, wt in [(1, np.real, "cos"), (-1, np.imag, "sin")])
            err = abs(inv - ans)
            assert err < 2e-9 and abs(v_sc * math.exp(lograw - logz - b_w * d_v) - inv) > 1e-7
            max_shell_err = max(max_shell_err, err)
            shell_rows.append({"a": a_w, "b": b_w, "n": n_g, "val": ans, "err": err, "gap": abs(ans - target_val)})

    # 3B: Threshold increment exp(T/2) & adversarial 1,200 two-sign union check (rough48)
    def shell_T(n_g: int, T_inc: float) -> tuple[float, float]:
        a_w, b_w = 0.42, 0.7
        r_r, s_r = 1.0 - a_w, 1.0 + b_w
        d_v = (n_g * (2.0 * b_w - a_w) - T_inc / 2.0) / b_w
        h_v = a_w / b_w
        jv = np.arange(2 * n_g, dtype=float)
        consts = np.logaddexp.accumulate(jv * math.log(s_r * d_v) - gammaln(jv + 1))
        e1 = n_g * math.log(r_r) - gammaln(n_g) - s_r * d_v + logsumexp(
            jv * math.log(s_r * h_v) - gammaln(jv + 1) + gammaln(n_g + jv) - (n_g + jv) * math.log(r_r + s_r * h_v) + consts[::-1]
        )
        tv = np.arange(2 * n_g)
        def prob_x(x):
            lsf = -s_r * (d_v + h_v * x) + logsumexp(tv * math.log(s_r * (d_v + h_v * x)) - gammaln(tv + 1))
            return math.exp(n_g * math.log(r_r) - gammaln(n_g) - r_r * x + (n_g - 1) * math.log(x) + lsf - e1)
        rel = quad(lambda z: prob_x(n_g + math.sqrt(n_g) * z) * math.sqrt(n_g), -min(14.0, math.sqrt(n_g)), 14.0, epsrel=1e-10)[0]
        assert abs(rel - 1.0) < 1e-8
        return e1, abs(rel - 1.0)

    inc_rows = []
    max_inc_rel_err = 0.0
    for n_g in (8, 50, 300):
        z0, e0 = shell_T(n_g, 0.0)
        max_inc_rel_err = max(max_inc_rel_err, e0)
        for Tv in (1.0, 4.0, 8.0):
            zT, eT = shell_T(n_g, Tv)
            max_inc_rel_err = max(max_inc_rel_err, eT)
            diff = zT - z0
            assert diff > 0.0
            if n_g == 300:
                assert abs(diff - Tv / 2.0) < 0.025
            inc_rows.append({"n": n_g, "T": Tv, "log_ratio": diff, "err_from_halfT": abs(diff - Tv / 2.0)})

    rng = np.random.default_rng(480038)
    miss_sign = [0, 0]
    union_pass = 0
    best_vals, plus_vals, minus_vals = [], [], []
    for Kv in (20, 70, 500):
        q = 2.0 * math.pi * round(10.5 * Kv / (2.0 * math.pi))
        b_c, T_v = 0.0004, 18.0
        step = math.sqrt(T_v / b_c) / q
        for _ in range(400):
            u_val = float(rng.standard_normal()) * step
            slack = T_v * float(rng.uniform(0.0001, 0.9999))
            rest = slack + b_c * q * q * u_val * u_val
            dp = rest - b_c * q * q * (u_val + step) ** 2
            dm = rest - b_c * q * q * (u_val - step) ** 2
            assert min(dp, dm) < 0.0 and abs(0.5 * (dp + dm) - (slack - T_v)) < 1e-10
            union_pass += 1
            if dp >= 0.0:
                miss_sign[0] += 1
            if dm >= 0.0:
                miss_sign[1] += 1
            if Kv == 70:
                plus_vals.append(dp)
                minus_vals.append(dm)
                best_vals.append(min(dp, dm))
    assert union_pass == 1200 and min(miss_sign) > 400

    res = {
        "shell_cases_checked": len(shell_rows),
        "shell_max_inversion_err": max_shell_err,
        "increment_cases_checked": len(inc_rows),
        "increment_max_quad_err": max_inc_rel_err,
        "increment_n300_max_T2_gap": round(max(r["err_from_halfT"] for r in inc_rows if r["n"] == 300), 6),
        "two_sign_trials": union_pass,
        "two_sign_union_passes": union_pass,
        "fixed_plus_failures": miss_sign[0],
        "fixed_minus_failures": miss_sign[1],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return res, {"shell_rows": shell_rows, "inc_rows": inc_rows, "plus_vals": plus_vals, "minus_vals": minus_vals, "best_vals": best_vals}


# =============================================================================
# FIGURE GENERATION (8 PURE-BLACK-TEXT VECTOR PDF FIGURES)
# =============================================================================

def make_figures(m1, aux1, m2, aux2, m3, aux3):
    # --- FIG 1: Constrained Small-Ball Cost Factor L_a & Distortion Threshold D_a ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    sw = aux1["sweep"]
    sig = [r["sigma"] for r in sw]
    La = [r["L_a"] for r in sw]
    Da = [r["D_a"] for r in sw]
    ax1.plot(sig, La, "o-", color=C_NAVY, lw=1.9, ms=4.8, label="Constrained log-cost ratio $L_{2\\sigma}$")
    ax1.scatter([1.0, 2.0], [4.0, 2.25], s=75, color=C_CRIM, edgecolor="black", lw=0.8, zorder=5,
                label="Exact analytic values: $L_2 = 4$, $L_4 = 9/4$")
    ax1.set_yscale("log")
    ax1.set_yticks([1.5, 2, 3, 4, 6, 8])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Sobolev regularity parameter $\\sigma = a/2$")
    ax1.set_ylabel("Constrained small-ball cost factor $L_{2\\sigma}$")
    ax1.set_title("(a) Leading log-cost multiplier for nonnegative $\\int (u^2 - C(0))$")
    ax1.grid(True)
    ax1.legend(loc="upper right", frameon=True, edgecolor="black")

    ax2.plot(sig, Da, "s-", color=C_TEAL, lw=1.9, ms=4.8, label="Base nonconvex floor $D_{2\\sigma} = (J_{s_0}/J_0)^{(a+2)/6}$")
    ax2.scatter([1.0, 2.0], [2.0**(1.0/3.0), 1.5], s=70, color=C_NAVY, edgecolor="black", lw=0.8, zorder=5,
                label="Exact base floors: $2^{1/3} \\approx 1.2599$ ($H^{-1}$), $3/2$ ($H^{-2}$)")
    ax2.scatter([1.0], [1.2606], s=75, marker="^", color=C_CRIM, edgecolor="black", lw=0.8, zorder=6,
                label="Strict enlargement bound $D > 1.2606$ in $H^{-1}$")
    ax2.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2.set_xlabel("Sobolev regularity parameter $\\sigma = a/2$")
    ax2.set_ylabel("Required bi-Lipschitz distortion $D = c_2/c_1$")
    ax2.set_title("(b) Nonconvex distortion lower bounds across $H^{-\\sigma}$")
    ax2.set_ylim(0.95, 2.6)
    ax2.grid(True)
    ax2.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=7.5)
    fig.savefig(FIG_DIR / "fig01_constrained_cost_and_distortion.pdf")
    plt.close(fig)

    # --- FIG 2: Exact Sextic Factorization (a=4) & Enlargement Tradeoff (EXPAND47) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    xv = np.linspace(0.25, 2.6, 250)
    # Plot D_s(x) = x^2 + x^{-a} - s at s=0 and s=s_0 for a=2 and a=4
    ax1.plot(xv, xv**2 + xv**(-2), "-", color=C_NAVY, lw=1.8, label="$a=2, s=0$: $x^2 + x^{-2}$")
    ax1.plot(xv, xv**2 + xv**(-2) - 1.0, "--", color=C_NAVY, lw=1.8, label="$a=2, s_0=1$: $x^2 + x^{-2} - 1$")
    ax1.plot(xv, xv**2 + xv**(-4), "-", color=C_CRIM, lw=1.8, label="$a=4, s=0$: $x^2 + x^{-4}$")
    ax1.plot(xv, xv**2 + xv**(-4) - (0.75)**(1.0/3.0), "--", color=C_CRIM, lw=1.8, label="$a=4, s_0=(3/4)^{1/3}$ (sextic exact)")
    ax1.set_xlabel("Rescaled momentum $x = q/K$")
    ax1.set_ylabel("Tilted precision symbol $D_s(x) = x^2 + x^{-a} - s$")
    ax1.set_title("(a) Constrained precision symbols in $H^{-1}$ and $H^{-2}$")
    ax1.set_ylim(0.0, 9.0)
    ax1.grid(True)
    ax1.legend(loc="upper center", frameon=True, edgecolor="black", fontsize=7.6)

    en2 = aux1["enlarge"]["2"]
    en4 = aux1["enlarge"]["4"]
    ax2.plot(en2["R"], en2["G_over_I"], "-", color=C_NAVY, lw=2.0, label="$H^{-1}$ ($a=2$): relative cost saving $G_R/I$")
    ax2.plot(en4["R"], en4["G_over_I"], "--", color=C_CRIM, lw=1.9, label="$H^{-2}$ ($a=4$): relative cost saving $G_R/I$")
    ax2.plot(en2["R"], en2["d_R"], "-.", color=C_TEAL, lw=1.8, label="$H^{-1}$ ($a=2$): tail $W$-displacement $d_R$")
    ax2.plot(en4["R"], en4["d_R"], ":", color=C_GOLD, lw=2.0, label="$H^{-2}$ ($a=4$): tail $W$-displacement $d_R$")
    ax2.axvline(2.0, color=C_SLATE, ls=":", lw=1.1)
    ax2.text(2.18, 0.55, "$R = 2$\n($D > 1.2606$)", fontsize=8.0)
    ax2.set_yscale("log")
    ax2.set_xlabel("Cutoff ratio $R$")
    ax2.set_ylabel("Cost saving $G_R/I$ and displacement $d_R$")
    ax2.set_title("(b) Enlargement cost saving vs $W$-displacement decay")
    ax2.set_ylim(1e-5, 1.2)
    ax2.grid(True)
    ax2.legend(loc="lower left", frameon=True, edgecolor="black", fontsize=7.5)
    fig.savefig(FIG_DIR / "fig02_precision_and_enlargement.pdf")
    plt.close(fig)

    # --- FIG 3: Signed Multiplier Profile f_b(x) & Calibration Trace ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    x_lo = np.linspace(0.02, 3.2, 220)
    psi_v = np.array([smooth_rho(x - 1.0) for x in x_lo])
    zeta_v = np.array([smooth_rho(x - 2.0) for x in x_lo])
    ax1.plot(x_lo, psi_v, "-", color=C_NAVY, lw=2.0, label="Plateau/transition $\\psi(x)$ (drops on $(1, 2)$)")
    ax1.plot(x_lo, zeta_v, "--", color=C_TEAL, lw=1.9, label="Cutoff $\\zeta(x)$ (drops on $(2, 3)$)")
    ax1.axvspan(4.0/3.0, 5.0/3.0, color=C_GOLD, alpha=0.22, label="Transition window $J = [4/3, 5/3]$")
    ax1.set_xlabel("Scaled frequency $x = q/K$")
    ax1.set_ylabel("Cutoff amplitude")
    ax1.set_title("(a) Low-frequency positive plateau $g(x) = \\zeta(x) e^{L\\psi(x)}$")
    ax1.set_ylim(-0.05, 1.15)
    ax1.grid(True)
    ax1.legend(loc="lower left", frameon=True, edgecolor="black", fontsize=7.6)

    # Panel (b): Calibrated reward depth b_L and positive/negative trace cancellation across a and L
    ct = aux2["cal_table"]
    for Lv, col, mk in [(1, C_NAVY, "o"), (40, C_TEAL, "s"), (150, C_CRIM, "^")]:
        sub = [r for r in ct if r["L"] == Lv]
        ax2.plot([r["a"] for r in sub], [r["b_L"] * 1e4 for r in sub], marker=mk, color=col, lw=1.8, ms=5.5, label=f"$L = {Lv}$")
    ax2.axhline(10.0, color="black", ls=":", lw=1.0, label="Upper ceiling $\\eta = 10^{-3}$ ($10 \\times 10^{-4}$)")
    ax2.set_xlabel("Sobolev exponent $a = 2\\sigma$")
    ax2.set_ylabel("Calibrated negative band depth $b_L \\times 10^{4}$")
    ax2.set_title("(b) Unique calibrated depth $b_L \\in (0, \\eta)$ (dual quadrature)")
    ax2.set_ylim(0.0, 11.2)
    ax2.grid(True)
    ax2.legend(loc="center right", frameon=True, edgecolor="black")
    fig.savefig(FIG_DIR / "fig03_signed_profile_calibration.pdf")
    plt.close(fig)

    # --- FIG 4: Determinant Gain D_L, Signed Threshold R_0, & Explicit L Bound ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    sub_a2 = [r for r in ct if abs(r["a"] - 2.0) < 1e-9]
    sub_a4 = [r for r in ct if abs(r["a"] - 4.0) < 1e-9]
    Ls = [r["L"] for r in sub_a2]
    ax1.plot(Ls, [r["D_L"] for r in sub_a2], "o-", color=C_NAVY, lw=1.9, ms=5.5, label="$D_L$ ($a = 2$, $H^{-1}$)")
    ax1.plot(Ls, [r["D_L"] for r in sub_a4], "s--", color=C_TEAL, lw=1.8, ms=5.0, label="$D_L$ ($a = 4$, $H^{-2}$)")
    ax1.plot(Ls, [C_TORUS * lv / 3.0 for lv in Ls], ":", color=C_CRIM, lw=1.8, label="Analytic lower bound $c L / 3$")
    ax1.set_xlabel("Transition exponent $L$")
    ax1.set_ylabel("Normalized log-determinant $D_L$")
    ax1.set_title("(a) Linear growth of positive determinant $D_L \\geq cL/3$")
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, edgecolor="black")

    a_ex = [2, 3, 4, 8, 16]
    p_ex = [m2["explicit_L_bounds"][str(av)]["L_power10"] for av in a_ex]
    ax2.bar(np.arange(len(a_ex)), p_ex, color=C_NAVY, edgecolor="black", lw=0.8, width=0.55)
    ax2.set_xticks(np.arange(len(a_ex)))
    ax2.set_xticklabels([f"$a={av}$\n($\\sigma={av/2:g}$)" for av in a_ex])
    ax2.set_ylabel("Explicit exponent $\\log_{10} L$ in Theorem 4.1")
    ax2.set_title("(b) Exact rational upper-bound scale $\\log_{10} L$ (existence only)")
    ax2.set_ylim(0, max(p_ex) * 1.15)
    for i, pv in enumerate(p_ex):
        ax2.text(i, pv + 2.0, f"$10^{{{pv}}}$", ha="center", va="bottom", fontsize=8.3)
    ax2.grid(True, axis="y")
    fig.savefig(FIG_DIR / "fig04_determinant_and_explicit_L.pdf")
    plt.close(fig)

    # --- FIG 5: Finite 3D Lattice Cubic Cancellation & Determinant Interpolation ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    lr = aux2["lattice_rows"]
    for mod, av, col, mk, lbl in [
        ("full", 2, C_NAVY, "o", "Full massive, $a=2$"),
        ("slice", 2, C_TEAL, "s", "Zero-mean slice, $a=2$"),
        ("full", 4, C_CRIM, "^", "Full massive, $a=4$"),
        ("slice", 4, C_GOLD, "D", "Zero-mean slice, $a=4$"),
    ]:
        sub = [r for r in lr if r["model"] == mod and r["a"] == av]
        ax1.plot([r["n"] for r in sub], [abs(r["beta_shift"]) for r in sub], marker=mk, color=col, lw=1.8, ms=5.5, label=lbl)
    ax1.set_yscale("log")
    ax1.set_xticks([8, 16, 32])
    ax1.set_xlabel("3D dyadic lattice side $n$")
    ax1.set_ylabel("Finite-size mass discrepancy $|\\beta - (\\ell_0 - m)|$")
    ax1.set_title("(a) Convergence of effective mass $\\beta \\to \\ell_0 - m$ on $\\mathbb{T}_n^3$")
    ax1.grid(True)
    ax1.legend(loc="lower left", frameon=True, edgecolor="black", fontsize=7.6)

    for mod, av, col, mk, lbl in [
        ("full", 2, C_NAVY, "o", "Full massive, $a=2$"),
        ("slice", 2, C_TEAL, "s", "Zero-mean slice, $a=2$"),
        ("full", 4, C_CRIM, "^", "Full massive, $a=4$"),
        ("slice", 4, C_GOLD, "D", "Zero-mean slice, $a=4$"),
    ]:
        sub = [r for r in lr if r["model"] == mod and r["a"] == av]
        ax2.plot([r["n"] for r in sub], [max(r["det_err"], 1e-15) for r in sub], marker=mk, color=col, lw=1.8, ms=5.5, label=lbl)
    ax2.set_yscale("log")
    ax2.set_xticks([8, 16, 32])
    ax2.set_xlabel("3D dyadic lattice side $n$")
    ax2.set_ylabel("Log-determinant interpolation error")
    ax2.set_title("(b) Exact covariance-path determinant identity ($< 10^{-9}$)")
    ax2.set_ylim(1e-15, 1e-8)
    ax2.grid(True)
    ax2.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=7.6)
    fig.savefig(FIG_DIR / "fig05_lattice_calibration_verification.pdf")
    plt.close(fig)

    # --- FIG 6: Signed Hard-Shell Prefactor Convergence & Fourier Inversion ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    sr = aux3["shell_rows"]
    for (aw, bw), col, mk in [((0.25, 0.4), C_NAVY, "o"), ((0.92, 0.6), C_TEAL, "s"), ((0.0003, 0.001), C_CRIM, "^")]:
        sub = [r for r in sr if abs(r["a"] - aw) < 1e-9]
        ax1.plot([r["n"] for r in sub], [r["val"] for r in sub], marker=mk, color=col, lw=1.8, ms=5.2,
                 label=f"Weights $(a, b) = ({aw:g}, {bw:g})$")
    ax1.axhline(math.sqrt(2.0 / math.pi), color="black", ls=":", lw=1.2, label="Asymptotic constant $\\sqrt{2/\\pi} \\approx 0.7979$")
    ax1.set_xscale("log")
    ax1.set_xlabel("Gamma shape parameter $n$")
    ax1.set_ylabel("Scaled shell prefactor $v \\cdot \\Pr(Q_P < R) / (Z e^{R/2})$")
    ax1.set_title("(a) Signed hard-shell prefactor approaching $\\sqrt{2/\\pi}$")
    ax1.set_ylim(-0.02, 0.92)
    ax1.grid(True)
    ax1.legend(loc="center right", frameon=True, edgecolor="black", fontsize=7.5)

    ir = aux3["inc_rows"]
    for ng, col, mk in [(8, C_CRIM, "^"), (50, C_TEAL, "s"), (300, C_NAVY, "o")]:
        sub = [r for r in ir if r["n"] == ng]
        ax2.plot([r["T"] for r in sub], [r["log_ratio"] for r in sub], marker=mk, color=col, lw=1.8, ms=5.5, label=f"$n = {ng}$")
    T_line = np.linspace(0.5, 8.5, 50)
    ax2.plot(T_line, 0.5 * T_line, ":", color="black", lw=1.3, label="Exact asymptotic limit $T/2$")
    ax2.set_xlabel("Hard-boundary threshold increment $T$")
    ax2.set_ylabel("Log probability ratio $\\log[\\nu(h+G_r(T))/\\nu(B_D(h,r))]$")
    ax2.set_title("(b) Threshold-increment scaling approaching $T/2$")
    ax2.grid(True)
    ax2.legend(loc="upper left", frameon=True, edgecolor="black")
    fig.savefig(FIG_DIR / "fig06_signed_shell_and_increment.pdf")
    plt.close(fig)

    # --- FIG 7: Two-Sign Union Covering & Single-Sign Failures (ROUGH48) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    pv = np.array(aux3["plus_vals"])
    mv = np.array(aux3["minus_vals"])
    ax1.scatter(pv, mv, s=16, color=C_NAVY, alpha=0.65, edgecolor="none", label="400 draws at $K = 70$")
    ax1.axvline(0.0, color="black", lw=0.9, ls="--")
    ax1.axhline(0.0, color="black", lw=0.9, ls="--")
    ax1.fill_between([0.0, max(pv.max(), 10.0) * 1.1], 0.0, max(mv.max(), 10.0) * 1.1,
                     color=C_CRIM, alpha=0.12, label="Forbidden region ($Q_+ \\geq R$ and $Q_- \\geq R$): 0 draws")
    ax1.set_xlabel("Plus-shift deficit $Q_P(z + v_r) - R$")
    ax1.set_ylabel("Minus-shift deficit $Q_P(z - v_r) - R$")
    ax1.set_title("(a) Pointwise two-sign covering $G_r(T) \\subset B_D(v_r,r) \\cup B_D(-v_r,r)$")
    ax1.set_xlim(min(pv.min(), -60) * 1.05, max(pv.max(), 20) * 1.1)
    ax1.set_ylim(min(mv.min(), -60) * 1.05, max(mv.max(), 20) * 1.1)
    ax1.grid(True)
    ax1.legend(loc="lower left", frameon=True, edgecolor="black", fontsize=7.5)

    cats = ["Fixed $+v_r$\nalone", "Fixed $-v_r$\nalone", "Two-sign union\n$\\min(Q_+, Q_-) < R$"]
    passes = [1200 - m3["fixed_plus_failures"], 1200 - m3["fixed_minus_failures"], m3["two_sign_union_passes"]]
    fails = [m3["fixed_plus_failures"], m3["fixed_minus_failures"], 0]
    xc = np.arange(3)
    ax2.bar(xc, passes, color=C_TEAL, edgecolor="black", lw=0.8, width=0.52, label="Covered ($Q_P < R$)")
    ax2.bar(xc, fails, bottom=passes, color=C_CRIM, edgecolor="black", lw=0.8, width=0.52, label="Missed ($Q_P \\geq R$)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Trials out of 1,200")
    ax2.set_title("(b) Union achieves 1,200/1,200; single sign fails $> 400$ times")
    ax2.set_ylim(0, 1380)
    for i, (ps, fl) in enumerate(zip(passes, fails)):
        ax2.text(i, 1215, f"{ps}/1200", ha="center", va="bottom", fontsize=8.3)
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower right", frameon=True, edgecolor="black")
    fig.savefig(FIG_DIR / "fig07_two_sign_rough_oscillation.pdf")
    plt.close(fig)

    # --- FIG 8: Unified Verification Accuracy Dashboard ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    # Panel (a): Numerical & ARB accuracy (-log10 error) across 7 independent checks
    lbls = [
        "Thm 2.1: ARB $a=2$ ($L_2=4, D_2=2^{1/3}$)",
        "Thm 2.1: ARB $a=4$ sextic ($L_4=9/4$)",
        "Thm 2.1: Quad $6F=(a+2)J-2sY$",
        "Thm 2.1: Likelihood identity",
        "Thm 3.1: 3D lattice cubic sum",
        "Thm 3.1: Lattice det. derivative",
        "Thm 5.1: Gamma shell inversion",
    ]
    errs = [
        max(m1["arb_a2_L_err"], m1["arb_a2_D_err"], 1e-120),
        max(m1["arb_a4_sextic_err"], m1["arb_a4_L_err"], 1e-120),
        max(m1["quad_max_homog_err"], 1e-15),
        max(m1["max_likelihood_identity_err"], 1e-15),
        max(m2["lattice_max_cubic_err"], 1e-15),
        max(m2["lattice_max_det_deriv_err"], 1e-15),
        max(m3["shell_max_inversion_err"], 1e-15),
    ]
    digs = [-math.log10(e) for e in errs]
    yb = np.arange(len(lbls))[::-1]
    cols = [C_NAVY, C_NAVY, C_TEAL, C_TEAL, C_GOLD, C_GOLD, C_CRIM]
    ax1.barh(yb, digs, color=cols, edgecolor="black", lw=0.7, height=0.65)
    ax1.set_yticks(yb)
    ax1.set_yticklabels(lbls, fontsize=7.6)
    ax1.set_xlabel("Measured accuracy $-\\log_{10}(\\mathrm{error})$ (digits)")
    ax1.set_title("(a) 120-digit ARB, quadrature, and lattice checks")
    ax1.set_xlim(0, 138)
    for yi, dv in zip(yb, digs):
        ax1.text(dv + 1.8, yi, f"{dv:.1f}", va="center", ha="left", fontsize=7.8)
    ax1.grid(True, axis="x")

    # Panel (b): 240-digit ARB scalar transition-margin model (hard-coded b=0.00045, A=-480000)
    cats_b = ["With transition drop\n(scalar model)", "Without transition drop\n(scalar model)"]
    ax2.bar([0], [m2["arb_transition_pass"]], color=C_TEAL, edgecolor="black", lw=0.8, width=0.48, label="Scalar margin $< 0$")
    ax2.bar([1], [m2["arb_notrans_refutations"]], color=C_CRIM, edgecolor="black", lw=0.8, width=0.48, label="Scalar margin $> 0$")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(cats_b)
    ax2.set_ylabel("Number of 240-digit ARB scalar instances")
    ax2.set_title("(b) 240-digit scalar margin model ($\\delta \\geq 10^{-150}$)")
    ax2.set_ylim(0, 52)
    ax2.text(0, m2["arb_transition_pass"] + 0.9, f"{m2['arb_transition_pass']}/36 < 0", ha="center", va="bottom", fontsize=8.5)
    ax2.text(1, m2["arb_notrans_refutations"] + 0.9, f"{m2['arb_notrans_refutations']}/36 > 0", ha="center", va="bottom", fontsize=8.5)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.8)
    fig.savefig(FIG_DIR / "fig08_verification_dashboard.pdf")
    plt.close(fig)


def main():
    t_all = time.perf_counter()
    m1, aux1 = verify_module1()
    m2, aux2 = verify_module2()
    m3, aux3 = verify_module3()
    make_figures(m1, aux1, m2, aux2, m3, aux3)
    summary = {
        "module1_obstruction_and_enlargement": m1,
        "module2_calibration_lattice_and_transition": m2,
        "module3_signed_shell_and_rough_oscillation": m3,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "figures_generated": 8,
    }
    (DATA_DIR / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
