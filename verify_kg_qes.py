#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
End-to-End Verification Script for:
"Quasi-Exactly Solvable Klein-Gordon Family with Energy-Dependent Couplings
in a Cosmic-String and Global-Monopole Background"
Author: Mabrouk BRAGDI

HOW TO RUN:
-----------
1. Requirements: Python >= 3.8 with NumPy and SciPy:
       pip install -r requirements.txt
2. Run (auto-detects the newest .tex in the folder, or pass path explicitly):
       python verify_kg_qes.py Quasi-Exactly_Solvable_Klein-Gordon.tex
3. The script exits with a non-zero status if any check fails.
"""

import re
import sys
import os
import glob
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh_tridiagonal
from scipy.special import eval_genlaguerre
from numpy.polynomial import chebyshev as C, polynomial as P

_trapz = getattr(np, "trapezoid", None) or np.trapz


def _find_tex():
    """Use a .tex path given on the command line; otherwise the newest .tex nearby."""
    for a in sys.argv[1:]:
        if a.lower().endswith(".tex"):
            return a
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    cands = []
    for d in {here, os.getcwd()}:
        cands += glob.glob(os.path.join(d, "v_*.tex")) + glob.glob(os.path.join(d, "*.tex"))
    cands = [c for c in cands if os.path.isfile(c)]
    return max(cands, key=os.path.getmtime) if cands else None


TEX_PATH = _find_tex()


def jacobi_polar_solutions(m):
    """
    Construct all m+1 degree-m monic polynomial solutions of:
        y(1-y^2)p'' + (1-2y^2)p' + (m(m+1)y + d1)p = 0
    using the symmetrized irreducible Jacobi matrix of Theorem (Heine-Stieltjes).
    Returns a list of (d1, monic_coeffs_ascending, roots) sorted by d1 ascending.
    """
    if m == 0:
        return [(0.0, np.array([1.0]), np.array([]))]

    # Symmetrized tridiagonal Jacobi matrix S = D^{-1} A D:
    # A_{j-1,j} = j^2, A_{j+1,j} = a_j = (m-j)(m+j+1)
    # Symmetrized off-diagonal: e_j = (j+1) * sqrt(a_j), diagonal = 0
    diag = np.zeros(m + 1)
    a_j = np.array([(m - j) * (m + j + 1) for j in range(m)], dtype=float)
    off = np.array([(j + 1) * np.sqrt(a_j[j]) for j in range(m)], dtype=float)

    # Diagonal similarity scale factors s_0 = 1, s_{j+1} = s_j * sqrt(a_j)/(j+1)
    scale = np.ones(m + 1)
    for j in range(m):
        scale[j + 1] = scale[j] * np.sqrt(a_j[j]) / (j + 1.0)

    evals, evecs = eigh_tridiagonal(diag, off)  # ascending eigenvalues of A
    solutions = []
    # Since A p = -d1 p, ascending d1 corresponds to reversed eigenvalues
    for idx in range(m, -1, -1):
        d1 = -float(evals[idx])
        c = scale * evecs[:, idx]
        c = c / c[-1]  # monic normalization
        roots = np.sort(np.roots(c[::-1]).real)
        solutions.append((d1, c, roots))
    return solutions


# =============================================================================
# PART 1: Polar Bethe Roots (m = 3), Jacobi Cross-Check & ODE Residuals
# =============================================================================
def verify_m3_polar_roots():
    print("=" * 85)
    print("PART 1: m = 3 POLAR ROOTS, JACOBI CROSS-CHECK & ODE RESIDUALS")
    print("=" * 85)

    disc = 53**2 - 4 * 18 * 9  # 2161
    sqrt_disc = np.sqrt(disc)
    u_plus = (53.0 + sqrt_disc) / 36.0
    u_minus = (53.0 - sqrt_disc) / 36.0

    branches = [
        ("Branch 1", -np.sqrt(u_plus)),
        ("Branch 2", -np.sqrt(u_minus)),
        ("Branch 3", +np.sqrt(u_minus)),
        ("Branch 4", +np.sqrt(u_plus)),
    ]

    jacobi_sols = jacobi_polar_solutions(3)
    y_grid = np.linspace(-0.99, 0.99, 2000)

    ode_res = []
    for (name, s1), (d1_jac, c_jac, roots_jac) in zip(branches, jacobi_sols):
        d1 = 6.0 * s1
        s2 = (6.0 * s1**2 - 9.0) / 10.0
        s3 = s1 * (18.0 * s1**2 - 47.0) / 60.0

        roots = np.sort(np.roots([1.0, -s1, s2, -s3]))
        assert np.all(np.isreal(roots)), f"Roots in {name} must be strictly real!"
        assert np.all(np.abs(roots) < 1.0), f"Roots in {name} must lie in (-1, 1)!"

        # Independent cross-check against Jacobi matrix eigensolver
        d1_diff = abs(d1 - d1_jac)
        root_diff = np.max(np.abs(roots - roots_jac))
        assert d1_diff < 1e-13 and root_diff < 1e-13, (
            f"Jacobi mismatch in {name}: |dd1|={d1_diff:.2e}, |dr|={root_diff:.2e}"
        )

        # Bethe equation residual
        bethe_res = []
        for i in range(3):
            pw = sum(2.0 / (roots[i] - roots[j]) for j in range(3) if j != i)
            field = (1.0 - 2.0 * roots[i]**2) / (roots[i] * (1.0 - roots[i]**2))
            bethe_res.append(abs(pw + field))
        max_bethe = max(bethe_res)

        # Operator residual: F(y) = y(1-y^2)Theta'' + (1-2y^2)Theta' + (12y + d1)Theta
        th = y_grid**3 - s1 * y_grid**2 + s2 * y_grid - s3
        d_th = 3.0 * y_grid**2 - 2.0 * s1 * y_grid + s2
        d2_th = 6.0 * y_grid - 2.0 * s1
        Fy = (
            y_grid * (1.0 - y_grid**2) * d2_th
            + (1.0 - 2.0 * y_grid**2) * d_th
            + (12.0 * y_grid + d1) * th
        )
        max_ode = np.max(np.abs(Fy))
        ode_res.append(max_ode)

        assert max_ode < 1e-13, f"ODE residual in {name} exceeds tolerance!"
        assert max_bethe < 1e-12, f"Bethe residual in {name} exceeds tolerance!"

        print(
            f"{name:<9} | d1: {d1:+8.4f} | Roots: [{roots[0]:+.4f}, {roots[1]:+.4f}, {roots[2]:+.4f}] "
            f"| N+: {np.sum(roots > 0)} | |dr_Jac|: {root_diff:.1e} | Max ODE: {max_ode:.2e}"
        )
    print(">> All m = 3 roots, Jacobi cross-checks, bounds, and residuals verified.")
    return ode_res


# =============================================================================
# PART 2: Relativistic Klein-Gordon Energy Solver & Table Generation
# =============================================================================
def solve_kg_energy(n, l, m, alpha, beta, M0=1.0, a0=-2.0, a1=1.0, a2=1.0):
    lambda_eff = (m * (m + 1.0)) / (beta**2) + (l**2) / ((alpha * beta)**2)

    def res(E):
        EpM = E + M0
        lhs = E**2 - M0**2 - EpM * a0
        rhs = (
            2.0 * np.sqrt(a1 * EpM) * np.sqrt(EpM * a2 + lambda_eff + 0.25)
            + 4.0 * np.sqrt(a1 * EpM) * (n + 0.5)
        )
        return lhs - rhs

    # Bracket over the entire physical region E > -M0 (no assumption E > M0)
    E_sol = brentq(res, -M0 + 1e-10, 50.0, xtol=1e-13)
    assert E_sol > M0, f"Expected E > M0, got {E_sol}"
    return E_sol


def generate_and_verify_table():
    print("\n" + "=" * 85)
    print("PART 2: EXACT RELATIVISTIC SPECTRUM (INCLUDING l=0, m=2,4 FIXED-HAMILTONIAN STATES)")
    print("=" * 85)

    # Includes both fixed-Hamiltonian states (l=0, even m, d1=0) and l>=1 QES rows
    states = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 0, 2),
        (1, 0, 2),
        (0, 0, 4),
        (1, 0, 4),
        (1, 1, 1),
        (1, 2, 1),
        (1, 2, 2),
        (2, 2, 2),
    ]

    geoms = [
        ("Flat (1, 1)", 1.0, 1.0),
        ("String (0.6, 1)", 0.6, 1.0),
        ("Monopole (1, 0.7)", 1.0, 0.7),
        ("Composite (0.6, 0.7)", 0.6, 0.7),
    ]

    header = f"{'State (n, l, m)':<16}" + "".join(f" | {name:<18}" for name, _, _ in geoms)
    print(header)
    print("-" * len(header))

    table_data = {}
    for n, l, m in states:
        row = [f"({n}, {l}, {m})"]
        for _, a, b in geoms:
            E_val = solve_kg_energy(n, l, m, a, b)
            row.append(f"{E_val:<18.5f}")
            table_data[(n, l, m, a, b)] = E_val
        print(f"{row[0]:<16} | " + " | ".join(row[1:]))

    print("\nDetuning factors zeta_n = 2 M0 / (E_n + M0) for the states above:")
    for n, l, m in states:
        zetas = [f"{2.0 / (table_data[(n, l, m, a, b)] + 1.0):<18.4f}" for _, a, b in geoms]
        print(f"({n}, {l}, {m})        | " + " | ".join(zetas))

    return table_data, states, geoms


def check_table_against_tex(table_data, geoms, tex):
    """Verify every energy table row present in the .tex file against computed values."""
    rows = re.findall(
        r"\$\((\d), (\d), (\d)\)\$\s*&\s*\$([\d.]+)\$\s*&\s*\$([\d.]+)\$\s*&\s*\$([\d.]+)\$\s*&\s*\$([\d.]+)\$",
        tex,
    )
    assert len(rows) >= 6, f"Expected at least 6 energy table rows in tex, found {len(rows)}"
    checked = 0
    for r in rows:
        n, l, m = map(int, r[:3])
        for txt, (_, a, b) in zip(r[3:], geoms):
            val = table_data.get((n, l, m, a, b), solve_kg_energy(n, l, m, a, b))
            assert abs(float(txt) - val) < 6e-6, (
                f"Table cell ({n},{l},{m}) alpha={a}, beta={b}: tex {txt} vs computed {val:.5f}"
            )
            checked += 1
    print(f">> All {checked} energy cells ({len(rows)} rows) in {TEX_PATH} match computed values (|diff| < 6e-6).")


def check_residuals_against_tex(ode_res, tex):
    """Appendix table: both tex and computed residuals must lie at machine precision (< 1e-13)."""
    vals = re.findall(r"\$(\d\.\d) \\times 10\^\{-(\d+)\}\$", tex)
    assert len(vals) == 4, "Expected 4 residual entries in tex appendix"
    for (mant, ex), r in zip(vals, ode_res):
        t = float(mant) * 10.0 ** (-int(ex))
        assert r < 1e-13 and t < 1e-13, (
            f"Appendix residual {t:.1e} or computed {r:.1e} exceeds tolerance (1e-13)"
        )
    print(">> Appendix A residuals in tex and computed ODE residuals are both < 1e-13.")


# =============================================================================
# PART 3: Non-Relativistic Limit Contraction (c -> infinity)
# =============================================================================
def verify_nr_limit_robust():
    print("\n" + "=" * 85)
    print("PART 3: NON-RELATIVISTIC LIMIT CONTRACTION (O(1/c^2) CONVERGENCE)")
    print("=" * 85)

    n, l, m = 1, 1, 1
    alpha, beta = 0.6, 0.7
    M0, a0, a1, a2 = 1.0, -2.0, 1.0, 1.0
    lambda_eff = (m * (m + 1.0)) / (beta**2) + (l**2) / ((alpha * beta)**2)

    E_NR_exact = (
        a0
        + 2.0 * np.sqrt(a1 * a2 + (a1 / (2.0 * M0)) * (lambda_eff + 0.25))
        + 4.0 * np.sqrt(a1 / (2.0 * M0)) * (n + 0.5)
    )
    print(f"Target state (1,1,1) in Composite Defect. Exact E_NR = {E_NR_exact:.8f}\n")
    print(f"{'c (speed of light)':<20} | {'E_rel - M0*c^2':<20} | {'Abs Error':<16} | {'Error * c^2':<15}")
    print("-" * 75)

    c_list = [10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0]
    errors = []

    for c in c_list:
        def res_c(E_kin):
            EpM = 2.0 * M0 + E_kin / (c**2)
            lhs = E_kin * (2.0 * M0 + E_kin / (c**2)) - EpM * a0
            rhs = (
                2.0 * np.sqrt(a1 * EpM) * np.sqrt(EpM * a2 + lambda_eff + 0.25)
                + 4.0 * np.sqrt(a1 * EpM) * (n + 0.5)
            )
            return lhs - rhs

        lower_bound = max(-0.5 * M0 * c**2, -1.5)
        upper_bound = E_NR_exact + 20.0
        E_kin_sol = brentq(res_c, lower_bound, upper_bound, xtol=1e-12)
        err = abs(E_kin_sol - E_NR_exact)
        errors.append(err)
        print(f"c = {c:<16.1f} | {E_kin_sol:<20.8f} | {err:<16.2e} | {err * (c**2):<15.4f}")

    scaling_ratio = errors[-1] * (c_list[-1]**2)
    assert abs(scaling_ratio - errors[-2] * (c_list[-2]**2)) / scaling_ratio < 0.05
    print(">> Convergence rate verified: |E_rel - M0*c^2 - E_NR| = O(1/c^2).")


# =============================================================================
# PART 4: Grid Verification of Benchmark Root Uniqueness & Monotonicity
# =============================================================================
def verify_unique_root_grid():
    print("\n" + "=" * 85)
    print("PART 4: NUMERICAL GRID CHECK OF DISPERSION ROOT UNIQUENESS (M0=1,a0=-2,a1=a2=1)")
    print("=" * 85)
    w = np.linspace(1e-6, 12.0, 400001)
    for lam in [0.0, 0.5, 2.0, 7.3, 20.0]:
        prev = -np.inf
        for n in range(0, 7):
            g = w**3 - 2.0 * np.sqrt(w**2 + lam + 0.25) - 2.0 * (2 * n + 1)
            sign_changes = np.count_nonzero(np.diff(np.sign(g)) != 0)
            assert sign_changes == 1, f"lam={lam}, n={n}: {sign_changes} roots"
            w_star = w[np.argmax(g > 0)]
            E = w_star**2 - 1.0
            assert E > 1.0, "root below rest mass"
            assert E > prev, "energies not strictly increasing in n"
            prev = E
    print(">> Grid check passed for all tested (lambda, n): 1 root E>-1, with E>M0 and increasing in n.")


# =============================================================================
# PART 5: End-to-End Verification with FULL Couplings & ALL m+1 Branches of d1
# =============================================================================
# Fixed representative nonzero values for all free parameters (c1=c4=-c7 nonzero)
FREE = dict(b1=0.15, b4=0.25, b6=0.30, b5=0.20, c0=0.10, c1=0.25, c2=0.40, c5=-0.40)


def couplings(l, alpha, beta, E, d1):
    """All b_k, c_k of the benchmark member for which state (n,l,m) with energy E is QES-exact."""
    Meff = 0.5 * (E + 1.0)
    nu = l**2 / alpha**2 - 2 * Meff * beta**2 * (FREE["c2"] + FREE["c5"])
    k = 2 * Meff * beta**2
    b = dict(b1=FREE["b1"], b4=FREE["b4"], b6=FREE["b6"], b5=FREE["b5"])
    b["b3"] = -b["b1"]
    b["b9"] = b["b4"]
    b["b2"] = b["b6"] - b["b9"]
    b["b0"] = -b["b5"] - b["b6"]
    b["b7"] = -nu / k
    b["b8"] = -d1 / k - b["b1"]
    c = dict(c0=FREE["c0"], c1=FREE["c1"], c2=FREE["c2"], c4=FREE["c1"], c5=FREE["c5"], c7=-FREE["c1"])
    c["c6"] = -c["c0"] - c["c2"]
    c["c3"] = c["c0"] + c["c2"] - c["c5"]
    return b, c, Meff, nu


def V2_full(th, b):
    s, c2 = np.sin(th), np.cos(th)**2
    return (
        sum(b[f"b{k}"] * s**k for k in range(5)) / (c2 * s**2)
        + (b["b5"] + b["b6"] * c2 + b["b7"] * c2**2) / (c2 * s**2)
        + (b["b8"] + b["b9"] * s) / s
    )


def V3_full(ph, c):
    s, c2 = np.sin(ph), np.cos(ph)**2
    return (
        (c["c0"] + c["c1"] * s + c["c2"] * c2) / s**2
        + (c["c3"] + c["c4"] * s + c["c5"] * s**2) / c2
        + (c["c6"] + c["c7"] * s) / (c2 * s**2)
    )


def end_to_end_cell(n, l, m, alpha, beta, E):
    sols = jacobi_polar_solutions(m)
    th = np.concatenate([
        np.linspace(0.05, np.pi / 2 - 0.03, 400),
        np.linspace(np.pi / 2 + 0.03, np.pi - 0.05, 400),
    ])
    y = np.sin(th)
    ph = np.concatenate([
        np.linspace(0.05, np.pi / 2 - 0.03, 300),
        np.linspace(np.pi / 2 + 0.03, np.pi - 0.05, 300),
    ])
    x = np.sin(ph)
    lam = m * (m + 1) / beta**2 + l**2 / (alpha * beta)**2  # c2 + c5 = 0

    max_rp = 0.0
    max_ra = 0.0
    # Test ALL m+1 admissible accessory values d1 for each degree m
    for d1, p, _ in sols:
        b, c, Meff, nu = couplings(l, alpha, beta, E, d1)
        k = 2 * Meff * beta**2

        T = P.polyval(y, p)
        T1 = P.polyval(y, P.polyder(p))
        T2 = P.polyval(y, P.polyder(p, 2))
        res_pol = (1 - y**2) * T2 + (1 - 2 * y**2) / y * T1 + (beta**2 * lam - nu / y**2 - k * V2_full(th, b)) * T
        max_rp = max(max_rp, np.max(np.abs(res_pol)))

        cf = np.zeros(l + 1)
        cf[l] = 1.0
        F = C.chebval(x, cf)
        F1 = C.chebval(x, C.chebder(cf))
        F2 = C.chebval(x, C.chebder(cf, 2)) if l >= 2 else 0 * x
        res_az = (1 - x**2) * F2 - x * F1 + alpha**2 * (nu - k * V3_full(ph, c)) * F
        max_ra = max(max_ra, np.max(np.abs(res_az)))

    # Radial equation finite-difference check
    L, N = 6.0, 6000
    r = np.linspace(0, L, N + 2)[1:-1]
    h = r[1] - r[0]
    Meff = 0.5 * (E + 1.0)
    pot = (2 * Meff) * r**2 + (2 * Meff + lam) / r**2
    ev = eigh_tridiagonal(2 / h**2 + pot, -np.ones(N - 1) / h**2, select="i", select_range=(0, n))[0]
    kappa = E**2 - 1.0 - 2 * Meff * (-2.0)
    return max_rp, max_ra, abs(ev[n] - kappa)


def verify_end_to_end(table_data, states, geoms):
    print("\n" + "=" * 85)
    print("PART 5: END-TO-END CHECK WITH FULL POTENTIALS (ALL m+1 BRANCHES OF d1)")
    print("=" * 85)
    worst = [0.0, 0.0, 0.0]
    for (n, l, m) in states:
        for _, a, bt in geoms:
            E = table_data[(n, l, m, a, bt)]
            rp, ra, rr = end_to_end_cell(n, l, m, a, bt, E)
            worst = [max(worst[0], rp), max(worst[1], ra), max(worst[2], rr)]
            assert rp < 1e-8, f"polar residual {rp:.1e} at {(n,l,m,a,bt)}"
            assert ra < 1e-8, f"azimuthal residual {ra:.1e} at {(n,l,m,a,bt)}"
            assert rr < 2e-3, f"radial eigenvalue mismatch {rr:.1e} at {(n,l,m,a,bt)}"
    print(f"Worst polar residual (all d1 branches) : {worst[0]:.1e}")
    print(f"Worst azimuthal residual               : {worst[1]:.1e}")
    print(f"Worst radial |eig - kappa|             : {worst[2]:.1e}  (finite-difference, h = 1e-3)")
    print(">> All states and all m+1 branches verified against the full separated ODEs.")

    # Tuning sensitivity control
    n, l, m, a, bt = 1, 1, 1, 0.6, 0.7
    E = table_data[(n, l, m, a, bt)]
    d1, p, _ = jacobi_polar_solutions(m)[-1]
    b, c, Meff, nu = couplings(l, a, bt, E, d1)
    E2 = table_data[(2, 2, 2, a, bt)]
    Meff2 = 0.5 * (E2 + 1.0)
    k2 = 2 * Meff2 * bt**2
    th = np.linspace(0.1, 1.4, 300)
    y = np.sin(th)
    lam = m * (m + 1) / bt**2 + l**2 / (a * bt)**2
    T = P.polyval(y, p)
    T1 = P.polyval(y, P.polyder(p))
    T2 = P.polyval(y, P.polyder(p, 2))
    res = (1 - y**2) * T2 + (1 - 2 * y**2) / y * T1 + (bt**2 * lam - nu / y**2 - k2 * V2_full(th, b)) * T
    ctrl_res = np.max(np.abs(res))
    assert ctrl_res > 10.0
    print(f">> Control: couplings tuned for E={E:.3f} used at E={E2:.3f} give polar residual {ctrl_res:.2f}.")


def check_coupling_table_against_tex(table_data, tex):
    rows = re.findall(
        r"\$\((\d), (\d), (\d)\)\$\s*&\s*\$(-[\d.]+)\$\s*&\s*\$(-[\d.]+)\$\s*&\s*\$(-[\d.]+)\$\s*&\s*\$(-[\d.]+)\$",
        tex,
    )
    assert len(rows) == 4, f"Expected 4 coupling rows in tex, found {len(rows)}"
    geo = [(1.0, 1.0), (0.6, 1.0), (1.0, 0.7), (0.6, 0.7)]
    for r in rows:
        n, l, m = map(int, r[:3])
        for txt, (a, bt) in zip(r[3:], geo):
            E = table_data.get((n, l, m, a, bt), solve_kg_energy(n, l, m, a, bt))
            b7 = -l**2 / (a**2 * bt**2 * (E + 1.0))
            assert abs(float(txt) - b7) < 6e-5, f"b7* mismatch at {(n,l,m,a,bt)}: {txt} vs {b7:.5f}"
    print(">> All 16 couplings b7* in the tex agree with b7* = -l^2/(alpha^2 beta^2 (E+M0)).")


# =============================================================================
# PART 6: KG Charge Positivity in ALL Fixed-Hamiltonian Sectors (l=0, d1=0, m even)
# =============================================================================
def verify_kg_charge(n_max=12):
    print("\n" + "=" * 85)
    print("PART 6: KG CHARGE <E - V> >= M0 FOR FIXED-HAMILTONIAN SECTORS (l=0, d1=0, even m)")
    print("=" * 85)
    r = np.linspace(1e-4, 14.0, 400001)
    V1 = -2.0 + r**2 + 1.0 / r**2
    assert np.all(V1 >= 0.0)

    for m in [0, 2, 4]:
        for beta in [1.0, 0.7]:
            lam = m * (m + 1.0) / (beta**2)
            out = {}
            for n in range(n_max + 1):
                E = solve_kg_energy(n, 0, m, 1.0, beta)
                Meff = 0.5 * (E + 1.0)
                Lam = 2 * Meff + lam
                a = np.sqrt(Lam + 0.25)
                sc = (2 * Meff)**0.25
                rho2 = (sc * r)**2
                R = (sc * r)**(a + 0.5) * np.exp(-rho2 / 2) * eval_genlaguerre(n, a, rho2)
                N = _trapz(R**2, r)
                ratio = _trapz((E - 0.5 * V1) * R**2, r) / N
                T = _trapz(np.gradient(R, r)**2, r) / (2 * Meff) / N
                centrif = _trapz((lam / (2 * Meff * r**2)) * R**2, r) / N
                eps = E - 1.0
                assert abs(T + _trapz(V1 * R**2, r) / N + centrif - eps) < 2e-3 * max(1.0, eps)
                assert ratio >= 1.0, f"<E-V> = {ratio} < M0 at m={m}, beta={beta}, n={n}"
                out[n] = ratio
            if m == 0 and beta == 1.0:
                assert abs(out[0] - 1.915) < 5e-3 and abs(out[1] - 3.107) < 5e-3
            print(f"m={m}, beta={beta}: <E-V>/<1> for n=0..3 = " + ", ".join(f"{out[k]:.4f}" for k in range(4)))
    print(">> <E - V> >= M0 and eps = T + <V1> + <lambda/(2Meff r^2)> verified for m = 0, 2, 4.")


def check_zeta_table_against_tex(table_data, tex):
    rows = re.findall(
        r"\$(\d)(\d)(\d)\$\s*&\s*\$(0\.\d+)\$\s*&\s*\$(0\.\d+)\$\s*&\s*\$(0\.\d+)\$\s*&\s*\$(0\.\d+)\$",
        tex,
    )
    assert len(rows) >= 6, f"Expected at least 6 detuning rows, found {len(rows)}"
    geo = [(1.0, 1.0), (0.6, 1.0), (1.0, 0.7), (0.6, 0.7)]
    for r in rows:
        n, l, m = map(int, r[:3])
        for txt, (a, bt) in zip(r[3:], geo):
            E = table_data.get((n, l, m, a, bt), solve_kg_energy(n, l, m, a, bt))
            zeta = 2.0 / (E + 1.0)
            assert abs(float(txt) - zeta) < 6e-5, f"detuning factor mismatch at {(n,l,m,a,bt)}"
    print(f">> All {4 * len(rows)} detuning factors in {TEX_PATH} agree with computed values.")


# =============================================================================
# PART 7: Independent Finite-Difference Check vs Bousafsaf et al. (2024) Table 6
# =============================================================================
def verify_bousafsaf_nr_comparison():
    print("\n" + "=" * 85)
    print("PART 7: SCHRODINGER FINITE-DIFFERENCE CHECK vs BOUSAFSAF ET AL. (2024) TABLE 6")
    print("=" * 85)
    # M = 1, a0 = -2, a1 = 1, a2 = 1, l = m = 0, b7 = 0 => lambda = 0
    L, N = 8.0, 8000
    r = np.linspace(0, L, N + 2)[1:-1]
    h = r[1] - r[0]
    pot = 2.0 * r**2 + 2.0 / r**2  # 2M a1 r^2 + (2M a2 + lambda)/r^2
    ev = eigh_tridiagonal(2 / h**2 + pot, -np.ones(N - 1) / h**2, select="i", select_range=(0, 3))[0]
    E_fd = ev / 2.0 - 2.0  # kappa = 2M(E - a0) = 2(E + 2)
    E_corr = [-2.0 + 2.0 * np.sqrt(1.0 + 0.125) + 4.0 * np.sqrt(0.5) * (n + 0.5) for n in range(4)]
    E_bous = [4.0 * n + np.sqrt(4.5) for n in range(4)]

    print(f"{'n':<4} | {'FD Solve':<12} | {'Eq. corrected_NR':<16} | {'Bousafsaf Table 6':<18}")
    print("-" * 60)
    for n in range(4):
        assert abs(E_fd[n] - E_corr[n]) < 1e-4
        print(f"{n:<4} | {E_fd[n]:<12.6f} | {E_corr[n]:<16.6f} | {E_bous[n]:<18.6f}")
    print(f">> True spacing = 2*sqrt(2) = {2*np.sqrt(2):.6f}; Bousafsaf Table 6 spacing = 4.000000.")


# =============================================================================
# PART 8: Heine-Stieltjes structure (Theorem 3.8) and trace identities for m = 1..9
# =============================================================================
def verify_heine_stieltjes(m_max=9):
    print("\n" + "=" * 85)
    print(f"PART 8: HEINE-STIELTJES STRUCTURE AND TRACE IDENTITIES FOR m = 1..{m_max}")
    print("=" * 85)
    for m in range(1, m_max + 1):
        sols = jacobi_polar_solutions(m)
        assert len(sols) == m + 1, f"m={m}: expected {m + 1} accessory values"
        d1_all = [s[0] for s in sols]
        assert all(np.diff(d1_all) > 0), f"m={m}: accessory values not distinct"
        assert np.allclose(d1_all, -np.array(d1_all)[::-1], atol=1e-9), f"m={m}: spectrum not symmetric"
        for k, (d1, c, roots) in enumerate(sols):
            roots_c = np.roots(c[::-1])
            assert np.max(np.abs(roots_c.imag)) < 1e-6, f"m={m}, k={k}: complex roots"
            y = np.sort(roots_c.real)
            assert np.all(np.abs(y) < 1.0) and len(np.unique(np.round(y, 9))) == m, f"m={m}, k={k}: roots not simple in (-1,1)"
            assert int(np.sum(y > 0)) == k, f"m={m}: solution k={k} has {int(np.sum(y > 0))} positive roots"
            scale = max(1.0, abs(d1))
            assert abs(d1 - 2 * m * y.sum()) < 1e-7 * scale, f"m={m}, k={k}: d1 != 2m*sum(y)"
            assert abs(d1 - np.sum(1.0 / y)) < 1e-7 * scale, f"m={m}, k={k}: d1 != sum(1/y)"
            assert abs(d1 - np.sum(y / (1.0 - y**2))) < 1e-7 * scale, f"m={m}, k={k}: d1 != sum(y/(1-y^2))"
            for i in range(m):
                pw = sum(2.0 / (y[i] - y[j]) for j in range(m) if j != i)
                field = (1.0 - 2.0 * y[i]**2) / (y[i] * (1.0 - y[i]**2))
                assert abs(pw + field) < 1e-6 * max(1.0, abs(pw)), f"m={m}, k={k}: Bethe residual too large"
        print(f"m={m}: {m + 1} accessory values, d1 in [{d1_all[0]:+.4f}, {d1_all[-1]:+.4f}], N+ = 0..{m}, trace identities hold")
    print(">> Theorem (Heine-Stieltjes) and the triple trace identity verified for m = 1..%d." % m_max)


if __name__ == "__main__":
    tex = None
    if TEX_PATH and os.path.isfile(TEX_PATH):
        with open(TEX_PATH, encoding="utf-8", errors="replace") as fh:
            tex = fh.read()
        print(f"Using manuscript file: {TEX_PATH}")
    else:
        script_name = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "verify_kg_qes.py"
        print("NOTE: no .tex file found; numerical checks run, tex-table comparison skipped.")
        print(f"      Usage: python {script_name} path/to/Quasi-Exactly_Solvable_Klein-Gordon.tex")

    ode_res = verify_m3_polar_roots()
    table_data, states, geoms = generate_and_verify_table()
    if tex is not None:
        check_table_against_tex(table_data, geoms, tex)
        check_residuals_against_tex(ode_res, tex)
    verify_nr_limit_robust()
    verify_unique_root_grid()
    verify_end_to_end(table_data, states, geoms)
    verify_kg_charge()
    if tex is not None:
        check_coupling_table_against_tex(table_data, tex)
        check_zeta_table_against_tex(table_data, tex)
    verify_bousafsaf_nr_comparison()
    verify_heine_stieltjes()
    print("\n" + "=" * 85)
    print("ALL TESTS PASSED." + ("" if tex is not None else "  (tex-table comparison skipped)"))
    print("=" * 85)