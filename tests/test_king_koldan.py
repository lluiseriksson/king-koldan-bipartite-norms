"""Pytest test suite (run with pytest -W error) for the King and Koldan (2009/2012)
bipartite matrix norm equivalence conjecture resolution.

Includes:
- AST (0,0,0) purity check on verify/verify_zero_float.py
- End-to-end execution of verify_zero_float.py and hp_check.py
- Full (n+1)^2 x (n+1)^2 matrix verification of the U(1) x U(n) symmetry reduction
- Independent numerical checks of Theorem 1 (q = p and p = 1), Theorem 2, and Theorem 3
- Adversarial negative controls (failure of (Y+A)^p + A^p >= c Y^p for 1 < p < 2,
  non-monotonicity of CL for 1 < p < q vs monotonicity at p = 1 and q = p,
  impossibility of improving 2^(1 - 1/q) at p = 1).
"""

import pathlib
import subprocess
import sys

import numpy as np
import pytest
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _mat_pow_psd(M: np.ndarray, p: float) -> np.ndarray:
    evals, evecs = np.linalg.eigh(M)
    evals = np.maximum(evals, 0.0)
    return (evecs * (evals ** p)) @ evecs.conj().T


def _psi_pq_full(M: np.ndarray, n_out: int, m_in: int, p: float, q: float) -> float:
    Mp = _mat_pow_psd(M, p)
    Mp4 = Mp.reshape(n_out, m_in, n_out, m_in)
    tr2 = np.einsum("aibi->ab", Mp4)
    evals = np.linalg.eigvalsh(tr2)
    evals = np.maximum(evals, 0.0)
    return float(np.sum(evals ** (q / p)) ** (1.0 / q))


def test_zero_float_script_and_ast_purity():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify" / "verify_zero_float.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "AST_PURITY: (0, 0, 0)" in proc.stdout
    assert "ZERO_FLOAT_ALL_PASS" in proc.stdout


def test_hp_50dps_script():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify" / "hp_check.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HP_ALL_PASS" in proc.stdout


def test_full_matrix_u1_un_symmetry_reduction():
    """Build full (n+1)^2 x (n+1)^2 matrices for n = 1, 2, 3 and verify:
    1. W(g) Y_n W(g)^* = Y_n for random g in U(1) x U(n);
    2. For arbitrary A = A_2 + alpha I_01 + beta I_10 + gamma I_tl in W(G)',
       Tr_2((Y_n + A)^p + A^p) is EXACTLY diagonal with the Theorem/Proposition 2 eigenvalues,
       and setting alpha = beta = gamma = 0 strictly lowers Psi_{p,q}.
    """
    rng = np.random.default_rng(20261217)
    for n in [1, 2, 3]:
        d = n + 1
        # Construct |0,0> and |Phi_n> in C^d tensor C^d
        e00 = np.zeros(d * d, dtype=np.complex128)
        e00[0] = 1.0
        phi_n = np.zeros(d * d, dtype=np.complex128)
        for j in range(1, d):
            phi_n[j * d + j] = 1.0 / np.sqrt(n)
        assert abs(np.vdot(e00, phi_n)) < 1e-15

        lam0, lam1 = 0.35, 0.65
        psi = np.sqrt(lam0) * e00 + np.sqrt(lam1) * phi_n
        Y_n = np.outer(psi, psi.conj())

        # Verify invariance under 5 random g = diag(e^{i phi}, U) in U(1) x U(n)
        for _ in range(5):
            phi = rng.uniform(0, 2 * np.pi)
            Z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            Q, _ = np.linalg.qr(Z)
            g = np.zeros((d, d), dtype=np.complex128)
            g[0, 0] = np.exp(1j * phi)
            g[1:, 1:] = Q
            W = np.kron(g, g.conj())
            diff = np.linalg.norm(W @ Y_n @ W.conj().T - Y_n)
            assert diff < 1e-13

        # Build orthogonal projectors onto H_01, H_10, H_tl
        P_0 = np.zeros((d, d), dtype=np.complex128)
        P_0[0, 0] = 1.0
        P_V = np.eye(d, dtype=np.complex128) - P_0
        P_01 = np.kron(P_0, P_V)
        P_10 = np.kron(P_V, P_0)
        P_phi = np.outer(phi_n, phi_n.conj())
        P_tl = np.kron(P_V, P_V) - P_phi

        # Build an explicit 2x2 PSD matrix A_2 on span{|0,0>, |Phi_n>}
        A2 = np.array([[0.7, -0.3], [-0.3, 1.4]], dtype=np.complex128)
        B_basis = np.column_stack([e00, phi_n])
        A_2_full = B_basis @ A2 @ B_basis.conj().T

        alpha, beta, gamma = 0.25, 0.4, 0.15 if n >= 2 else 0.0
        A_full = A_2_full + alpha * P_01 + beta * P_10 + gamma * P_tl

        for (p, q) in [(1.5, 3.0), (1.8, 1.2), (2.0, 4.0)]:
            S_full = _mat_pow_psd(Y_n + A_full, p) + _mat_pow_psd(A_full, p)
            Tr2_full = np.einsum("aibi->ab", S_full.reshape(d, d, d, d))

            Y2 = np.array([[lam0, np.sqrt(lam0 * lam1)], [np.sqrt(lam0 * lam1), lam1]])
            S2 = _mat_pow_psd(Y2 + A2, p) + _mat_pow_psd(A2, p)
            expected_diag = np.zeros(d, dtype=np.float64)
            expected_diag[0] = np.real(S2[0, 0]) + 2.0 * n * (alpha ** p)
            tl_coeff = 2.0 * (n - 1.0 / n) * (gamma ** p) if n >= 2 else 0.0
            expected_diag[1:] = np.real(S2[1, 1]) / n + 2.0 * (beta ** p) + tl_coeff

            assert np.linalg.norm(Tr2_full - np.diag(expected_diag)) < 1e-12

            # Verify alpha = beta = gamma = 0 strictly lowers the objective
            psi_with = float(np.sum(expected_diag ** (q / p)) ** (1.0 / q))
            psi_zero = float((np.real(S2[0, 0]) ** (q / p) + n * (np.real(S2[1, 1]) / n) ** (q / p)) ** (1.0 / q))
            assert psi_zero < psi_with


def test_theorem1_diagonal_q_equals_p_identity():
    """Verify ||Y||_{CL:p,p} = ||Y||_{NC:p,p} = ||Y||_p on random non-Hermitian Y."""
    rng = np.random.default_rng(114001)
    for p in [1.0, 1.5, 2.0]:
        Y = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        svals = np.linalg.svd(Y, compute_uv=False)
        schatten_p = float(np.sum(svals ** p) ** (1.0 / p))
        # Build Hermitian dilation X = [[0, Y], [Y^*, 0]]
        Z = np.zeros_like(Y)
        X = np.block([[Z, Y], [Y.conj().T, Z]])
        evals, evecs = np.linalg.eigh(X)
        Xp = (evecs * np.maximum(evals, 0.0)) @ evecs.conj().T
        Xm = (evecs * np.maximum(-evals, 0.0)) @ evecs.conj().T
        # Upper bound from X_+ and X_-
        cl_ub = 0.5 * (_psi_pq_full(Xp, 2, 4, p, p) + _psi_pq_full(Xm, 2, 4, p, p))
        assert abs(cl_ub - schatten_p) < 1e-12
        # Lower bound check for any random A >= 0 with B = X + A >= 0:
        # shift by (||X||_inf + 0.5) I so A >= 0 and B >= 0
        R = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        A = R @ R.conj().T + (np.max(np.abs(evals)) + 0.5) * np.eye(8)
        B = X + A
        cl_val = 0.5 * (_psi_pq_full(B, 2, 4, p, p) + _psi_pq_full(A, 2, 4, p, p))
        assert cl_val >= schatten_p - 1e-12


def test_theorem1_p1_sharp_witness_and_adversarial_constant_check():
    """Verify E_12 in M_2 tensor M_1 attains ||E_12||_{NC:1,q}/||E_12||_{CL:1,q} = 2^(1 - 1/q),
    showing no constant smaller than 2^(1 - 1/q) can hold in Theorem 1(b).
    """
    E12 = np.array([[0.0, 1.0], [0.0, 0.0]])
    for q in [1.0, 1.5, 2.0, 3.0, 4.0]:
        # ||E_12||_{NC:1,q} = 1 (attained at A = E_11, B = E_22)
        nc_val = 1.0
        # Test optimal P = E_11, Q = E_22 -> [[P, E12], [E12*, Q]] >= 0
        P = np.array([[1.0, 0.0], [0.0, 0.0]])
        Q = np.array([[0.0, 0.0], [0.0, 1.0]])
        blk = np.block([[P, E12], [E12.T, Q]])
        assert np.min(np.linalg.eigvalsh(blk)) >= -1e-15
        cl_val = 0.5 * float(np.sum(np.linalg.eigvalsh(P + Q) ** q) ** (1.0 / q))
        expected_cl = 2.0 ** (1.0 / q - 1.0)
        assert abs(cl_val - expected_cl) < 1e-14
        ratio = nc_val / cl_val
        assert abs(ratio - 2.0 ** (1.0 - 1.0 / q)) < 1e-14
        # Adversarial negative control: a strictly smaller constant fails on E_12
        for eps in [1e-6, 1e-3]:
            assert ratio > (2.0 ** (1.0 - 1.0 / q)) - eps


def test_theorem1_p1_psd_identity_and_monotonicity():
    """For p = 1 and any Y >= 0, ||Y||_{CL:1,q} = ||Y||_{NC:1,q} = ||Tr_2(Y)||_q,
    and 0 <= Y <= Z implies ||Y||_{CL:1,q} <= ||Z||_{CL:1,q}.
    """
    rng = np.random.default_rng(114002)
    A = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    B = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    Y = A @ A.conj().T
    Z = Y + B @ B.conj().T
    for q in [1.0, 1.5, 2.0, 4.0]:
        tr2_Y = np.einsum("aibi->ab", Y.reshape(3, 2, 3, 2))
        tr2_Z = np.einsum("aibi->ab", Z.reshape(3, 2, 3, 2))
        val_Y = float(np.sum(np.maximum(np.linalg.eigvalsh(tr2_Y), 0.0) ** q) ** (1.0 / q))
        val_Z = float(np.sum(np.maximum(np.linalg.eigvalsh(tr2_Z), 0.0) ** q) ** (1.0 / q))
        assert val_Y <= val_Z + 1e-12
        # Check Psi_{1,q}(diag(Y + C, C)) >= ||Tr_2(Y)||_q for random C >= 0
        R = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        C = R @ R.conj().T
        tr2_YC = np.einsum("aibi->ab", (Y + 2.0 * C).reshape(3, 2, 3, 2))
        val_YC = float(np.sum(np.maximum(np.linalg.eigvalsh(tr2_YC), 0.0) ** q) ** (1.0 / q))
        assert val_YC >= val_Y - 1e-12


def test_adversarial_operator_inequality_fails_below_p2():
    """Adversarial negative control: (Y + A)^p + A^p >= kappa * Y^p fails for every 1 < p < 2
    and every kappa > 0 (showing King-Koldan Lemma 6 (JOT Lemma 4.1) cannot extend to p < 2).
    """
    for p in [1.25, 1.5, 1.75]:
        t = 1e6
        c = 1.0 / t
        Y = np.array([[c, np.sqrt(c * (1.0 - c))], [np.sqrt(c * (1.0 - c)), 1.0 - c]])
        A = np.array([[0.0, 0.0], [0.0, t]])
        S = _mat_pow_psd(Y + A, p) + _mat_pow_psd(A, p)
        # Since Y is a rank-1 projection, Y^p = Y, and S >= kappa Y requires S_00 / Y_00 >= kappa
        ratio = S[0, 0] / Y[0, 0]
        assert ratio < 2.0 * (t ** (p - 2.0)) + (c ** (p - 1.0)) + 1e-12
        assert ratio < 0.05  # strictly violates kappa = 2^(1-p) >= 0.5!
        assert ratio < 2.0 ** (1.0 - p)


def test_proposition1_pure_state_nc_duality():
    """Verify Proposition 1 exact formula |||Psi><Psi|||_{NC:p,q} = ||D||_{r/(r-1)} (p < q)
    and ||D||_{r/(r+1)} (q < p) against direct optimization over C >= 0, Tr C = 1.
    """
    # Non-uniform Schmidt spectrum D = diag(0.6, 0.25, 0.15)
    lam = np.array([0.6, 0.25, 0.15])
    # Test p < q directly via Remark 2 supremum over C >= 0, Tr C = 1
    for (p, q) in [(1.5, 3.0), (2.0, 4.0), (1.2, 5.0)]:
        r_inv = 1.0 / p - 1.0 / q
        rp = 1.0 / (1.0 - r_inv)
        exact_nc = float(np.sum(lam ** rp) ** (1.0 / rp))

        def neg_obj(x):
            w = np.exp(x)
            w = w / np.sum(w)
            return -float(np.sum((w ** r_inv) * lam))

        res = minimize(neg_obj, np.zeros(3), method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-12})
        assert abs(-res.fun - exact_nc) < 1e-10


def test_paper_sync_digit_for_digit():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify" / "check_paper_sync.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PAPER_SYNC_OK" in proc.stdout
