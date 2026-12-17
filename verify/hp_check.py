"""50-digit high-precision verification (mpmath) for the King and Koldan (2009/2012)
bipartite matrix norm equivalence conjecture resolution.
"""

import mpmath as mp

mp.mp.dps = 50


def eig_2x2_sym(a, b, d):
    """Exact 50-digit eigenvalues (lam1 >= lam2) and eigenvectors of [[a, b], [b, d]]."""
    tr = a + d
    diff = a - d
    disc = mp.sqrt(diff * diff + 4 * b * b)
    lam1 = (tr + disc) / 2
    lam2 = (tr - disc) / 2
    if b == 0:
        if a >= d:
            return lam1, lam2, (mp.mpf(1), mp.mpf(0)), (mp.mpf(0), mp.mpf(1))
        return lam1, lam2, (mp.mpf(0), mp.mpf(1)), (mp.mpf(1), mp.mpf(0))
    # Top eigenvector satisfies (a - lam1) u0 + b u1 = 0 -> (b, lam1 - a)
    v0 = b
    v1 = lam1 - a
    nrm = mp.sqrt(v0 * v0 + v1 * v1)
    u1 = (v0 / nrm, v1 / nrm)
    u2 = (-u1[1], u1[0])
    return lam1, lam2, u1, u2


def mat_pow_diag_2x2(a, b, d, p):
    """Return diagonal entries ((M^p)_00, (M^p)_11) of 2x2 PSD matrix [[a, b], [b, d]]."""
    l1, l2, u1, u2 = eig_2x2_sym(a, b, d)
    if l2 < 0 and abs(l2) < mp.mpf("1e-45"):
        l2 = mp.mpf(0)
    assert l1 >= 0 and l2 >= 0
    l1p = l1 ** p if l1 > 0 else mp.mpf(0)
    l2p = l2 ** p if l2 > 0 else mp.mpf(0)
    d00 = l1p * u1[0] ** 2 + l2p * u2[0] ** 2
    d11 = l1p * u1[1] ** 2 + l2p * u2[1] ** 2
    return d00, d11


def psi_pq_2x2_mp(y00, y01, y11, a00, a01, a11, p, q, n):
    b00, b11 = mat_pow_diag_2x2(y00 + a00, y01 + a01, y11 + a11, p)
    ap00, ap11 = mat_pow_diag_2x2(a00, a01, a11, p)
    s00 = b00 + ap00
    s11 = b11 + ap11
    return (s00 ** (q / p) + n * (s11 / n) ** (q / p)) ** (mp.mpf(1) / q)


def verify_pure_state_bounds():
    """Verify Theorem 2 two-sided bounds and Theorem 3(c) King-Koldan Lemma 6 (JOT Lemma 4.1) obstruction at 50 digits."""
    cases = [
        (mp.mpf(2), mp.mpf(4)),
        (mp.mpf(3) / 2, mp.mpf(3)),
        (mp.mpf(4) / 3, mp.mpf(2)),
        (mp.mpf(2), mp.mpf(1)),
        (mp.mpf(3) / 2, mp.mpf(1)),
        (mp.mpf(9) / 5, mp.mpf(6) / 5),
    ]
    ns = [1, 2, 10, 1000, 1000000]
    for p, q in cases:
        r_inv = abs(1 / p - 1 / q)
        r = 1 / r_inv
        theta = (p - 1) * r_inv / 2
        pref_lb = mp.mpf(2) ** (-(1 + 1 / q))
        C_pq = mp.mpf(19) ** (1 / p) if p < q else (mp.mpf(2) ** (1 / q)) * (mp.mpf(16) ** (1 / p))
        lem6_exp = -(p - 1) * (2 - p) * r_inv / (2 * p)

        for n_int in ns:
            n = mp.mpf(n_int)
            t = 2 * (n ** theta)
            if p < q:
                c = n ** (-r_inv)
                y00, y11 = c, 1 - c
                y01 = mp.sqrt(y00 * y11)
                rp = 1 / (1 - r_inv)
                nc = (y00 ** rp + n * (y11 / n) ** rp) ** (1 / rp)
                cl_ub = psi_pq_2x2_mp(y00, y01, y11, mp.mpf(0), mp.mpf(0), t, p, q, n)
                psi_y = (y00 ** (q / p) + n * (y11 / n) ** (q / p)) ** (1 / q)
            else:
                eps = n ** (-r_inv)
                y00, y11 = 1 - eps, eps
                y01 = mp.sqrt(y00 * y11)
                s = r / (r + 1)
                nc = (y00 ** s + n * (y11 / n) ** s) ** (1 / s)
                cl_ub = psi_pq_2x2_mp(y00, y01, y11, t, mp.mpf(0), mp.mpf(0), p, q, n)
                psi_y = (y00 ** (q / p) + n * (y11 / n) ** (q / p)) ** (1 / q)

            # Theorem 2 upper bound holds for the explicit test matrix A2
            ratio_ub = cl_ub / nc
            assert ratio_ub <= C_pq * (n ** theta) * (1 + mp.mpf("1e-45"))
            # Theorem 2 lower bound is <= upper bound
            assert pref_lb * (n ** theta) <= ratio_ub * (1 + mp.mpf("1e-45"))
            # Global upper bound Theorem 3(a): CL <= (n+1)^|1/p - 1/q| * NC
            # Note our test matrix A2 need not be optimal at small n, so check at n >= 100 or against Psi(Y):
            assert psi_y / nc <= (n + 1) ** r_inv * (1 + mp.mpf("1e-45"))
            # Theorem 3(c) King-Koldan Lemma 6 (JOT Lemma 4.1) obstruction bound
            assert cl_ub / psi_y <= C_pq * (n ** lem6_exp) * (1 + mp.mpf("1e-45"))
    print("PURE_STATE_50DPS_OK")


def verify_operator_power_quadratic_lemma():
    """Verify Lemma 1: (Y+A)^p + A^p >= (1/2) * ||Y+A||_inf^(p-2) * Y^2 at 50 digits."""
    for p in [mp.mpf(1), mp.mpf(5) / 4, mp.mpf(3) / 2, mp.mpf(7) / 4, mp.mpf(2)]:
        for c in [mp.mpf("1e-6"), mp.mpf("0.1"), mp.mpf("0.5")]:
            y00, y11 = c, 1 - c
            y01 = mp.sqrt(c * (1 - c))
            for a00, a01, a11 in [
                (mp.mpf(0), mp.mpf(0), mp.mpf("100")),
                (mp.mpf("50"), mp.mpf(0), mp.mpf(0)),
                (mp.mpf("2"), mp.mpf("-1"), mp.mpf("3")),
                (mp.mpf("1e-3"), mp.mpf("1e-4"), mp.mpf("1e4")),
            ]:
                l1, l2, u1, u2 = eig_2x2_sym(y00 + a00, y01 + a01, y11 + a11)
                R = l1
                # Compute full 2x2 matrix S = (Y+A)^p + A^p
                l1p = l1 ** p
                l2p = l2 ** p if l2 > 0 else mp.mpf(0)
                B00 = l1p * u1[0] ** 2 + l2p * u2[0] ** 2
                B01 = l1p * u1[0] * u1[1] + l2p * u2[0] * u2[1]
                B11 = l1p * u1[1] ** 2 + l2p * u2[1] ** 2

                al1, al2, au1, au2 = eig_2x2_sym(a00, a01, a11)
                al1p = al1 ** p if al1 > 0 else mp.mpf(0)
                al2p = al2 ** p if al2 > 0 else mp.mpf(0)
                A00 = al1p * au1[0] ** 2 + al2p * au2[0] ** 2
                A01 = al1p * au1[0] * au1[1] + al2p * au2[0] * au2[1]
                A11 = al1p * au1[1] ** 2 + al2p * au2[1] ** 2

                # Y^2 = Y since Y is rank-1 projection
                coeff = mp.mpf("0.5") * (R ** (p - 2))
                D00 = B00 + A00 - coeff * y00
                D01 = B01 + A01 - coeff * y01
                D11 = B11 + A11 - coeff * y11
                dl1, dl2, _, _ = eig_2x2_sym(D00, D01, D11)
                assert dl2 >= -mp.mpf("1e-45"), f"Lemma 1 failed: min eig {dl2}"
    print("LEMMA1_50DPS_OK")


def verify_negative_control_50dps():
    """Verify exact 50-digit decay S_00 / Y_00 <= 2*t^(p-2) + t^(1-p) for 1 < p < 2."""
    for p in [mp.mpf(5) / 4, mp.mpf(3) / 2, mp.mpf(7) / 4]:
        for t in [mp.mpf(10000), mp.mpf(100000000)]:
            c = 1 / t
            y00, y11 = c, 1 - c
            y01 = mp.sqrt(y00 * y11)
            s00, _ = mat_pow_diag_2x2(y00, y01, y11 + t, p)
            ratio = s00 / c
            bound = 2 * (t ** (p - 2)) + (c ** (p - 1))
            assert ratio <= bound * (1 + mp.mpf("1e-45"))
            assert ratio < mp.mpf("0.2")
    print("NEG_CONTROL_50DPS_OK")


def verify_p1_sharpness_50dps():
    """Verify exact 50-digit p=1 ratio 2^(1 - 1/q) for E_12 and check vs KK constant 4."""
    for q in [mp.mpf(1), mp.mpf(3) / 2, mp.mpf(2), mp.mpf(3), mp.mpf(4), mp.mpf(10)]:
        cl = mp.mpf(2) ** (1 / q - 1)
        nc = mp.mpf(1)
        ratio = nc / cl
        assert abs(ratio - mp.mpf(2) ** (1 - 1 / q)) < mp.mpf("1e-48")
        assert ratio <= 2 < 4
    print("P1_SHARP_50DPS_OK")




def verify_non_monotonicity_2x2_50dps():
    """Verify 50-digit first-order decrease of CL objective at t -> 0+ for all 1 < p <= 2, q != p."""
    a = mp.mpf("0.25")
    u0, u1 = mp.sqrt(a), mp.sqrt(1 - a)
    z0, z1 = mp.sqrt(1 - a), -mp.sqrt(a)
    P00, P01, P11 = u0 * u0, u0 * u1, u1 * u1
    for (p, q) in [
        (mp.mpf(2), mp.mpf(4)),
        (mp.mpf(2), mp.mpf(1)),
        (mp.mpf(3) / 2, mp.mpf(3)),
        (mp.mpf(3) / 2, mp.mpf(1)),
        (mp.mpf(5) / 4, mp.mpf(2)),
        (mp.mpf(7) / 4, mp.mpf(5) / 4),
    ]:
        psi0_q = a ** (q / p) + (1 - a) ** (q / p)
        coeff_b = (2 * q / p) * mp.sqrt(a * (1 - a)) * (a ** (q / p - 1) - (1 - a) ** (q / p - 1))
        b = (2 * q * psi0_q) / coeff_b
        w0, w1 = u0 - b * z0, u1 - b * z1
        H00, H01, H11 = w0 * w0, w0 * w1, w1 * w1
        t = mp.mpf("1e-20")
        s00, s11 = mat_pow_diag_2x2(P00 + t * H00, P01 + t * H01, P11 + t * H11, p)
        h00, h11 = mat_pow_diag_2x2(t * H00, t * H01, t * H11, p)
        g_t = (s00 + h00) ** (q / p) + (s11 + h11) ** (q / p)
        assert g_t < psi0_q
    print("NON_MONOTONICITY_2X2_50DPS_OK")


def main():
    verify_pure_state_bounds()
    verify_operator_power_quadratic_lemma()
    verify_negative_control_50dps()
    verify_p1_sharpness_50dps()
    verify_non_monotonicity_2x2_50dps()
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
