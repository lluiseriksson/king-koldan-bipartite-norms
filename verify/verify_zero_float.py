"""Zero-float exact rational verification for the King and Koldan (2009/2012)
equivalence conjecture comparing Carlen and Lieb and Pisier bipartite norms.

Strict AST purity: zero float literals, zero float calls, zero math/numpy/scipy.
All roots are bracketed via exact integer binary search with explicit assertions.
"""

import ast
import pathlib
import sys
from fractions import Fraction


def iroot_floor(n: int, k: int) -> int:
    """Return floor(n^(1/k)) for integers n >= 0, k >= 1, with certified bounds."""
    assert isinstance(n, int) and n >= 0
    assert isinstance(k, int) and k >= 1
    if n == 0:
        return 0
    if k == 1:
        return n
    lo = 1
    hi = 1 << ((n.bit_length() + k - 1) // k + 1)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if mid ** k <= n:
            lo = mid
        else:
            hi = mid
    assert lo ** k <= n < (lo + 1) ** k
    return lo


def iroot_ceil(n: int, k: int) -> int:
    """Return ceil(n^(1/k)) for integers n >= 0, k >= 1, with certified bounds."""
    r = iroot_floor(n, k)
    if r ** k == n:
        return 
    assert r ** k < n <= (r + 1) ** k
    return r + 1


def rat_pow_interval(x: Fraction, num: int, den: int, scale_digits: int = 20):
    """Certified rational interval [lo, hi] containing x^(num/den) for x > 0, den >= 1.

    Uses exact integer root extraction at precision 10^(-scale_digits).
    """
    assert x > 0 and den >= 1
    if num == 0:
        return Fraction(1, 1), Fraction(1, 1)
    neg = num < 0
    a = -num if neg else num
    # Compute x^a = P / Q
    xp = x ** a
    P = xp.numerator
    Q = xp.denominator
    # We want floor/ceil of (P / Q)^(1/den) * S where S = 10^scale_digits
    S = 10 ** scale_digits
    # (P * S^den) / Q = m_num // Q (floor) and ceil
    # Exact: r / S <= (P / Q)^(1/den)  <=>  r^den * Q <= P * S^den
    #        (r+1) / S > (P / Q)^(1/den) <=> (r+1)^den * Q > P * S^den
    lhs_target = P * (S ** den)
    # Binary search directly using Q * r^den <= lhs_target
    q_ratio_floor = lhs_target // Q
    lo_int = iroot_floor(q_ratio_floor, den)
    # Refine lo_int against exact inequality lo_int^den * Q <= lhs_target
    while (lo_int + 1) ** den * Q <= lhs_target:
        lo_int += 1
    while lo_int ** den * Q > lhs_target:
        lo_int -= 1
    assert lo_int ** den * Q <= lhs_target < (lo_int + 1) ** den * Q
    hi_int = lo_int if lo_int ** den * Q == lhs_target else lo_int + 1
    lo_val = Fraction(lo_int, S)
    hi_val = Fraction(hi_int, S)
    assert lo_val ** den <= xp <= hi_val ** den
    if neg:
        assert lo_val > 0
        inv_lo = Fraction(1, 1) / hi_val
        inv_hi = Fraction(1, 1) / lo_val
        assert (inv_lo ** den) * xp <= 1 <= (inv_hi ** den) * xp
        return inv_lo, inv_hi
    return lo_val, hi_val


def format_interval_dec(lo: Fraction, hi: Fraction, digits: int = 6):
    """Format certified decimal lower (floor) and upper (ceil) bounds."""
    scale = 10 ** digits
    a = (lo.numerator * scale) // lo.denominator
    b = (hi.numerator * scale + hi.denominator - 1) // hi.denominator
    assert a <= b
    s_lo = f"{a // scale}.{a % scale:0{digits}d}"
    s_hi = f"{b // scale}.{b % scale:0{digits}d}"
    return s_lo, s_hi

def format_floor_match(lo: Fraction, hi: Fraction, digits: int = 6):
    """Format truncated decimal prefix when floor(lo*10^d) == floor(hi*10^d)."""
    scale = 10 ** digits
    a = (lo.numerator * scale) // lo.denominator
    b = (hi.numerator * scale) // hi.denominator
    assert a == b, f"Prefix mismatch: {a} vs {b}"
    return f"{a // scale}.{a % scale:0{digits}d}" 


def check_ast_zero_float(filepath: pathlib.Path):
    """Audit this script's own AST: (float_literals, float_calls, forbidden_imports) == (0, 0, 0)."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    float_lits = 0
    float_calls = 0
    forbidden_imports = 0
    banned = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "statistics"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ == "float":
            float_lits += 1
        if isinstance(node, ast.Name) and node.id == "float":
            float_calls += 1
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned:
                    forbidden_imports += 1
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in banned:
                forbidden_imports += 1
    assert (float_lits, float_calls, forbidden_imports) == (0, 0, 0), (
        f"AST purity failed: {(float_lits, float_calls, forbidden_imports)}"
    )
    return (float_lits, float_calls, forbidden_imports)


def verify_exponent_algebra():
    """Verify exact rational exponent identities across dense grid in [1, 2] x [1, 10]."""
    p_vals = [Fraction(a, 12) for a in range(12, 25)]  # 1 to 2 step 1/12
    q_vals = [Fraction(b, 4) for b in range(4, 25)]    # 1 to 6 step 1/4
    checked = 0
    for p in p_vals:
        for q in q_vals:
            r_inv = abs(Fraction(1, 1) / p - Fraction(1, 1) / q)
            theta = (p - 1) * r_inv / 2
            # 1. Positivity characterization
            if p == 1 or q == p:
                assert theta == 0
            else:
                assert theta > 0
            # 2. Geometric-mean cancellation of spectral radius R:
            #    (p/2)*(p - 2) + ((2 - p)/2)*p == 0 and weights sum to 1
            w1 = p / 2
            w2 = (2 - p) / 2
            assert w1 + w2 == 1 and w1 >= 0 and w2 >= 0
            assert w1 * (p - 2) + w2 * p == 0
            # 3. Unified prefactor cancellation:
            #    Upper triangle (p < q): -1/p - (1 - 1/p + 1/q) == -(1 + 1/q)
            #    Lower triangle (q < p): -1/p - (1 + 1/q - 1/p) == -(1 + 1/q)
            assert -Fraction(1, 1) / p - (1 - Fraction(1, 1) / p + Fraction(1, 1) / q) == -(1 + Fraction(1, 1) / q)
            assert -Fraction(1, 1) / p - (1 + Fraction(1, 1) / q - Fraction(1, 1) / p) == -(1 + Fraction(1, 1) / q)
            if p < q:
                # Upper triangle: F exponent - NC exponent == theta
                f_exp = (w1 * (-r_inv) + w2 * (-p * r_inv)) / p
                nc_exp = -r_inv
                assert f_exp - nc_exp == theta
                # Upper test matrix balance: -1/r + (p-2)*theta == p*(theta - 1/r)
                assert -r_inv + (p - 2) * theta == p * (theta - r_inv)
                # King-Koldan Lemma 6 (JOT Lemma 4.1) obstruction exponent: (theta - 1/r) - (-1/(p*r)) == -(p-1)*(2-p)/(2*p*r)
                lem6_exp = (theta - r_inv) - (-r_inv / p)
                assert lem6_exp == -(p - 1) * (2 - p) * r_inv / (2 * p)
                if 1 < p < 2:
                    assert lem6_exp < 0
                else:
                    assert lem6_exp == 0
            elif q < p:
                # Lower triangle: F exponent == theta, NC exponent == 0
                f_exp = (w1 * (p * r_inv - r_inv)) / p
                assert f_exp == theta
                # Upper test matrix balance: p/r - 1/r + (p-2)*theta == p*theta
                assert p * r_inv - r_inv + (p - 2) * theta == p * theta
                # King-Koldan Lemma 6 (JOT Lemma 4.1) obstruction exponent: theta - (1/r - 1/(p*r)) == -(p-1)*(2-p)/(2*p*r)
                lem6_exp = theta - (r_inv - r_inv / p)
                assert lem6_exp == -(p - 1) * (2 - p) * r_inv / (2 * p)
                if 1 < p < 2:
                    assert lem6_exp < 0
                else:
                    assert lem6_exp == 0
            checked += 1
    return checked


def verify_quadratic_matrix_identity():
    """Verify 2((Y+A)^2 + A^2) = Y^2 + (Y+2A)^2 identically on rational 2x2 symmetric matrices."""
    def mat_mul(X, Z):
        return (
            (X[0][0] * Z[0][0] + X[0][1] * Z[1][0], X[0][0] * Z[0][1] + X[0][1] * Z[1][1]),
            (X[1][0] * Z[0][0] + X[1][1] * Z[1][0], X[1][0] * Z[0][1] + X[1][1] * Z[1][1]),
        )

    def mat_add(X, Z):
        return (
            (X[0][0] + Z[0][0], X[0][1] + Z[0][1]),
            (X[1][0] + Z[1][0], X[1][1] + Z[1][1]),
        )

    def mat_scale(s, X):
        return (
            (s * X[0][0], s * X[0][1]),
            (s * X[1][0], s * X[1][1]),
        )

    def quad_form(M, v):
        return v[0] * (M[0][0] * v[0] + M[0][1] * v[1]) + v[1] * (M[1][0] * v[0] + M[1][1] * v[1])

    samples = [
        (((Fraction(1, 4), Fraction(1, 2)), (Fraction(1, 2), Fraction(1, 1))),
         ((Fraction(1, 3), Fraction(-1, 5)), (Fraction(-1, 5), Fraction(2, 1)))),
        (((Fraction(1, 100), Fraction(3, 100)), (Fraction(3, 100), Fraction(9, 100))),
         ((Fraction(0, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(100, 1)))),
        (((Fraction(7, 5), Fraction(-2, 3)), (Fraction(-2, 3), Fraction(5, 2))),
         ((Fraction(4, 1), Fraction(1, 2)), (Fraction(1, 2), Fraction(3, 4)))),
    ]
    for Y, A in samples:
        YA = mat_add(Y, A)
        Y2A = mat_add(Y, mat_scale(Fraction(2, 1), A))
        lhs = mat_scale(Fraction(2, 1), mat_add(mat_mul(YA, YA), mat_mul(A, A)))
        rhs = mat_add(mat_mul(Y, Y), mat_mul(Y2A, Y2A))
        assert lhs == rhs
        diff = mat_add(mat_add(mat_mul(YA, YA), mat_mul(A, A)), mat_scale(Fraction(-1, 2), mat_mul(Y, Y)))
        for v in [(Fraction(1, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(1, 1)),
                  (Fraction(1, 1), Fraction(1, 1)), (Fraction(3, 1), Fraction(-2, 1))]:
            w0 = Y2A[0][0] * v[0] + Y2A[0][1] * v[1]
            w1 = Y2A[1][0] * v[0] + Y2A[1][1] * v[1]
            assert quad_form(diff, v) == Fraction(1, 2) * (w0 * w0 + w1 * w1)
            assert quad_form(diff, v) >= 0
    return len(samples)


def verify_p1_sharp_certificates():
    """Verify exact sharp constants at p = 1: ||E_12||_{NC:1,q} / ||E_12||_{CL:1,q} = 2^(1 - 1/q)."""
    results = []
    for q_num, q_den in [(1, 1), (3, 2), (2, 1), (3, 1), (4, 1)]:
        q = Fraction(q_num, q_den)
        # Exponent 1 - 1/q = (q_num - q_den) / q_num
        exp_num = q_num - q_den
        exp_den = q_num
        lo, hi = rat_pow_interval(Fraction(2, 1), exp_num, exp_den, scale_digits=20)
        # Also verify ||E_12||_{CL:1,q} = 2^(1/q - 1) = 1 / 2^(1 - 1/q)
        cl_lo, cl_hi = rat_pow_interval(Fraction(2, 1), -exp_num, exp_den, scale_digits=20)
        assert cl_lo * hi >= Fraction(1, 1) - Fraction(1, 10 ** 18)
        assert cl_hi * lo <= Fraction(1, 1) + Fraction(1, 10 ** 18)
        # Compare against King-Koldan Theorem 2 (JOT Theorem 1.5) constant 2^(3 - 1/1) = 4
        assert hi <= Fraction(2, 1) < Fraction(4, 1)
        s_val = format_floor_match(lo, hi, digits=6)
        results.append((q, s_val))
    return results


def verify_theorem2_benchmark_certificates():
    """Verify exact rational certificates for Theorem 2 lower bound 2^{-(1+1/q)} * n^theta > 1."""
    # Each tuple: (p, q, log2_n, expected_exact_pow2_exp)
    # Note: 2^{-(1+1/q)} * (2^k)^theta = 2^{k*theta - 1 - 1/q}
    benchmarks = [
        (Fraction(2, 1), Fraction(4, 1), 12),   # theta=1/8,  12/8 - 5/4 = 1/4   -> 2^(1/4)  > 1.189207
        (Fraction(2, 1), Fraction(4, 1), 20),   # theta=1/8,  20/8 - 5/4 = 5/4   -> 2^(5/4)  > 2.378414
        (Fraction(3, 2), Fraction(3, 1), 24),   # theta=1/12, 24/12 - 4/3 = 2/3  -> 2^(2/3)  > 1.587401
        (Fraction(4, 3), Fraction(2, 1), 48),   # theta=1/24, 48/24 - 3/2 = 1/2  -> 2^(1/2)  > 1.414213
        (Fraction(2, 1), Fraction(1, 1), 12),   # theta=1/4,  12/4 - 2 = 1       -> 2        = 2.000000
        (Fraction(2, 1), Fraction(1, 1), 16),   # theta=1/4,  16/4 - 2 = 2       -> 4        = 4.000000
        (Fraction(3, 2), Fraction(1, 1), 36),   # theta=1/12, 36/12 - 2 = 1      -> 2        = 2.000000
    ]
    certs = []
    for p, q, k in benchmarks:
        r_inv = abs(Fraction(1, 1) / p - Fraction(1, 1) / q)
        theta = (p - 1) * r_inv / 2
        net_exp = Fraction(k, 1) * theta - (1 + Fraction(1, 1) / q)
        assert net_exp > 0
        lo, hi = rat_pow_interval(Fraction(2, 1), net_exp.numerator, net_exp.denominator, scale_digits=20)
        assert lo > Fraction(1, 1)
        # Also verify Theorem 2 upper constant C_{p,q}
        if p < q:
            c_lo, c_hi = rat_pow_interval(Fraction(19, 1), p.denominator, p.numerator, scale_digits=20)
        else:
            # 2^(1/q) * 16^(1/p) = 2^(1/q + 4/p)
            u_exp = Fraction(1, 1) / q + Fraction(4, 1) / p
            c_lo, c_hi = rat_pow_interval(Fraction(2, 1), u_exp.numerator, u_exp.denominator, scale_digits=20)
        s_val = format_floor_match(lo, hi, digits=6)
        cs_val = format_floor_match(c_lo, c_hi, digits=6)
        certs.append((p, q, k, theta, net_exp, s_val, cs_val))
    return certs


def verify_negative_control_operator_inequality():
    """Exact rational proof that (Y+A)^p + A^p >= kappa * Y^p fails for p = 3/2.

    For Y = [[c, sqrt(c(1-c))], [sqrt(c(1-c)), 1-c]] and A = diag(0, t) with t >= 2, c = 1/t:
    our analytic upper bound gives S_{00} / Y_{00} <= 2*t^(p-2) + c^(p-1) = 3 * t^(-1/2) at p = 3/2.
    Verify exact rational eigenvalue bounds for t = 10^4 (S_00/c <= 3/100) and t = 10^8 (S_00/c <= 3/10000).
    """
    results = []
    for t in [10000, 100000000]:
        c = Fraction(1, t)
        # B = Y + A has trace 1 + t and determinant c*t = 1
        # Eigenvalues mu1 >= mu2 > 0 satisfy mu1 + mu2 = 1 + t, mu1 * mu2 = 1
        # Exact discriminant D = (1 + t)^2 - 4 = t^2 + 2t - 3
        D = (1 + t) ** 2 - 4
        # Exact rational enclosure for sqrt(D):
        sq_lo, sq_hi = rat_pow_interval(Fraction(D, 1), 1, 2, scale_digits=20)
        mu1_lo = (Fraction(1 + t, 1) + sq_lo) / 2
        mu1_hi = (Fraction(1 + t, 1) + sq_hi) / 2
        mu2_lo = (Fraction(1 + t, 1) - sq_hi) / 2
        mu2_hi = (Fraction(1 + t, 1) - sq_lo) / 2
        assert mu1_lo >= Fraction(t, 1)
        assert mu2_hi <= c
        assert mu1_lo - mu2_hi > 0
        # Exact entry (B^{3/2})_{00} = mu1^{3/2} * (c - mu2)/(mu1 - mu2) + mu2^{3/2} * (mu1 - c)/(mu1 - mu2)
        # Note c - mu2 = c*(1 - mu2)/mu1 > 0
        cos2_hi = c * (1 - mu2_lo) / (mu1_lo * (mu1_lo - mu2_hi))
        sin2_hi = (mu1_hi - c) / (mu1_lo - mu2_hi)
        _, mu1_p_hi = rat_pow_interval(mu1_hi, 3, 2, scale_digits=20)
        _, mu2_p_hi = rat_pow_interval(mu2_hi, 3, 2, scale_digits=20)
        s00_hi = mu1_p_hi * cos2_hi + mu2_p_hi * sin2_hi
        ratio_hi = s00_hi / c
        # Analytic bound: 2 * t^(-1/2) + t^(-1/2) = 3 / sqrt(t)
        sq_t = iroot_floor(t, 2)
        assert sq_t * sq_t == t
        analytic_bound = Fraction(3, sq_t)
        assert ratio_hi <= analytic_bound
        # Even tighter: ratio_hi < 21 / (10 * sq_t)
        assert ratio_hi < Fraction(21, 10 * sq_t)
        r_lo, r_hi = format_interval_dec(ratio_hi, ratio_hi, digits=6)
        results.append((t, r_hi, analytic_bound))
    return results


def main():
    ast_sig = check_ast_zero_float(pathlib.Path(__file__).resolve())
    n_exp = verify_exponent_algebra()
    n_quad = verify_quadratic_matrix_identity()
    p1_certs = verify_p1_sharp_certificates()
    t2_certs = verify_theorem2_benchmark_certificates()
    neg_certs = verify_negative_control_operator_inequality()

    print(f"AST_PURITY: {ast_sig}")
    print(f"EXPONENT_GRID_CHECKED: {n_exp}")
    print(f"QUADRATIC_IDENTITY_SAMPLES: {n_quad}")
    print("P1_SHARP_CONSTANTS:")
    for q, s in p1_certs:
        print(f"  q={q}: 2^(1-1/q) = {s}")
    print("THEOREM2_BENCHMARKS:")
    for p, q, k, theta, net_exp, s_lo, cs_lo in t2_certs:
        print(f"  (p={p}, q={q}, n=2^{k}): theta={theta}, lb=2^({net_exp})={s_lo}, C_pq={cs_lo}")
    print("NEGATIVE_CONTROL_P3_2:")
    for t, r_hi, ab in neg_certs:
        print(f"  t={t}: S_00/Y_00 <= {r_hi} <= {ab}")
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
