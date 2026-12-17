# Complete Resolution of the King and Koldan Equivalence Conjecture for Bipartite Matrix Norms

Companion verification repository for **Complete Resolution of the King and Koldan Equivalence Conjecture for Bipartite Matrix Norms** by **Lluis Eriksson**.

## Summary of Results

We resolve across the full parameter domain $(p,q) \in [1,2] \times [1,\infty)$ the equivalence conjecture of King and Koldan (*J. Operator Theory* 67(2), 2012, 561-580; `arXiv:0904.1710v2`) comparing the Carlen and Lieb norm $\|\cdot\|_{\mathrm{CL}:p,q}$ and Pisier's non-commutative $L^q(L^p)$ operator-space norm $\|\cdot\|_{\mathrm{NC}:p,q}$ on $\mathcal{M}_n \otimes \mathcal{M}_m$:

1. **Diagonal $q = p \in [1,2]$:** $\|Y\|_{\mathrm{CL}:p,p} = \|Y\|_{\mathrm{NC}:p,p} = \|Y\|_p$ identically for all $Y \in \mathcal{M}_n \otimes \mathcal{M}_m$.
2. **Left boundary $p = 1$, $q \in [1,\infty)$:** $\|Y\|_{\mathrm{CL}:1,q} \le \|Y\|_{\mathrm{NC}:1,q} \le 2^{1-1/q}\|Y\|_{\mathrm{CL}:1,q}$ with both constants sharp (improving King and Koldan's constant $4$ at $p=1$ to the optimal $2^{1-1/q}$); both norms equal $\|\operatorname{Tr}_2(Y)\|_q$ on positive semidefinite matrices.
3. **Complete inequivalence for $1 < p \le 2$, $q \in [1,\infty) \setminus \{p\}$:** For every $n \ge 1$, an explicit rank-one pure state $Y_n \in (\mathcal{M}_{n+1} \otimes \mathcal{M}_{n+1})^+$ satisfies
   $$2^{-(1+1/q)} n^{\theta(p,q)} \le \frac{\|Y_n\|_{\mathrm{CL}:p,q}}{\|Y_n\|_{\mathrm{NC}:p,q}} \le C_{p,q} n^{\theta(p,q)}, \qquad \theta(p,q) = \frac{p-1}{2}\left|\frac{1}{p} - \frac{1}{q}\right| > 0.$$
4. **Global upper bound and Lemma 6 (JOT Lemma 4.1) obstruction:** $\|Y\|_{\mathrm{CL}:p,q} \le n^{|1/p-1/q|}\|Y\|_{\mathrm{NC}:p,q}$ independently of $m$, and King and Koldan's Lemma 6 (JOT Lemma 4.1) lower bound $\|Y\|_{\mathrm{CL}:p,q} \ge c_{p,q}\Psi_{p,q}(Y)$ fails asymptotically for every $1 < p < 2$ and $q \ne p$.

## Verification Layers

- `verify/verify_zero_float.py`: Strict zero-float exact rational certificate checker (AST `(0,0,0)`).
- `verify/hp_check.py`: 50-digit `mpmath` numerical verification (`HP_ALL_PASS`).
- `verify/check_paper_sync.py`: Digit-for-digit sync check between `verify/verify_zero_float.py` and `paper/main.tex`.
- `tests/test_king_koldan.py`: `pytest -W error` test suite including full-matrix $U(1) \times U(n)$ symmetry checks and adversarial negative controls.
- `lean/KingKoldan.lean` & `lean/AuditAxioms.lean`: `Init`-only Lean 4.36.0 formalization (`-DwarningAsError=true`, zero `sorry`/`admit`/`native_decide`, standard axioms $\subseteq \{\text{propext}, \text{Quot.sound}\}$).
- `paper/main.tex` & `paper/main.pdf`: Full paper source and compiled PDF.

## Quick Run

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
python verify/check_paper_sync.py
pytest -W error -v
cd lean && lake build
```
