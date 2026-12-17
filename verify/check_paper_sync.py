"""Verify digit-for-digit synchronization between verify/verify_zero_float.py
and the numerical certificates printed in paper/main.tex.
"""

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify" / "verify_zero_float.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    assert "ZERO_FLOAT_ALL_PASS" in out

    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")

    # Extract every certified 6-digit value from verify_zero_float.py output
    required_tokens = []
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("q=") and "= " in line:
            val = line.split("= ")[-1].strip()
            required_tokens.append(("p=1 sharp constant", val))
        elif line.startswith("(p="):
            parts = line.split(",")
            for part in parts:
                if "lb=" in part:
                    val = part.split("=")[-1].strip()
                    required_tokens.append(("Theorem 2 lower bound", val))
                elif "C_pq=" in part:
                    val = part.split("=")[-1].strip()
                    required_tokens.append(("Theorem 2 C_pq", val))
        elif line.startswith("t="):
            # Format: t=10000: S_00/Y_00 <= 0.019998 <= 3/100
            segs = line.split("<=")
            val = segs[1].strip()
            bound = segs[2].strip()
            required_tokens.append(("Negative control upper bound", val))
            required_tokens.append(("Negative control analytic bound", bound))

    assert len(required_tokens) == 23, f"Expected 23 synced tokens, got {len(required_tokens)}"
    for label, tok in required_tokens:
        assert tok in tex, f"Missing synced token ({label}): {tok!r} not found in paper/main.tex"

    # Also enforce canonical author & dash-free prose gates
    assert "Lluis Eriksson" in tex
    assert "Lluís" not in tex
    assert "\\'i" not in tex
    assert "--" not in tex
    assert "\u2014" not in tex
    assert "\u2013" not in tex
    assert "axiom-free" not in tex.lower()
    assert "no axioms" not in tex.lower()

    print(f"PAPER_SYNC_OK: {len(required_tokens)} exact certificates matched digit-for-digit")


if __name__ == "__main__":
    main()
