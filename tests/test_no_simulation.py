"""Regression guard: no FAST_DRY_RUN / simulated_results code in src/ or experiments/.

Mirrors the `make verify-no-simulation` target. The pytest version is here so the
guard runs as part of the default test suite, not just when the developer
remembers to invoke the Makefile target.

Docstring/comment mentions of these symbols are allowed (the regex only matches
actual code uses: assignments, conditionals, and dict-literal definitions).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Same regex as Makefile verify-no-simulation. Catches:
#   - FAST_DRY_RUN = ...        (assignment)
#   - if FAST_DRY_RUN / if not FAST_DRY_RUN  (conditional flow)
#   - simulated_results = {     (hardcoded fake-result dict definition)
GUARD_REGEX = (
    r"(\bFAST_DRY_RUN\s*=|"
    r"\bif[[:space:]]+(not[[:space:]]+)?FAST_DRY_RUN\b|"
    r"\bsimulated_results\s*=\s*\{)"
)


def test_no_simulation_code_in_src_or_experiments():
    """If this fails, somebody reintroduced the legacy fake-results path."""
    result = subprocess.run(
        ["grep", "-RnE", GUARD_REGEX, "src/", "experiments/"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    # grep exits 0 when matches found, 1 when no matches. We want NO matches.
    assert result.returncode != 0, (
        "Simulation code detected in src/ or experiments/. This is the regression "
        "guard against ever shipping fake results again. Matches:\n"
        f"{result.stdout}"
    )


def test_guard_correctly_flags_legacy_archive():
    """Sanity check: the same regex should still flag the archived legacy code.

    If this test breaks, it means either the regex changed or the archive moved —
    in either case we want to know, because it means the guard's catching power
    has changed since it was designed.
    """
    archive = REPO_ROOT / "archive" / "legacy"
    if not archive.exists():
        # Allow the archive to be absent in a hypothetical fresh-checkout scenario.
        return
    result = subprocess.run(
        ["grep", "-RnE", GUARD_REGEX, str(archive)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "Guard regex no longer matches the archived legacy code — the guard has lost "
        "catching power and needs to be revisited."
    )
