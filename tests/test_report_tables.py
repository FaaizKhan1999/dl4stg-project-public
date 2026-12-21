"""docs/report/scripts/make_tables.py only rewrites the AUTO blocks of main.tex, and is idempotent."""
import re
import shutil
import subprocess
import sys

import pytest

from src.data.load import PILOT_DIR, REPO_ROOT

SCRIPT = REPO_ROOT / "docs" / "report" / "scripts" / "make_tables.py"
MAIN = REPO_ROOT / "docs" / "report" / "main.tex"
TAGS = ("numbers", "tab_dataset", "tab_baselines", "tab_app_late", "tab_app_dark", "tab_app_A",
        "tab_app_B", "tab_app_C")

pytestmark = pytest.mark.skipif(not (PILOT_DIR / "counts_15min.parquet").exists(),
                                reason="pilot data not available (private, not committed)")


def outside_markers(text: str) -> str:
    """The file with the content of every AUTO block removed (markers kept)."""
    for tag in TAGS:
        text = re.sub(rf"(% BEGIN AUTO: {tag}\n).*?(% END AUTO: {tag})", r"\1\2", text, flags=re.S)
    return text


def run(tex, cwd):
    subprocess.run([sys.executable, str(SCRIPT), "--tex", str(tex)], cwd=cwd, check=True,
                   capture_output=True, text=True)


def test_markers_present_once():
    text = MAIN.read_text()
    for tag in TAGS:
        assert text.count(f"% BEGIN AUTO: {tag}\n") == 1 and text.count(f"% END AUTO: {tag}") == 1


def test_idempotent_and_only_touches_auto_blocks(tmp_path):
    tex = tmp_path / "main.tex"
    shutil.copy(MAIN, tex)
    before = tex.read_text()
    run(tex, cwd=tmp_path)                     # works from any directory
    first = tex.read_text()
    run(tex, cwd=REPO_ROOT / "docs")
    second = tex.read_text()
    assert second == first                     # second run changes nothing
    assert outside_markers(first) == outside_markers(before)   # text outside the markers untouched
    assert outside_markers(second) == outside_markers(before)
    assert first == before                     # the committed main.tex is up to date with results


def test_refuses_the_frozen_progress_report(tmp_path):
    frozen = REPO_ROOT / "docs" / "report" / "progress" / "main.tex"
    before = frozen.read_bytes()
    r = subprocess.run([sys.executable, str(SCRIPT), "--tex", str(frozen)], capture_output=True, text=True)
    assert r.returncode != 0 and "frozen" in r.stderr
    assert frozen.read_bytes() == before
