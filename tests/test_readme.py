"""The README must be exactly what the committed results render to (no hand-edited numbers)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _renderer():
    spec = importlib.util.spec_from_file_location(
        "render_readme", ROOT / "scripts" / "render_readme.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not (ROOT / "results" / "benchmark.json").exists(), reason="results not built")
def test_readme_is_in_sync_with_results():
    r = _renderer()
    tpl = (ROOT / "docs" / "README.template.md").read_text(encoding="utf-8")
    expected = r.render(tpl, r.context())
    assert (ROOT / "README.md").read_text(encoding="utf-8") == expected, (
        "README.md is out of date: run `uv run python scripts/render_readme.py`"
    )
