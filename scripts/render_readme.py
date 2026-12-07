"""Render README.md from docs/README.template.md and the committed results/*.json.

Every number in the README is a `{{path.to.value}}` reference into the result files, so the
README cannot drift from what the code actually produces. CI re-renders and fails on any diff
(tests/test_readme.py).

    uv run python scripts/render_readme.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "ident": "results/identification.json",
    "est": "results/estimation.json",
    "bench": "results/benchmark.json",
}
TABLES = {"bench_table": "results/benchmark.md"}


def context() -> dict:
    ctx = {k: json.loads((ROOT / v).read_text(encoding="utf-8")) for k, v in SOURCES.items()}
    ctx |= {k: (ROOT / v).read_text(encoding="utf-8").strip() for k, v in TABLES.items()}
    return ctx


def lookup(ctx: dict, path: str):
    cur = ctx
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def render(template: str, ctx: dict) -> str:
    def sub(m: re.Match) -> str:
        val = lookup(ctx, m.group(1).strip())
        return str(val)

    return re.sub(r"\{\{\s*([\w.\-]+)\s*\}\}", sub, template)


def main() -> None:
    tpl = (ROOT / "docs" / "README.template.md").read_text(encoding="utf-8")
    (ROOT / "README.md").write_text(render(tpl, context()), encoding="utf-8")
    print("README.md rendered")


if __name__ == "__main__":
    main()
