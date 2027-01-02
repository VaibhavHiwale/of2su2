"""On GitHub Actions: list every regression test with its result on the run's summary page, and mark each failure on the pull
request. Locally this file changes nothing."""
import os

import pytest

_tests, _results = {}, {}


def pytest_collection_modifyitems(items):
    for it in items:
        doc = (getattr(it.obj, "__doc__", None) or "").strip().split("\n\n")[0]
        _tests[it.nodeid] = (it.name, " ".join(doc.split()), *it.location[:2])


def pytest_runtest_logreport(report):
    if report.when == "call" or report.outcome != "passed":          # set-up and tear-down only when they fail or skip
        if _results.get(report.nodeid, ("passed",))[0] != "failed":
            _results[report.nodeid] = (report.outcome, report.longreprtext if report.failed else "")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    cell = lambda s: s.replace("|", "\\|").replace("<", "&lt;").replace("\n", " ")
    state = lambda n: _results.get(n, ("not run", ""))[0]
    count = {s: sum(state(n) == s for n in _tests) for s in ("passed", "failed", "skipped", "not run")}
    icon = {"passed": "✅ passed", "failed": "❌ failed", "skipped": "⚪ skipped", "not run": "⚪ not run"}
    out = ["## Regression tests: " + ", ".join(f"{v} {k}" for k, v in count.items() if v), "",
           "| Result | Test | What it checks |", "|---|---|---|"]
    for n in sorted(_tests, key=lambda n: state(n) != "failed"):     # failures first
        out.append(f"| {icon[state(n)]} | `{_tests[n][0]}` | {cell(_tests[n][1])} |")
    for n, (res, text) in _results.items():
        if res == "failed":
            name, _, file, line = _tests[n]
            out += ["", f"<details><summary>❌ {name}</summary>", "", "```text", text[-6000:], "```", "</details>"]
            lines = text.strip().splitlines() or [""]
            why = next((s[1:].strip() for s in lines if s.startswith("E  ")), lines[-1]).replace("%", "%25")
            print(f"\n::error file={file},line={(line or 0) + 1},title=Regression test failed: {name}::{why}")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
