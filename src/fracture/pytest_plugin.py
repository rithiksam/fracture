"""Pytest support: any ``*.fracture.json`` suite is collected as a set of tests.

Guards must pass. Known failures are ``xfail`` until a better model fixes them.
"""

from __future__ import annotations

import json

import pytest


def pytest_collect_file(parent, file_path):
    if file_path.name.endswith(".fracture.json"):
        return SuiteFile.from_parent(parent, path=file_path)


class SuiteFile(pytest.File):
    def collect(self):
        self.suite = json.loads(self.path.read_text())
        self.report = None
        for case in self.suite["cases"]:
            item = CaseItem.from_parent(self, name=case["id"], case=case)
            if case["kind"] == "known":
                item.add_marker(pytest.mark.xfail(reason="known failure", strict=False))
            yield item

    def results(self):
        if self.report is None:
            from .config import build_lab
            from .regression import run_suite

            lab, dataset = build_lab(
                self.suite["config"], self.path.parent / self.suite.get("config_root", ".")
            )
            self.report = run_suite(self.suite, lab, dataset).table.set_index("id")
        return self.report


class CaseFailed(Exception):
    pass


class CaseItem(pytest.Item):
    def __init__(self, *, case, **kwargs):
        super().__init__(**kwargs)
        self.case = case

    def runtest(self):
        row = self.parent.results().loc[self.case["id"]]
        if row["fails_now"]:
            raise CaseFailed(
                f"{self.case['artifact']} at {self.case['severity']:.3f} on "
                f"{self.case['sample']}: damage {row['damage_now']:.3f} "
                f"(was {row['damage_then']:.3f}, limit {self.parent.suite['criterion']['threshold']})"
            )

    def repr_failure(self, excinfo, style=None):
        if isinstance(excinfo.value, CaseFailed):
            return str(excinfo.value)
        return super().repr_failure(excinfo, style)

    def reportinfo(self):
        return self.path, 0, f"fracture: {self.name}"
