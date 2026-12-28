"""Contract, docstring-hygiene, and examples-parity guards (Layer 3).

Implements the automated contract checks defined in ``develop/parity.md`` §4.3:
1. ``__all__`` uniqueness and completeness.
2. Zero occurrences of ``FORBIDDEN_DOCSTRING_PHRASES`` and ``CEFET/RJ`` across ``src/``.
3. Mandatory ``Parameters:``, ``References:``, and ``Porting:`` on all public algorithm classes,
   plus verifying every ``Mirrors <file>.R`` target exists in the sibling R checkout.
4. Rendered 1:1 examples count, zero ``.docx``, zero tracebacks, and zero broken local links.
5. Dynamic README badges and zero hardcoded versions.
6. Both-sides R roxygen ``@references`` and hygiene check when the sibling R checkout is present.
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

import pytspredit as ts

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "pytspredit"
R_REPO_R = REPO_ROOT.parent / "tspredit" / "R"

FORBIDDEN_DOCSTRING_PHRASES = (
    "native implementation",
    "not a wrapper",
    "no external dependency",
    "zero external dependency",
    "canonical implementation",
    "backport",
)

# Base framework / container / data-structure classes exempt from algorithm paper citations.
_BASE_OR_CONTAINER_CLASSES = {
    "TsAbstractAn",
    "TsDataMv",
    "TsMvPrediction",
    "TsMvSpec",
    "TsProjection",
    "TsReg",
    "TsRegMv",
    "TsRegSW",
    "TsRegswMv",
    "TsSample",
}

# Identity no-op transforms without a specific academic paper citation.
_NO_PAPER_EXEMPT = {
    "TsAugNone",
    "TsFilNone",
    "TsNormNone",
}

# Pure utility / base / data / identity / plot R files exempt from @references.
_R_NO_REF_EXEMPT = {
    "data.R",
    "grf_series.R",
    "grf_ts.R",
    "grf_ts_pred.R",
    "ts_aug_none.R",
    "ts_data.R",
    "ts_data_mv.R",
    "ts_fil_none.R",
    "ts_norm_none.R",
    "ts_plot_mv.R",
    "ts_projection.R",
    "ts_reg.R",
    "ts_reg_mv.R",
    "ts_regsw.R",
    "ts_regsw_mv.R",
    "ts_sample.R",
    "tsanutils.R",
    "tslagutils.R",
    "tspredbench.R",
    "tspredbench_loadfulldata.R",
}


def _r_dir_readable() -> bool:
    try:
        return R_REPO_R.is_dir() and any(R_REPO_R.glob("*.R"))
    except PermissionError:
        return False


def _full_doc(obj) -> str:
    parts = [inspect.getdoc(obj) or ""]
    if inspect.isclass(obj):
        parts.append(inspect.getdoc(getattr(obj, "__init__", None)) or "")
    return "\n".join(parts)


def test_public_exports_complete_and_unique():
    assert len(ts.__all__) == len(set(ts.__all__))
    for name in ts.__all__:
        assert hasattr(ts, name), f"Missing exported symbol: {name}"


def test_docstring_hygiene_no_forbidden_phrases():
    py_files = sorted(SRC_ROOT.rglob("*.py"))
    assert len(py_files) > 0
    for path in py_files:
        text = path.read_text(encoding="utf-8").lower()
        for phrase in FORBIDDEN_DOCSTRING_PHRASES:
            assert phrase not in text, f"Forbidden phrase {phrase!r} found in {path}"
        assert "cefet/rj" not in text, f"Use 'UFCIRJ' instead of 'CEFET/RJ' in {path}"


_ALGO_FUNCTIONS = (
    "an_admissible",
    "an_envelope_bounds",
    "apply_an_envelope",
    "choose_gear",
    "detect_lags",
    "variance_exponent",
)


def test_all_algorithm_classes_have_parameters_references_and_porting():
    algo_classes = [
        getattr(ts, name)
        for name in ts.__all__
        if inspect.isclass(getattr(ts, name)) and name not in _BASE_OR_CONTAINER_CLASSES
    ]
    assert len(algo_classes) >= 40
    for cls in algo_classes:
        doc = _full_doc(cls)
        has_params = ("Parameters:" in doc) or ("Parameters\n" in doc)
        assert has_params, f"{cls.__name__} docstring missing 'Parameters:'"
        assert "Porting:" in doc, f"{cls.__name__} docstring missing 'Porting:'"
        if cls.__name__ not in _NO_PAPER_EXEMPT:
            assert "References:" in doc, f"{cls.__name__} docstring missing 'References:'"
    for fn_name in _ALGO_FUNCTIONS:
        fn = getattr(ts, fn_name)
        doc = _full_doc(fn)
        assert "Parameters:" in doc, f"{fn_name} docstring missing 'Parameters:'"
        assert "References:" in doc, f"{fn_name} docstring missing 'References:'"
        assert "Porting:" in doc, f"{fn_name} docstring missing 'Porting:'"


@pytest.mark.skipif(not _r_dir_readable(), reason="sibling ../tspredit/R checkout not readable")
def test_porting_r_files_exist_in_sibling_repo():
    r_files = {p.name for p in R_REPO_R.glob("*.R")}
    for name in ts.__all__:
        obj = getattr(ts, name)
        doc = inspect.getdoc(obj) or ""
        for match in re.finditer(r"Mirrors\s+[`\"']*([A-Za-z0-9_.-]+\.R)", doc):
            rf = match.group(1)
            assert rf in r_files, f"{name} cites non-existent R file {rf!r}"


def test_rendered_examples_clean_and_complete():
    nb_files = sorted((REPO_ROOT / "notebooks").rglob("*.md"))
    ex_root = REPO_ROOT / "examples"
    ex_files = sorted(p for p in ex_root.rglob("*.md") if p.name.casefold() != "readme.md")
    assert len(nb_files) == 104
    assert len(ex_files) == len(nb_files)
    assert list(ex_root.rglob("*.docx")) == []

    for md in ex_files:
        text = md.read_text(encoding="utf-8", errors="replace")
        assert "Traceback (most recent call last)" not in text, f"Traceback found in {md}"
        for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
            target = match.group(1).strip().split()[0]
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_path = target.split("#")[0]
            if target_path:
                assert (md.parent / target_path).resolve().exists(), (
                    f"Broken link {target!r} in {md}"
                )


def test_readme_dynamic_badges_and_no_hardcoded_versions():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "logo.png" in readme
    assert "img.shields.io/pypi/v/pytspredit.svg" in readme
    assert "img.shields.io/pypi/dm/pytspredit" in readme
    assert "img.shields.io/pypi/pyversions/pytspredit.svg" in readme
    assert "img.shields.io/github/stars/cefet-rj-dal/pytspredit" in readme
    assert "License-MIT" in readme
    assert "current package version" not in readme.lower()
    assert "pip install pytspredit==" not in readme.lower()
    assert "cefet/rj" not in readme.lower()


@pytest.mark.skipif(not _r_dir_readable(), reason="sibling ../tspredit/R checkout not readable")
def test_sibling_r_roxygen_references_and_hygiene():
    for path in sorted(R_REPO_R.glob("*.R")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except PermissionError:
            pytest.skip("sibling ../tspredit/R files not readable in current sandbox")
        low = text.lower()
        for phrase in FORBIDDEN_DOCSTRING_PHRASES:
            assert phrase not in low, f"Forbidden phrase {phrase!r} found in {path.name}"
        assert "cefet/rj" not in low, f"Use 'UFCIRJ' instead of 'CEFET/RJ' in {path.name}"
        if "@export" in text and path.name not in _R_NO_REF_EXEMPT:
            assert "@references" in text, f"Missing @references in exported R file {path.name}"
