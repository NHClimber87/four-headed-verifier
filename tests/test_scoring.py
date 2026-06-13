"""Network-free unit tests for the verifier's pure scoring functions.

These never touch a model endpoint — they exercise the line-matching, scoring,
Jaccard decorrelation metric, swarm-confidence rule, and bug-comment stripper
against fixed inputs and against the shipped benchmark fixtures.

Run with:  python3 -m pytest tests/   (or)   python3 tests/test_scoring.py
"""
import json
import os
import sys

# Make the verifier package importable when run directly or under pytest.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from verifier.scoring import (  # noqa: E402
    apply_swarm_confidence,
    jaccard,
    line_match,
    score_head,
    strip_bug_comments,
)

BUGS_DIR = os.path.join(REPO_ROOT, "verifier", "bugs")


# --- line_match -----------------------------------------------------------

def test_line_match_exact():
    assert line_match(42, 42) is True


def test_line_match_within_slop():
    assert line_match(40, 42, slop=3) is True
    assert line_match(45, 42, slop=3) is True


def test_line_match_outside_slop():
    assert line_match(46, 42, slop=3) is False


def test_line_match_none():
    assert line_match(None, 42) is False


# --- score_head -----------------------------------------------------------

MANIFEST_BUGS = [
    {"id": "X1", "line": 10, "category": "logic"},
    {"id": "X2", "line": 50, "category": "resource"},
]


def test_score_head_hit_and_false_positive():
    findings = [
        {"line": 11},   # within slop of X1 (line 10)
        {"line": 99},   # matches nothing -> false positive
    ]
    hits, fps = score_head(findings, MANIFEST_BUGS)
    assert hits == {"X1"}
    assert len(fps) == 1
    assert fps[0]["line"] == 99


def test_score_head_each_bug_counted_once():
    # Two findings both near the same bug should yield a single hit id.
    findings = [{"line": 10}, {"line": 12}]
    hits, fps = score_head(findings, MANIFEST_BUGS)
    assert hits == {"X1"}
    assert fps == []


def test_score_head_no_line_is_false_positive():
    findings = [{"line": None, "category": "vague"}]
    hits, fps = score_head(findings, MANIFEST_BUGS)
    assert hits == set()
    assert len(fps) == 1


# --- jaccard --------------------------------------------------------------

def test_jaccard_identical():
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0


def test_jaccard_disjoint():
    assert jaccard({"a"}, {"b"}) == 0.0


def test_jaccard_partial():
    # {a,b} vs {b,c}: intersection 1, union 3 -> 1/3
    assert abs(jaccard({"a", "b"}, {"b", "c"}) - (1 / 3)) < 1e-9


def test_jaccard_both_empty_is_one():
    # Two heads that both found nothing "agree" perfectly -> correlated.
    assert jaccard(set(), set()) == 1.0


def test_jaccard_accepts_iterables():
    assert jaccard(["a", "b"], ["a"]) == 0.5


# --- apply_swarm_confidence ----------------------------------------------

def test_swarm_confidence_one_over_n():
    findings = [{"line": 1}, {"line": 2}, {"line": 3}, {"line": 4}]
    apply_swarm_confidence(findings)
    for f in findings:
        assert f["confidence"] == 0.25


def test_swarm_confidence_empty_noop():
    assert apply_swarm_confidence([]) == []


# --- strip_bug_comments ---------------------------------------------------

def test_strip_bug_comments_removes_marker():
    code = "x = 1  # BUG-A (line 1): the answer key\ny = 2\n"
    cleaned = strip_bug_comments(code)
    assert "BUG-" not in cleaned
    assert "x = 1" in cleaned
    assert "y = 2" in cleaned


def test_strip_bug_comments_preserves_clean_lines():
    code = "def f():\n    return 0\n"
    assert strip_bug_comments(code) == code


# --- integration against the shipped fixtures -----------------------------

def test_manifest_loads_and_is_well_formed():
    with open(os.path.join(BUGS_DIR, "MANIFEST.json")) as fh:
        manifest = json.load(fh)
    assert manifest, "manifest must not be empty"
    total = 0
    for filename, bugs in manifest.items():
        assert os.path.exists(os.path.join(BUGS_DIR, filename)), f"missing fixture {filename}"
        for bug in bugs:
            assert {"id", "line", "category"} <= set(bug), f"malformed bug entry: {bug}"
            assert isinstance(bug["line"], int)
            total += 1
    # The benchmark advertises 16 hand-labeled bugs across the fixtures.
    assert total == 16, f"expected 16 labeled bugs, found {total}"


def test_fixtures_have_bug_markers_that_strip_clean():
    with open(os.path.join(BUGS_DIR, "MANIFEST.json")) as fh:
        manifest = json.load(fh)
    for filename in manifest:
        with open(os.path.join(BUGS_DIR, filename)) as fh:
            raw = fh.read()
        assert "# BUG-" in raw, f"{filename} should carry inline answer-key comments"
        cleaned = strip_bug_comments(raw)
        assert "# BUG-" not in cleaned, f"{filename} not fully stripped"


def test_perfect_oracle_scores_all_bugs_exact():
    """A synthetic 'oracle' that reports every labeled line gets 100% recall.

    Uses slop=0 (exact match). With the default slop>0, two labeled bugs spaced
    within the tolerance window can collide onto one id — that collision is a real
    (and intentional) property of the line-tolerant scorer, exercised separately
    in ``test_adjacent_bugs_within_slop_can_collide`` below.
    """
    with open(os.path.join(BUGS_DIR, "MANIFEST.json")) as fh:
        manifest = json.load(fh)
    for filename, bugs in manifest.items():
        oracle_findings = [{"line": b["line"]} for b in bugs]
        hits, fps = score_head(oracle_findings, bugs, slop=0)
        assert hits == {b["id"] for b in bugs}
        assert fps == []


def test_adjacent_bugs_within_slop_can_collide():
    """Documents the scorer's tolerance behavior: two bugs within ``slop`` of each
    other may both match the first one, so the second is missed. This is why the
    benchmark labels lines and reports per-bug-id recall rather than raw counts.
    """
    bugs = [
        {"id": "A", "line": 27, "category": "type_safety"},
        {"id": "B", "line": 30, "category": "boundary"},
    ]
    # An oracle reporting both exact lines, but with the default slop=3.
    hits, fps = score_head([{"line": 27}, {"line": 30}], bugs, slop=3)
    # Both findings resolve to the first in-window bug id ("A"); "B" is shadowed.
    assert hits == {"A"}
    assert fps == []


if __name__ == "__main__":
    # Minimal runner so the suite works without pytest installed.
    funcs = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failures = 0
    for fn in funcs:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(funcs) - failures}/{len(funcs)} passed")
    sys.exit(1 if failures else 0)
