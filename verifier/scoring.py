"""Pure scoring + decorrelation functions for the 4-headed verifier.

These functions have NO network or filesystem dependencies — they operate on
plain Python data structures (finding dicts, manifest bug dicts, sets). They are
isolated here so they can be unit-tested without a live model endpoint.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence


def line_match(finding_line, bug_line: int, slop: int = 3) -> bool:
    """Return True if a finding's reported line is within ``slop`` of a known bug line.

    Models rarely cite the exact same line a human labeler chose, so we allow a
    small tolerance window. ``finding_line`` may be ``None`` (no line cited).
    """
    if finding_line is None:
        return False
    return abs(finding_line - bug_line) <= slop


def score_head(
    findings: Sequence[Mapping],
    manifest_bugs: Sequence[Mapping],
    slop: int = 3,
) -> tuple[set, list]:
    """Score one head's findings against the labeled manifest.

    Returns ``(hits, false_positives)`` where ``hits`` is the set of bug ids the
    head detected (matched within ``slop`` lines) and ``false_positives`` is the
    list of findings that matched no known bug.
    """
    hits: set = set()
    false_positives: list = []
    for f in findings:
        fl = f.get("line")
        matched = False
        for bug in manifest_bugs:
            if line_match(fl, bug["line"], slop):
                hits.add(bug["id"])
                matched = True
                break
        if not matched:
            false_positives.append(f)
    return hits, false_positives


def jaccard(set_a: Iterable, set_b: Iterable) -> float:
    """Jaccard similarity between two sets of detected bug ids.

    Two empty sets are defined as identical (1.0): if neither head found
    anything, they "agree" perfectly (and are maximally correlated). Lower
    Jaccard between two heads means they detected *different* bugs — i.e. they
    are decorrelated, which is the property this harness is built to measure.
    """
    a = set(set_a)
    b = set(set_b)
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def apply_swarm_confidence(findings: list) -> list:
    """Apply the Swarm head's 1/N self-confidence rule, in place.

    The Swarm head casts a wide net; its strategy is volume, not precision, so
    each finding's confidence is normalized to ``1/N`` where N is the finding
    count. Returns the same list for convenience.
    """
    n = len(findings)
    if n:
        for f in findings:
            f["confidence"] = round(1.0 / n, 3)
    return findings


def strip_bug_comments(code: str, marker: str = "# BUG-") -> str:
    """Remove inline ``# BUG-X`` answer-key comments before sending code to a model.

    The benchmark fixtures carry their answers inline so they are human-auditable;
    those comments must be stripped before review or the model would simply read
    the answers.
    """
    out = []
    for line in code.split("\n"):
        if marker in line:
            out.append(line[: line.index(marker)].rstrip())
        else:
            out.append(line)
    return "\n".join(out)
