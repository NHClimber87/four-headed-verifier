# 4-Headed Verifier

**Decorrelated ensemble code review — and a way to measure whether it actually works.**

A single LLM reviewer has one blind-spot profile: one prompt, one temperature,
one way of looking at code. Ask it to review the same file twice and it tends to
flag the same things and miss the same things. The 4-Headed Verifier fires
**four personality-divergent reviewer "heads"** at the *same* model endpoint —
each pinned to a different bug domain, temperature, output budget, and confidence
schema — then **measures how decorrelated they actually are** using pairwise
Jaccard overlap against a hand-labeled bug benchmark.

The claim being tested is falsifiable: *do four different reviewer personas drawn
from one model find genuinely different bugs, or do they share blind spots?* This
tool gives you a number.

- **Stdlib only.** No external runtime dependencies. Python 3.9+. Runs anywhere.
- **Any OpenAI-compatible endpoint.** llama.cpp, vLLM, Ollama (OpenAI shim),
  LM Studio, or a hosted provider — point `--base-url` at it.
- **Self-contained benchmark.** 16 hand-labeled, line-level bugs across three
  realistic Python modules; answer-key comments are stripped before review.

---

## The four heads

Each head is a system prompt that constrains *what it looks for* and *how it
reports*. The constraints are the whole point — they push the heads apart so they
don't all converge on the same easy bugs.

| Head | Domain | Temp | Constraint (the forcing function) |
|---|---|---|---|
| **Sniper** | Control flow & logic errors | 0.0 | At most **3** findings, each high-confidence, exact line required |
| **Scout** | Type safety, boundaries, off-by-one | 0.3 | Response under **250 tokens** — scan fast, skip deep reasoning |
| **Specialist** | Concurrency, resource lifecycle, state | 0.0 | Exactly **ONE** finding — bet all confidence on the single worst bug |
| **Swarm** | Unconstrained — anything wrong | 0.7 | **Volume** strategy; each finding's confidence is auto-set to `1/N` |

The heads fire concurrently against one endpoint, so an ensemble run costs roughly
the wall-clock of its slowest head, not the sum.

### The deposit / follow signal (foraging schema)

Every finding carries a `signal` field — a deliberately small, two-state
foraging-style vocabulary inspired by how ants mark trails:

- **`deposit`** — "I can name the exact bug and how it manifests." A strong
  marker: the head has closed the causal chain.
- **`follow`** — "Something looks off here but I can't prove the failure." A weak
  marker: worth another head's attention, not yet a confirmed bug.

This separates *confirmed* findings from *leads*, which matters when you aggregate
several heads: a `follow` from one head over a region another head ignored is
exactly the kind of signal a single reviewer would have dropped on the floor.

---

## The decorrelation metric

For each file, every head produces a set of **detected bug ids** (a finding
counts as a hit if its reported line is within a tolerance window of a labeled
bug). For each pair of heads we compute the **Jaccard similarity** of their hit
sets:

```
J(A, B) = |hits(A) ∩ hits(B)| / |hits(A) ∪ hits(B)|
```

- **Low Jaccard (→ 0)** = the two heads found *different* bugs = **decorrelated**
  = the ensemble is buying you coverage.
- **High Jaccard (→ 1)** = the heads found the *same* bugs = **correlated** = the
  persona constraints are cosmetic and you're paying 4x for one reviewer.

The tool reports per-pair Jaccard, an overall mean, and a verdict:
`DECORRELATED` (< 0.5) / `MODERATE` (< 0.8) / `CORRELATED` (≥ 0.8).

---

## What a real run looks like

A full run is committed at [`examples/example-run.json`](examples/example-run.json).
Aggregated across the three benchmark files (16 labeled bugs):

| Head | Recall | Bugs found |
|---|---|---|
| Sniper | 4/16 | 1D, 2C, 2D, 3B |
| Scout | 4/16 | 1B, 1D, 2C, 2D |
| Specialist | 2/16 | 1A, 3C |
| Swarm | 9/16 | 1A, 1B, 1C, 1D, 1F, 2A, 2B, 2C, 2E |

- **Best single head (Swarm): 56% recall.**
- **Union of all four heads: 75% recall (12/16)** — **+3 bugs** the best single
  head missed, recovered purely from decorrelation.
- **Overall mean Jaccard: 0.21 → DECORRELATED.** The heads are genuinely looking
  at different things; Sniper×Specialist and Scout×Specialist overlapped *zero*.

That is the entire thesis in one table: the ensemble's value is the *union*, and
the union is only worth having if the heads are decorrelated — which this run
confirms they are.

---

## Quickstart

You need a running OpenAI-compatible server exposing `/v1/chat/completions`.

```bash
# 1. Point the verifier at your endpoint (flags or env vars)
cp .env.example .env        # then edit, OR just pass flags:

# 2. Run the full benchmark
python3 verifier/run_verifier.py \
    --base-url http://localhost:8000 \
    --model my-model-id

# Run a single file
python3 verifier/run_verifier.py --base-url http://localhost:8000 \
    --model my-model-id --file bug3_task_scheduler.py
```

Results stream to the terminal (colorized) and a timestamped JSON lands in
`verifier/results/` (gitignored).

Installed as a package, the console script `four-headed-verifier` is also
available:

```bash
pip install -e .
four-headed-verifier --base-url http://localhost:8000 --model my-model-id
```

### Run the tests (no network, no model needed)

```bash
python3 tests/test_scoring.py     # stdlib runner, zero deps
# or, if you have pytest:
python3 -m pytest tests/ -q
```

---

## Configuration knobs

| Flag | Env var | Default | What it controls |
|---|---|---|---|
| `--base-url` | `VERIFIER_BASE_URL` | `http://localhost:8000` | OpenAI-compatible server base URL |
| `--model` | `VERIFIER_MODEL` | `local-model` | Model id sent in the request |
| (auth) | `VERIFIER_API_KEY` | _(unset)_ | Optional bearer token; only if your endpoint needs it |
| `--bug-dir` | — | `verifier/bugs` | Directory holding fixtures + `MANIFEST.json` |
| `--out` | — | `verifier/results` | Where run JSONs are written |
| `--file` | — | _(all)_ | Run only one benchmark file by basename |
| `--timeout` | — | `600` | Per-request timeout in seconds |
| `--no-health-check` | — | off | Skip the pre-flight `/health` probe |

---

## The benchmark format

`verifier/bugs/MANIFEST.json` maps each fixture file to a list of labeled bugs:

```json
{
  "bug1_data_pipeline.py": [
    {"id": "1A", "line": 12, "category": "resource",
     "description": "file handle never closed (resource leak)"},
    {"id": "1C", "line": 30, "category": "boundary",
     "description": "off-by-one: <= should be < (excludes valid boundary value)"}
  ]
}
```

Each fixture also carries the answer key **inline** as `# BUG-X (line N): ...`
comments so the benchmark is human-auditable. Those comments are **stripped at
review time** (see `strip_bug_comments` in `verifier/scoring.py`) so the model
never sees the answers — it reviews clean code.

The bug families span resource leaks, off-by-one / boundary errors, type-safety
crashes, TOCTOU races, silent-`except` swallowing, retry-backoff logic errors,
wrong-exception-variable references, and dependency-scheduling logic — chosen to
spread across all four heads' domains.

### Adding your own benchmark files

1. Drop a `.py` file into `verifier/bugs/` with `# BUG-X (line N): ...` markers.
2. Add a matching entry to `MANIFEST.json` (`id`, `line`, `category`,
   `description`).
3. Re-run. New files are picked up automatically.

---

## Scoring notes (earned, on purpose)

The scorer matches a finding to a labeled bug if the reported line is **within a
tolerance window** (`slop=3` by default), because models rarely cite the exact
line a human labeler chose. This has a real, intentional consequence the tests
document explicitly:

> **Two labeled bugs spaced within the tolerance window can collide onto one id.**
> In the shipped benchmark, bugs `1B` (line 27) and `1C` (line 30) are exactly 3
> apart; a finding near either can resolve to the first one in manifest order,
> shadowing the second.

This is why the benchmark reports **per-bug-id recall** (and union coverage)
rather than raw finding counts — and why the test suite includes
`test_adjacent_bugs_within_slop_can_collide` to pin the behavior rather than
pretend it away. If you label bugs closer than `slop` lines, expect collisions;
space them out or lower `slop` for exact matching.

---

## Why this exists

Multi-agent / ensemble review is easy to *claim* and hard to *justify* — it costs
N times the tokens, so it had better find N-decorrelated bugs. Most "panel of
reviewers" setups never measure whether the panel members are actually
independent. This harness makes that the first-class output: a single number
(mean Jaccard) that tells you whether your ensemble is buying coverage or just
re-running the same reviewer four times. The benchmark and the persona prompts are
the reusable IP; swap in your own models, your own heads, or your own labeled
bugs.

## License

MIT — see [LICENSE](LICENSE).
