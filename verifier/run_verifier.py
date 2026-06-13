#!/usr/bin/env python3
"""4-Headed Verifier — decorrelated ensemble code review + bug benchmark.

Fires four personality-divergent reviewer "heads" (Sniper / Scout / Specialist /
Swarm) against the SAME OpenAI-compatible /v1/chat/completions endpoint, scores
each head's findings against a hand-labeled line-level bug manifest, and computes
pairwise Jaccard overlap to measure how *decorrelated* the heads actually are.

The premise: a single reviewer (one prompt, one temperature) has one blind-spot
profile. If you instead run several reviewers that are each pinned to a different
bug domain, temperature, output-budget and confidence schema, do they find
genuinely *different* bugs, or do they share blind spots? Jaccard quantifies it:
lower overlap = more coverage from the same underlying model.

Works with ANY OpenAI-compatible server (llama.cpp, vLLM, Ollama with the OpenAI
shim, LM Studio, or a hosted provider). Stdlib only — no external dependencies.

Quickstart:
    python3 run_verifier.py --base-url http://localhost:8000 --model my-model

Defaults are read from environment variables (see .env.example):
    VERIFIER_BASE_URL   (default http://localhost:8000)
    VERIFIER_MODEL      (default local-model)
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request

C = "\033[36m"; G = "\033[32m"; Y = "\033[33m"; R = "\033[31m"
M = "\033[35m"; B = "\033[1m"; D = "\033[2m"; X = "\033[0m"

# Pure, network-free scoring helpers live in scoring.py so they can be unit-tested.
try:
    from .scoring import (
        apply_swarm_confidence,
        jaccard,
        score_head,
        strip_bug_comments,
    )
except ImportError:  # run directly as a script, not as a package
    from scoring import (  # type: ignore
        apply_swarm_confidence,
        jaccard,
        score_head,
        strip_bug_comments,
    )

VERDICT_SCHEMA = """\
Output ONLY a JSON object with this exact structure, no other text:
{
  "findings": [
    {
      "line": <int>,
      "end_line": <int or null>,
      "signal": "deposit" | "follow",
      "category": "<string: what class of bug>",
      "confidence": <float 0.0-1.0>,
      "rationale": "<1-2 sentences>"
    }
  ]
}
If you find nothing in your domain, return {"findings": []}.
"""

HEADS = {
    "sniper": {
        "name": "Sniper",
        "color": R,
        "temperature": 0.0,
        "system": f"""You are SNIPER — a precise, high-confidence code verifier.

DOMAIN: Control flow and logic errors. Incorrect conditionals, unreachable code, wrong loop bounds, inverted checks, short-circuit mistakes, dead branches.

CONSTRAINT: You may report AT MOST 3 findings. Every finding MUST cite an exact line number. Only report what you are highly confident about. If you are uncertain, do not report it.

For each finding, decide:
- "deposit" = you can name the exact bug and how it manifests
- "follow" = something looks off but you cannot close the causal chain

{VERDICT_SCHEMA}""",
    },
    "scout": {
        "name": "Scout",
        "color": C,
        "temperature": 0.3,
        "system": f"""You are SCOUT — a fast, surface-level code verifier.

DOMAIN: Type safety, null/None paths, boundary conditions, off-by-one errors, missing input validation, type coercion bugs.

CONSTRAINT: Your ENTIRE response must be under 250 tokens. Be terse. Scan fast, flag what jumps out. Skip anything that requires deep reasoning — that's not your job.

For each finding, decide:
- "deposit" = obvious type/boundary bug visible on inspection
- "follow" = smells like a boundary issue but needs deeper analysis

{VERDICT_SCHEMA}""",
    },
    "specialist": {
        "name": "Specialist",
        "color": M,
        "temperature": 0.0,
        "system": f"""You are SPECIALIST — a deep, single-focus code verifier.

DOMAIN: State management, concurrency, resource lifecycle. Thread safety, lock ordering, resource leaks (file handles, connections, memory), shared mutable state, TOCTOU races, cleanup on error paths.

CONSTRAINT: You must find exactly ONE issue — the single most critical problem in your domain. Bet your entire confidence on it. If you report one finding at 0.95 confidence, that means you are mass-betting that THIS is the real bug. Do not hedge with multiple low-confidence findings.

For each finding, decide:
- "deposit" = you can describe the race/leak/lifecycle bug concretely
- "follow" = the resource/state pattern looks dangerous but you cannot prove the failure

{VERDICT_SCHEMA}""",
    },
    "swarm": {
        "name": "Swarm",
        "color": Y,
        "temperature": 0.7,
        "system": f"""You are SWARM — a broad, exhaustive code verifier.

DOMAIN: Unconstrained. You look for ANYTHING wrong — logic, style, safety, assumptions, missing error handling, silent failures, API misuse, naming issues, implicit dependencies.

CONSTRAINT: Find as many issues as possible. Your confidence for each finding is automatically 1/N where N is your total finding count. (If you find 10 things, each is 0.1 confidence.) This means volume is your strategy — cast a wide net. Include things you are only slightly suspicious about.

For each finding, decide:
- "deposit" = you can name what is wrong
- "follow" = something feels off but you cannot pin it down

{VERDICT_SCHEMA}""",
    },
}


def call_head(base_url, model, head_id, head_cfg, code_text, filename, timeout=600):
    """Fire one head against the endpoint and return parsed findings."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    user_msg = (
        f"Review the following Python file for bugs.\n\n"
        f"Filename: {filename}\n\n```python\n{code_text}\n```"
    )

    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": head_cfg["system"]},
            {"role": "user", "content": user_msg},
        ],
        "temperature": head_cfg["temperature"],
        # max_tokens=-1 / n_predict=-1 mean "no cap" on llama.cpp; harmless to
        # other servers that ignore the extra key.
        "max_tokens": -1,
        "n_predict": -1,
        "cache_prompt": False,
    }).encode()

    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("VERIFIER_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=payload, headers=headers)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except Exception as e:
        print(f"  {head_cfg['color']}ERROR{X} {head_id}: {e}")
        return {"findings": [], "error": str(e), "wall_s": time.time() - t0}

    wall = time.time() - t0
    raw = data["choices"][0]["message"]["content"]

    # Strip markdown fences if present
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    # Try to extract JSON from the response
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                result = json.loads(text[start:end])
            except json.JSONDecodeError:
                print(f"  {head_cfg['color']}PARSE FAIL{X} {head_id}: {raw[:200]}")
                return {"findings": [], "parse_error": raw[:500], "wall_s": wall}
        else:
            print(f"  {head_cfg['color']}NO JSON{X} {head_id}: {raw[:200]}")
            return {"findings": [], "parse_error": raw[:500], "wall_s": wall}

    findings = result.get("findings", [])

    # Apply the Swarm head's 1/N self-confidence rule
    if head_id == "swarm" and findings:
        apply_swarm_confidence(findings)

    usage = data.get("usage", {})
    return {
        "findings": findings,
        "wall_s": wall,
        "tokens_in": usage.get("prompt_tokens", 0),
        "tokens_out": usage.get("completion_tokens", 0),
    }


def run_file(base_url, model, filepath, manifest_bugs, timeout=600):
    """Run all 4 heads against one file and return results."""
    filename = os.path.basename(filepath)
    with open(filepath) as fh:
        code = fh.read()

    # Strip inline answer-key comments so the model reviews clean code.
    clean_code = strip_bug_comments(code)

    print(f"\n{B}{C}{'='*60}{X}")
    print(f"{B}File: {filename}{X}  ({len(manifest_bugs)} known bugs)")
    print(f"{D}Known: {', '.join(b['id'] + ' L' + str(b['line']) + ' (' + b['category'] + ')' for b in manifest_bugs)}{X}")
    print(f"{C}{'='*60}{X}")

    results = {}
    print(f"  Firing all 4 heads concurrently...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {}
        for head_id, head_cfg in HEADS.items():
            f = pool.submit(call_head, base_url, model, head_id, head_cfg, clean_code, filename, timeout)
            futures[f] = (head_id, head_cfg)
        for f in concurrent.futures.as_completed(futures):
            head_id, head_cfg = futures[f]
            try:
                r = f.result()
            except Exception as e:
                r = {"findings": [], "error": str(e), "wall_s": 0}
            n = len(r["findings"])
            wall = r.get("wall_s", 0)
            print(f"  {head_cfg['color']}{B}{head_cfg['name']}{X} done: {n} findings, {wall:.1f}s")
            results[head_id] = r

    # Score each head
    print(f"\n  {B}Scores vs manifest:{X}")
    head_hits = {}
    for head_id, head_cfg in HEADS.items():
        r = results[head_id]
        hits, fps = score_head(r["findings"], manifest_bugs)
        head_hits[head_id] = hits
        hit_str = ", ".join(sorted(hits)) if hits else "none"
        fp_count = len(fps)
        recall = len(hits) / len(manifest_bugs) if manifest_bugs else 0
        print(f"    {head_cfg['color']}{head_cfg['name']:12s}{X} hits=[{hit_str}] recall={recall:.0%} false_pos={fp_count}")
        for f in r["findings"]:
            sig = f.get("signal", "?")
            conf = f.get("confidence", "?")
            line = f.get("line", "?")
            cat = f.get("category", "?")
            rat = f.get("rationale", "")[:80]
            print(f"      L{line:<4} [{sig}] conf={conf} {cat}: {rat}")

    # Jaccard overlap between all pairs
    print(f"\n  {B}Jaccard overlap (detection sets):{X}")
    head_ids = list(HEADS.keys())
    for i in range(len(head_ids)):
        for j in range(i + 1, len(head_ids)):
            a, b = head_ids[i], head_ids[j]
            j_score = jaccard(head_hits[a], head_hits[b])
            color = G if j_score < 0.5 else Y if j_score < 0.8 else R
            print(f"    {HEADS[a]['name']:12s} x {HEADS[b]['name']:12s} = {color}{j_score:.2f}{X}")

    # Consensus analysis
    all_bugs = set(b["id"] for b in manifest_bugs)
    found_by_any = set()
    found_by_all = set()
    for bug in manifest_bugs:
        heads_finding = [hid for hid, hits in head_hits.items() if bug["id"] in hits]
        if heads_finding:
            found_by_any.add(bug["id"])
        if len(heads_finding) == len(HEADS):
            found_by_all.add(bug["id"])

    print(f"\n  {B}Coverage:{X}")
    print(f"    Found by ANY head:  {len(found_by_any)}/{len(all_bugs)} ({', '.join(sorted(found_by_any))})")
    print(f"    Found by ALL heads: {len(found_by_all)}/{len(all_bugs)} ({', '.join(sorted(found_by_all))})")
    missed = all_bugs - found_by_any
    if missed:
        print(f"    {R}Missed entirely:  {', '.join(sorted(missed))}{X}")

    return {
        "file": filename,
        "head_results": {hid: {"findings": r["findings"], "wall_s": r.get("wall_s", 0),
                                "tokens_in": r.get("tokens_in", 0), "tokens_out": r.get("tokens_out", 0)}
                         for hid, r in results.items()},
        "head_hits": {hid: sorted(hits) for hid, hits in head_hits.items()},
        "found_by_any": sorted(found_by_any),
        "found_by_all": sorted(found_by_all),
        "missed": sorted(missed),
        "jaccard_pairs": {
            f"{head_ids[i]}_{head_ids[j]}": jaccard(head_hits[head_ids[i]], head_hits[head_ids[j]])
            for i in range(len(head_ids)) for j in range(i + 1, len(head_ids))
        },
    }


def check_health(base_url, timeout=5):
    """Best-effort health check. Returns True if the server looks reachable.

    Tries the common /health endpoint; if the server doesn't expose one, falls
    back to treating any HTTP response as "reachable" rather than hard-failing,
    since /health is not part of the OpenAI spec.
    """
    url = f"{base_url.rstrip('/')}/health"
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            try:
                health = json.loads(resp.read().decode())
                return health.get("status", "ok") == "ok"
            except json.JSONDecodeError:
                return True
    except urllib.error.HTTPError:
        # Server answered (e.g. 404 on /health) — it's up, just no health route.
        return True
    except Exception:
        return False


def main(argv=None):
    default_base = os.environ.get("VERIFIER_BASE_URL", "http://localhost:8000")
    default_model = os.environ.get("VERIFIER_MODEL", "local-model")
    here = os.path.dirname(os.path.abspath(__file__))

    ap = argparse.ArgumentParser(description="4-Headed Verifier — decorrelated ensemble code review")
    ap.add_argument("--base-url", default=default_base,
                    help="OpenAI-compatible server base URL (env: VERIFIER_BASE_URL)")
    ap.add_argument("--model", default=default_model,
                    help="Model id to request (env: VERIFIER_MODEL)")
    ap.add_argument("--bug-dir", default=os.path.join(here, "bugs"))
    ap.add_argument("--out", default=os.path.join(here, "results"))
    ap.add_argument("--file", help="Run only this bug file (basename)")
    ap.add_argument("--timeout", type=int, default=600, help="Per-request timeout in seconds")
    ap.add_argument("--no-health-check", action="store_true",
                    help="Skip the pre-flight /health probe")
    args = ap.parse_args(argv)

    manifest_path = os.path.join(args.bug_dir, "MANIFEST.json")
    with open(manifest_path) as fh:
        manifest = json.load(fh)

    if not args.no_health_check and not check_health(args.base_url):
        print(f"{R}Cannot reach server at {args.base_url}.{X}")
        print(f"{D}Start an OpenAI-compatible server, or pass --no-health-check.{X}")
        sys.exit(1)

    print(f"{B}{C}4-Headed Verifier — Jaccard Decorrelation Test{X}")
    print(f"{D}Server: {args.base_url}  Model: {args.model}{X}")
    print(f"{D}Heads: {', '.join(h['name'] for h in HEADS.values())}{X}")

    os.makedirs(args.out, exist_ok=True)
    all_results = []

    files = sorted(manifest.keys())
    if args.file:
        files = [f for f in files if f == args.file]

    for filename in files:
        filepath = os.path.join(args.bug_dir, filename)
        if not os.path.exists(filepath):
            print(f"{Y}SKIP: {filename} not found{X}")
            continue
        bugs = manifest[filename]
        result = run_file(args.base_url, args.model, filepath, bugs, args.timeout)
        all_results.append(result)

    # Summary
    print(f"\n{B}{C}{'='*60}{X}")
    print(f"{B}SUMMARY{X}")
    print(f"{C}{'='*60}{X}")

    total_bugs = sum(len(manifest[f]) for f in files if f in manifest)
    total_found_any = sum(len(r["found_by_any"]) for r in all_results)
    total_found_all = sum(len(r["found_by_all"]) for r in all_results)
    total_missed = sum(len(r["missed"]) for r in all_results)

    print(f"  Total bugs: {total_bugs}")
    if total_bugs:
        print(f"  Found by ANY head: {total_found_any}/{total_bugs} ({total_found_any/total_bugs:.0%})")
        print(f"  Found by ALL heads: {total_found_all}/{total_bugs} ({total_found_all/total_bugs:.0%})")
    print(f"  Missed entirely: {total_missed}/{total_bugs}")

    # Average Jaccard across all pairs
    all_jaccards = {}
    for r in all_results:
        for pair, j in r["jaccard_pairs"].items():
            all_jaccards.setdefault(pair, []).append(j)
    print(f"\n  {B}Average Jaccard (lower = more decorrelated = better):{X}")
    for pair, vals in sorted(all_jaccards.items()):
        avg = sum(vals) / len(vals)
        a, b = pair.split("_")
        color = G if avg < 0.5 else Y if avg < 0.8 else R
        print(f"    {HEADS[a]['name']:12s} x {HEADS[b]['name']:12s} = {color}{avg:.2f}{X}")

    overall_avg = (sum(sum(v) for v in all_jaccards.values())
                   / sum(len(v) for v in all_jaccards.values())) if all_jaccards else 0
    print(f"\n  {B}Overall mean Jaccard: {G if overall_avg < 0.5 else Y if overall_avg < 0.8 else R}{overall_avg:.2f}{X}")
    if overall_avg < 0.5:
        print(f"  {G}{B}DECORRELATED{X} — heads find genuinely different things")
    elif overall_avg < 0.8:
        print(f"  {Y}{B}MODERATE{X} — some decorrelation but shared blind spots visible")
    else:
        print(f"  {R}{B}CORRELATED{X} — head constraints are cosmetic, heads agree too much")

    # Per-head recall
    print(f"\n  {B}Per-head recall:{X}")
    for head_id, head_cfg in HEADS.items():
        hits = set()
        for r in all_results:
            hits.update(r["head_hits"].get(head_id, []))
        recall = len(hits) / total_bugs if total_bugs else 0
        print(f"    {head_cfg['color']}{head_cfg['name']:12s}{X} {len(hits)}/{total_bugs} ({recall:.0%})")

    # Save results
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_path = os.path.join(args.out, f"verifier-run-{ts}.json")
    with open(out_path, "w") as fh:
        json.dump({"timestamp": ts, "base_url": args.base_url, "model": args.model,
                   "results": all_results}, fh, indent=2)
    print(f"\n  Results saved: {out_path}")


if __name__ == "__main__":
    main()
