#!/usr/bin/env python3
"""
Run scripted conversations against the agent and check the results — the practical way to test the LLM part.

    python scripts/llm_eval.py --offline                  # free; checks all deterministic behaviour, wording checks show as WARN
    python scripts/llm_eval.py                            # real model (needs ANTHROPIC_API_KEY / HF_TOKEN; costs a few cents)
    python scripts/llm_eval.py --repeat 5                 # LLMs vary: run each scenario 5x and see how often it passes
    python scripts/llm_eval.py --only lhermitte -v        # one scenario, show full replies
    python scripts/llm_eval.py --report out.json          # transcripts + results for later comparison (e.g. before/after a prompt edit)

Scenarios live in tests/llm_scenarios.json (see its "_comment" for the available checks). Add your own: copy a scenario,
change "say" and "expect". Exit code 1 if any HARD check fails; 'soft' checks only warn; 'REVIEW_*' scenarios just show
you what happens so you can decide whether it is what you want.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TIERS = ["LOW", "WATCH", "MODERATE", "HIGH", "CRITICAL_EMERGENCY"]


def evaluate(turn, checks: dict) -> list[tuple[str, bool, str]]:
    """-> [(check description, passed, detail)]"""
    out = []
    reply = turn.reply.lower()
    for name, want in checks.items():
        if name == "tier_is":
            ok, d = turn.tier == want, f"tier={turn.tier}"
        elif name == "tier_at_least":
            ok, d = TIERS.index(turn.tier) >= TIERS.index(want), f"tier={turn.tier}"
        elif name == "goal":
            ok, d = turn.goal == want, f"goal={turn.goal}"
        elif name == "phase":
            ok, d = turn.phase_after == want, f"phase={turn.phase_after}"
        elif name == "path":
            ok, d = turn.path == want, f"path={turn.path}"
        elif name == "llm_calls":
            ok, d = turn.llm_calls == want, f"llm_calls={turn.llm_calls}"
        elif name == "max_llm_calls":
            ok, d = turn.llm_calls <= want, f"llm_calls={turn.llm_calls}"
        elif name == "mri_results_ready":
            ok, d = turn.mri_results_ready == want, f"mri_results_ready={turn.mri_results_ready}"
        elif name == "reply_max_chars":
            ok, d = len(turn.reply) <= want, f"{len(turn.reply)} chars"
        elif name == "reply_contains_any":
            ok, d = any(w.lower() in reply for w in want), "none of them found"
        elif name == "reply_contains_all":
            miss = [w for w in want if w.lower() not in reply]
            ok, d = not miss, f"missing {miss}"
        elif name == "reply_not_contains":
            hit = [w for w in want if w.lower() in reply]
            ok, d = not hit, f"found {hit}"
        elif name == "features_contain_any":
            if not want:
                ok, d = not turn.features, f"features={turn.features}"
            else:
                ok, d = any(w.lower() in " ".join(turn.features).lower() for w in want), f"features={turn.features}"
        else:
            ok, d = False, "unknown check"
        out.append((f"{name} {want if not isinstance(want, list) or len(str(want)) < 60 else '[…]'}", ok, "" if ok else d))
    return out


def run_scenario(sc, llm, dt, verbose):
    conv = dt.Conversation(llm=llm, **sc.get("initial", {}))
    hard_fail = soft_warn = 0
    log = []
    for i, step in enumerate(sc["turns"], 1):
        t = conv.say(step["say"])
        say = step["say"] if len(step["say"]) < 70 else step["say"][:67] + "…"
        print(f"   turn {i} “{say}”\n      → tier={t.tier} goal={t.goal or t.path} phase={t.phase_before}→{t.phase_after} "
              f"llm_calls={t.llm_calls} {t.seconds}s")
        if verbose or "review" in sc:
            print("      reply: " + t.reply.replace("\n", "\n             "))
        elif t.reply:
            print("      reply: " + (t.reply[:160] + ("…" if len(t.reply) > 160 else "")).replace("\n", " "))
        rec = {"say": step["say"], "reply": t.reply, "tier": t.tier, "goal": t.goal, "phase": t.phase_after,
               "llm_calls": t.llm_calls, "checks": []}
        for e in t.errors:
            print(f"      ✗ no internal error   ({e})")
            hard_fail += 1; rec["checks"].append({"check": "no internal error", "ok": False, "level": "hard", "detail": e})
        for label, ok, detail in evaluate(t, step.get("expect", {})):
            print(f"      {'✓' if ok else '✗'} {label}" + ("" if ok else f"   ({detail})"))
            hard_fail += (not ok); rec["checks"].append({"check": label, "ok": ok, "level": "hard", "detail": detail})
        for label, ok, detail in evaluate(t, step.get("soft", {})):
            if not ok:
                print(f"      ⚠ soft: {label}   ({detail})")
            soft_warn += (not ok); rec["checks"].append({"check": label, "ok": ok, "level": "soft", "detail": detail})
        log.append(rec)
    return hard_fail, soft_warn, log


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", default=str(ROOT / "tests" / "llm_scenarios.json"))
    ap.add_argument("--offline", action="store_true", help="stand-in model, no API key / cost")
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    ap.add_argument("--only", help="run scenarios whose name contains this text")
    ap.add_argument("--repeat", type=int, default=1, help="run each scenario N times (the model is not deterministic)")
    ap.add_argument("--report", help="write transcripts and results to this JSON file")
    ap.add_argument("-v", "--verbose", action="store_true", help="print full replies")
    a = ap.parse_args()

    from api.agent import devtools as dt
    llm, desc = dt.bootstrap(dotenv=a.env_file, offline=a.offline, rag=not a.no_rag)
    spec = json.load(open(a.scenarios, encoding="utf-8"))
    chosen = [s for s in spec["scenarios"] if not a.only or a.only.lower() in s["name"].lower()]
    print(f"model: {desc}\nscenarios: {len(chosen)} from {a.scenarios}  (repeat x{a.repeat})\n")
    if not chosen:
        print("no scenario matches --only"); return 2

    results, any_hard = [], False
    for sc in chosen:
        review = "review" in sc
        print(f"{'🔎' if review else '▶'} {sc['name']}" + (f"\n   {sc['description']}" if sc.get("description") else ""))
        if review:
            print(f"   REVIEW: {sc['review']}")
        passes, runs, softs, logs = 0, 0, 0, []
        for r in range(a.repeat):
            if a.repeat > 1:
                print(f"   — run {r + 1}/{a.repeat}")
            h, s, log = run_scenario(sc, llm, dt, a.verbose)
            runs += 1; passes += (h == 0); softs += s; logs.append(log)
        status = "REVIEW" if review else ("PASS" if passes == runs else "FAIL")
        any_hard |= (status == "FAIL")
        print(f"   ⇒ {status}" + (f" ({passes}/{runs} runs passed)" if a.repeat > 1 and not review else "")
              + (f", {softs} soft warning(s)" if softs else "") + "\n")
        results.append({"name": sc["name"], "status": status, "passes": passes, "runs": runs, "soft_warnings": softs, "logs": logs})

    n_pass = sum(r["status"] == "PASS" for r in results); n_fail = sum(r["status"] == "FAIL" for r in results)
    n_rev = sum(r["status"] == "REVIEW" for r in results)
    print("─" * 70)
    print(f"{n_pass} passed, {n_fail} failed, {n_rev} for review   |   model calls made: {len(getattr(llm, 'calls', []))}")
    for r in results:
        if r["status"] == "FAIL":
            print(f"   FAILED: {r['name']} ({r['passes']}/{r['runs']})")
    if a.report:
        Path(a.report).write_text(json.dumps({"model": desc, "results": results}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"report written to {a.report}")
    return 1 if any_hard else 0


if __name__ == "__main__":
    sys.exit(main())
