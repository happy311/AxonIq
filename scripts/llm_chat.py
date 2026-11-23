#!/usr/bin/env python3
"""
Talk to AxonIQ's agent in your terminal — no web server, no login, no database.

    python scripts/llm_chat.py                 # real model (reads ANTHROPIC_API_KEY / HF_TOKEN from the environment or ./.env)
    python scripts/llm_chat.py --offline       # no API key: neutral stand-in model, but all safety/routing logic is real
    python scripts/llm_chat.py --no-rag        # skip the vector store (faster start)
    python scripts/llm_chat.py --phase mri_requested --tier HIGH     # start mid-conversation
    python scripts/llm_chat.py --say "I get electric shocks down my spine" --say "no, nothing else"   # non-interactive

After every reply a one-line panel shows what the app decided:
    goal      which branch the router chose (gathering / conclude_with_mri / request_mri / mri_received / emergency ...)
    phase     conversation phase before -> after
    tier      risk tier after the turn          features / dis  what was recorded
    llm       how many model calls this turn used (0 = answered in code), and how long it took

Commands:  /state  /prompt  /reset  /set phase|tier <value>  /save <file.json>  /help  /quit
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PHASES = ["gathering", "mri_requested", "mri_received", "concluded"]
TIERS = ["LOW", "WATCH", "MODERATE", "HIGH", "CRITICAL_EMERGENCY"]


def panel(t) -> str:
    feats = ", ".join(t.features) if t.features else "-"
    err = "".join(f"\n  ⚠ INTERNAL ERROR (the app would show a generic failure message): {e}" for e in t.errors)
    return err + ("\n" if err else "") + (f"  ┄ goal={t.goal or t.path} | phase {t.phase_before}→{t.phase_after} | tier={t.tier} | "
            f"features=[{feats}] | dis={t.dis_regions or '-'} dit={t.dit_episodes} | "
            f"llm_calls={t.llm_calls} | {t.seconds}s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="use a stand-in model (no API key / no cost)")
    ap.add_argument("--no-rag", action="store_true", help="skip ChromaDB retrieval")
    ap.add_argument("--env-file", default=str(ROOT / ".env"), help="read KEY=VALUE pairs from this file (default ./.env)")
    ap.add_argument("--phase", choices=PHASES, default="gathering")
    ap.add_argument("--tier", choices=TIERS, default="LOW")
    ap.add_argument("--say", action="append", default=[], metavar="MSG", help="send this message (repeatable) then exit")
    ap.add_argument("--show-prompts", action="store_true", help="print the full prompt sent to the model every turn")
    a = ap.parse_args()

    from api.agent import devtools as dt
    llm, desc = dt.bootstrap(dotenv=a.env_file, offline=a.offline, rag=not a.no_rag)
    print(f"model : {desc}\nstate : phase={a.phase} tier={a.tier}   (type /help)\n")

    def fresh():
        return dt.Conversation(llm=llm, phase=a.phase, tier=a.tier)
    conv = fresh()

    def send(msg: str):
        n0 = len(llm.calls)
        t = conv.say(msg)
        print(f"\nAxonIQ> {t.reply}\n{panel(t)}\n")
        if a.show_prompts:
            for c in llm.calls[n0:]:
                print("  ┌─ prompt sent to the model ─────────────────────────")
                print("  │ SYSTEM:", c["system"][:6000].replace("\n", "\n  │ "))
                print("  │ LAST USER:", c["last_user"][:1500])
                print("  └────────────────────────────────────────────────────\n")

    if a.say:
        for m in a.say:
            print(f"You> {m}")
            send(m)
        return 0

    while True:
        try:
            msg = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); return 0
        if not msg:
            continue
        if msg in ("/quit", "/exit", "/q"):
            return 0
        if msg == "/help":
            print(__doc__); continue
        if msg == "/state":
            print(json.dumps(conv.state(), indent=1, ensure_ascii=False)); continue
        if msg == "/reset":
            conv = fresh(); print("(new conversation)"); continue
        if msg == "/prompt":
            c = llm.calls[-1] if llm.calls else None
            print("(no model call yet)" if not c else f"SYSTEM:\n{c['system']}\n\nLAST USER:\n{c['last_user']}"); continue
        if msg.startswith("/set "):
            try:
                _, key, val = msg.split(maxsplit=2)
                assert (key, val) in [("phase", v) for v in PHASES] + [("tier", v) for v in TIERS]
                setattr(conv, key, val); print(f"{key} = {val}")
            except Exception:
                print(f"usage: /set phase <{'|'.join(PHASES)}>   or   /set tier <{'|'.join(TIERS)}>")
            continue
        if msg.startswith("/save"):
            path = msg.split(maxsplit=1)[1] if " " in msg else "llm_chat_transcript.json"
            Path(path).write_text(json.dumps({"state": conv.state(), "history": conv.history,
                                              "model_calls": llm.calls}, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"saved {path}"); continue
        send(msg)


if __name__ == "__main__":
    sys.exit(main())
