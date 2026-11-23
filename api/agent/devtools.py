"""
Developer tooling for testing the LLM / agent part WITHOUT the web server, a database or a login.

Used by:  tests/test_agent_offline.py (scripted fake LLM, free, deterministic)
          tests/test_agent_live.py    (real LLM, opt-in)
          scripts/llm_chat.py         (talk to the agent in a terminal)
          scripts/llm_eval.py         (run scripted scenarios against the real or a fake LLM)

Nothing here is imported by the application itself.

The important piece is ``Conversation``: it feeds the agent exactly like ``POST /chat`` does (greeting fast-path, history
with "human"/"assistant" roles, phase/tier/features carried from one turn to the next) but keeps state in memory.
"""
from __future__ import annotations
import json
import sys
import time
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Union


# ══════════════════════════════════════════════════════════════════════════
# LLM stand-ins
# ══════════════════════════════════════════════════════════════════════════
def gather_reply(prose: str, tier: str = "LOW", found: Iterable[str] = (), dis_regions: Iterable[str] = (),
                 dit_episodes: int = 0, timeline: Iterable[dict] = ()) -> str:
    """A reply in the format the 'gathering' prompt asks the real model for: patient-facing prose, then a JSON block."""
    block = {"tier": tier, "found": list(found), "dis_regions": list(dis_regions),
             "dit_episodes": dit_episodes, "timeline": list(timeline)}
    return f"{prose}\n\n{json.dumps(block)}"


def mri_extraction_reply(**over) -> str:
    """A reply in the format api/agent/tools/mri_analyzer.py asks for when it reads a pasted radiology report."""
    base = dict(has_lesions=True, lesion_locations=["periventricular"], lesion_count="3", enhancing_lesions=False,
                t2_flair_abnormal=True, dis_met=False, dit_met=False, dis_regions=["cerebral"], tier="MODERATE",
                summary="A few periventricular T2/FLAIR lesions.")
    base.update(over)
    return json.dumps(base)


@dataclass
class _Reply:
    content: str


class ScriptedLLM:
    """Deterministic stand-in for the chat model. ``script`` items are consumed one per call:
         str                       -> returned as the reply
         Exception instance/class  -> raised (to test the retry / failure paths)
         callable(messages) -> str -> computed from the prompt
       When the script runs out, ``default`` is returned. Every call is recorded in ``calls``."""

    def __init__(self, script: Iterable[Union[str, Exception, type, Callable]] = (),
                 default: str = "Could you tell me a little more about that?"):
        self.script = list(script)
        self.default = default
        self.calls: list[dict] = []

    def invoke(self, messages):
        self.calls.append(describe_messages(messages))
        item = self.script.pop(0) if self.script else self.default
        if isinstance(item, type) and issubclass(item, BaseException):
            raise item("scripted failure")
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(messages)
        return _Reply(str(item))


class RecordingLLM:
    """Wraps a real model and records every prompt/reply (for the live tools)."""

    def __init__(self, inner):
        self.inner = inner
        self.calls: list[dict] = []

    def invoke(self, messages):
        rec = describe_messages(messages)
        t0 = time.time()
        out = self.inner.invoke(messages)
        rec["seconds"] = round(time.time() - t0, 2)
        rec["reply"] = out.content if hasattr(out, "content") else str(out)
        self.calls.append(rec)
        return out

    def __getattr__(self, name):                        # anything else the app asks of the model
        return getattr(self.inner, name)


def describe_messages(messages) -> dict:
    """Compact, test-friendly view of a LangChain message list."""
    out = {"n": len(messages), "system": "", "last_user": "", "roles": []}
    for m in messages:
        role = type(m).__name__.replace("Message", "").lower()
        out["roles"].append(role)
        if role == "system" and not out["system"]:
            out["system"] = str(m.content)
        if role == "human":
            out["last_user"] = str(m.content)
    return out


def use_llm(llm) -> Any:
    """Make the agent use ``llm``. Works whether or not the real api.agent.llm module was imported already
    (the real one builds API clients at import time, which offline tests must avoid)."""
    mod = sys.modules.get("api.agent.llm")
    if mod is None:
        mod = types.ModuleType("api.agent.llm")
        sys.modules["api.agent.llm"] = mod
        import api.agent as _pkg
        _pkg.llm = mod
    mod.llm = llm
    return llm


def disable_rag(text: str = "") -> None:
    """Skip the vector store (ChromaDB): retrieval returns ``text``."""
    import api.agent.tools.rag_tool as rt
    import api.agent.graph.node_rag as nr
    rt.fetch_rag_context = lambda q, *a, **k: text
    nr.fetch_rag_context = lambda q, *a, **k: text


# ══════════════════════════════════════════════════════════════════════════
# Conversation — one chat session, in memory
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class Turn:
    user: str
    reply: str
    path: str                       # "agent" | "greeting"
    goal: Optional[str]
    phase_before: str
    phase_after: str
    tier: str
    features: list
    dis_regions: list
    dit_episodes: int
    llm_calls: int
    seconds: float
    mri_results_ready: bool = False
    errors: list = field(default_factory=list)      # ERROR-level log lines emitted during the turn (graph/LLM failures)


@dataclass
class Conversation:
    session_id: str = "dev-session"
    phase: str = "gathering"
    tier: str = "LOW"
    features: list = field(default_factory=list)
    dis_regions: list = field(default_factory=list)
    dit_episodes: int = 0
    symptom_timeline: list = field(default_factory=list)
    history: list = field(default_factory=list)          # [{"role": "human"|"assistant", "content": str}]
    turns: list = field(default_factory=list)
    llm: Any = None                                      # ScriptedLLM / RecordingLLM, if you want call counts

    def say(self, message: str, nifti_paths: Optional[dict] = None) -> Turn:
        from loguru import logger
        errors: list = []
        sink_id = logger.add(lambda m: errors.append(m.record["message"][:300]), level="ERROR", format="{message}")
        try:
            return self._say(message, nifti_paths, errors)
        finally:
            logger.remove(sink_id)

    def _say(self, message, nifti_paths, errors):
        from api.agent.chat import chat as agent_chat
        from api.agent.greeting import is_greeting, greeting_response
        t0 = time.time()
        calls_before = len(getattr(self.llm, "calls", []) or [])
        phase_before = self.phase
        self.history.append({"role": "human", "content": message})

        has_history = any(m["role"] == "assistant" for m in self.history)
        has_ctx = bool(self.features)
        reply, path, goal, ready = None, "agent", None, False
        if not nifti_paths and is_greeting(message, has_history=has_history, has_clinical_context=has_ctx):
            fast = greeting_response(message.lower(), is_first_turn=not has_history,
                                     has_clinical_context=has_ctx, phase=self.phase)
            if fast:
                reply, path = fast, "greeting"
        if reply is None:
            r = agent_chat(session_id=self.session_id, user_message=message, history=list(self.history),
                           phase=self.phase, tier=self.tier, features=self.features, nifti_paths=nifti_paths,
                           dis_regions=self.dis_regions, dit_episodes=self.dit_episodes,
                           symptom_timeline=self.symptom_timeline)
            reply, goal, ready = r["prose"], r.get("goal"), bool(r.get("mri_results_ready"))
            self.phase, self.tier, self.features = r["next_phase"], r["tier"], r["features"]
            self.dis_regions, self.dit_episodes = r["dis_regions"], r["dit_episodes"]
            self.symptom_timeline = r["symptom_timeline"]
        self.history.append({"role": "assistant", "content": reply})
        turn = Turn(message, reply, path, goal, phase_before, self.phase, self.tier, list(self.features),
                    list(self.dis_regions), self.dit_episodes,
                    len(getattr(self.llm, "calls", []) or []) - calls_before, round(time.time() - t0, 2), ready,
                    list(errors))
        self.turns.append(turn)
        return turn

    def state(self) -> dict:
        return dict(phase=self.phase, tier=self.tier, features=self.features, dis_regions=self.dis_regions,
                    dit_episodes=self.dit_episodes, turns=len([m for m in self.history if m["role"] == "human"]))


# ══════════════════════════════════════════════════════════════════════════
# Command-line helpers (scripts/llm_chat.py, scripts/llm_eval.py)
# ══════════════════════════════════════════════════════════════════════════
class FnLLM(ScriptedLLM):
    """ScriptedLLM whose replies come from a function of the messages (still records calls)."""

    def __init__(self, fn: Callable):
        super().__init__()
        self.fn = fn

    def invoke(self, messages):
        self.calls.append(describe_messages(messages))
        return _Reply(str(self.fn(messages)))


def offline_llm() -> ScriptedLLM:
    """A trivial stand-in so the tools run with no API key: neutral prose in the format the prompts expect. All the
    deterministic layers (emergency regex, symptom DB floors, routing, MRI floors) still work for real."""
    def reply(messages):
        if any("neuroradiology AI" in str(m.content) for m in messages):
            return mri_extraction_reply(tier="HIGH", dis_met=True, enhancing_lesions=True,
                                        lesion_locations=["periventricular", "juxtacortical", "infratentorial"],
                                        dis_regions=["cerebral", "brainstem"], lesion_count="multiple")
        return gather_reply("(offline stand-in) Thanks for telling me. Could you tell me a bit more about that?", "LOW")
    return FnLLM(reply)


def load_dotenv_file(path: str = ".env") -> bool:
    """Minimal .env reader (KEY=VALUE, '#' comments, optional quotes). Real environment variables win."""
    import os
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return False
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, _, v = ln.partition("=")
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        os.environ.setdefault(k.strip().removeprefix("export "), v)
    return True


def bootstrap(dotenv: Optional[str] = ".env", offline: bool = False, rag: bool = True):
    """Prepare the environment, pick the LLM, return (llm, provider_description).
    Call before importing anything from the application's config."""
    import os
    import secrets
    if dotenv:
        load_dotenv_file(dotenv)
    if not os.environ.get("JWT_SECRET"):                                  # required by api.core, unused here
        os.environ["JWT_SECRET"] = secrets.token_urlsafe(48)
    if not os.environ.get("DATA_DIR"):
        os.environ["DATA_DIR"] = os.path.join(os.environ.get("TMPDIR", "/tmp"), "axoniq_devtools")
    if offline:
        llm = use_llm(offline_llm())
        desc = "OFFLINE stand-in (no model is called; deterministic layers are real)"
    else:
        from api.core import config as cfg
        if cfg.USE_CLAUDE:
            desc = f"Anthropic Claude ({cfg.ANTHROPIC_MODEL})"
        elif cfg.USE_HF:
            desc = f"HuggingFace ({cfg.HF_MODEL})"
        else:
            desc = f"Ollama ({cfg.OLLAMA_MODEL} @ {cfg.OLLAMA_BASE_URL}) — no ANTHROPIC_API_KEY / HF_TOKEN found"
        try:
            from api.agent.llm import llm as real                          # builds the real client
        except Exception as e:                                             # noqa: BLE001 — turn a traceback into advice
            raise SystemExit(
                f"\nCould not start the real model ({type(e).__name__}: {e}).\n"
                f"  * No key?   set ANTHROPIC_API_KEY (or HF_TOKEN) in your environment or in ./.env\n"
                f"  * No key but want to try the tool anyway?   add --offline  (a stand-in model; the safety/routing logic is real)\n"
                f"  * Missing packages?   pip install -r requirements.txt\n"
                f"  (provider detected: {desc})\n")
        llm = use_llm(RecordingLLM(real))
    if not rag:
        disable_rag()
    return llm, desc
