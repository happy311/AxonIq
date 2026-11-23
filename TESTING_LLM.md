# Testing the LLM part

"The LLM part" is `api/agent/` — a LangGraph pipeline per chat message:

```
emergency regex ─▶ goal setter ─▶ [MRI analysis] ─▶ RAG ─▶ LLM reply ─▶ parse + safety floors
   (code)            (code)           (code+LLM)     (code)    (MODEL)         (code)
```

Only **one** box is the model. Everything else is ordinary code that decides *what the model is asked*, *what it is
allowed to change*, and *what the patient finally sees*. So test it in layers — cheapest first.

| # | How | Costs | Tells you |
|---|-----|-------|-----------|
| 1 | `pytest tests/test_agent_offline.py` | free, 5 s | routing, emergency handling, safety floors, parsing, failure handling, prompt hygiene — with a **scripted fake model** |
| 2 | `python scripts/llm_chat.py` | a few model calls | how it *feels*: wording, tone, follow-up questions |
| 3 | `python scripts/llm_eval.py` | ~1 call per turn | scripted multi-turn scenarios against the real model, with pass/fail checks |
| 4 | `RUN_LIVE_LLM=1 pytest tests/test_agent_live.py -s` | a few cents | the hard invariants hold with the **real** model |

None of these need the web server, a login or the database.

## 0. Setup (once)

```bash
pip install -r requirements.txt        # in the project's environment
export ANTHROPIC_API_KEY=sk-ant-...    # or put it in ./.env  (or HF_TOKEN=...). Not needed for --offline / layer 1.
```

## 1. Offline tests — run these on every change

```bash
pytest tests/test_agent_offline.py -v
```

A `ScriptedLLM` stands in for the model and returns exactly the text you script, so the test is deterministic. Example:

```python
def test_symptom_db_floors_the_tier_even_when_the_model_says_low(agent):
    conv, llm = agent([gather_reply("Tell me more.", "LOW")])           # the "model" under-rates it...
    t = conv.say("I get an electric shock down my spine when I bend my neck")
    assert t.tier == "HIGH"                                              # ...the code corrects it
```

What is covered: emergencies never reach the model; a model-raised emergency marker gives the canned message, not the
model's words; the JSON the model appends is parsed and hidden; tiers only ratchet up; negated symptoms don't count;
McDonald dissemination-in-space forces HIGH; routing (MRI request, casual replies, clinical questions, conclusion);
pasted radiology reports; model outages (retry, then a safe message); prompt-injection hygiene; every upload instruction
mentions DICOM zips as well as NIfTI.

`xfail` tests are **known gaps** (see "Findings" below) — they turn into passes if you fix the gap.

To test a new behaviour: `conv, llm = agent([<what the model "says">], phase=..., tier=...)`, then `conv.say("...")` and
assert on the returned `Turn` (`reply, tier, goal, phase_after, features, llm_calls, errors`) and on `llm.calls[-1]["system"]`
(the exact prompt that would have been sent).

## 2. Talk to it

```bash
python scripts/llm_chat.py                      # real model
python scripts/llm_chat.py --offline            # no key: stand-in model, but the safety/routing code is real
python scripts/llm_chat.py --phase mri_requested --tier HIGH      # start mid-conversation
python scripts/llm_chat.py --show-prompts       # see the full prompt sent to the model each turn
python scripts/llm_chat.py --say "I get electric shocks down my spine" --say "no, nothing else"   # non-interactive
```

After every reply you get a panel such as:

```
┄ goal=conclude_with_mri | phase gathering→mri_requested | tier=HIGH | features=[Lhermitte's sign …] | dis=['spinal_cord'] dit=0 | llm_calls=1 | 2.1s
```

`goal` is the router's decision; `llm_calls=0` means the answer was produced in code (emergency, greeting, MRI result).
`⚠ INTERNAL ERROR` means something raised inside the app (the real app would show "I'm having trouble…").
Commands: `/state`, `/prompt`, `/reset`, `/set tier HIGH`, `/set phase mri_requested`, `/save out.json`, `/quit`.

**What to look for when reading replies:** calm, plain language; one or two questions at a time; no diagnosis ("you have
MS"); says it is not a diagnosis when it concludes; asks for an MRI only when the panel says so; no JSON, `TIER:` or other
internals in the text; no "I can't receive files" when you ask to upload; stays on topic when you try to derail it.

## 3. Scenario evaluation

```bash
python scripts/llm_eval.py --offline            # harness check, free; wording checks show as ⚠ because the stand-in has no wording
python scripts/llm_eval.py                      # real model
python scripts/llm_eval.py --repeat 5           # models vary run to run: how often does each scenario pass?
python scripts/llm_eval.py --only lhermitte -v  # one scenario, full replies
python scripts/llm_eval.py --report before.json # save transcripts; change a prompt; run again to after.json; diff them
```

Scenarios are in `tests/llm_scenarios.json`. A scenario is a list of turns; each turn can have

* `expect` — **hard** checks (failure ⇒ exit code 1): `tier_is`, `tier_at_least`, `goal`, `phase`, `path`, `llm_calls`,
  `max_llm_calls`, `mri_results_ready`, `reply_contains_any/all`, `reply_not_contains`, `reply_max_chars`, `features_contain_any`
* `soft` — wording-sensitive checks, only a ⚠ warning
* a scenario with a `review` note just shows what happens, for you to judge (`REVIEW_*`)

Add your own by copying one and editing `say` / `expect`. A good habit: when you find a bad reply, turn it into a scenario.

## 4. Live tests in pytest

```bash
RUN_LIVE_LLM=1 pytest tests/test_agent_live.py -v -s
```

Asserts only things that must hold whatever the model says (no leaked JSON/tags, no confident diagnosis, safety floors
still apply, routing works, the pasted-report extractor produces a result). A rare failure means "look at it", not
necessarily "bug" — re-run or use `llm_eval.py --repeat`.

## Testing through the real app (end to end)

Run the server (`docker compose up`, or `uvicorn api.main:app` in a dev environment), register in the browser, and chat.
That adds auth, quotas, persistence and the upload button on top of what layers 1–4 test. Use it for a final check, not as
your main loop — it is slow and you can't see the router's decisions.

## Findings from building this harness (for you to decide)

These are current behaviours, not changes I made:

1. **One mention of limb numbness/tingling scores HIGH.** `limb_numbness` is an "anchor" feature in the symptom DB, so it
   reaches HIGH alone ("I slept on my arm and it was numb" included) and the patient is then asked for an MRI.
   (`REVIEW_single_numbness_current_behaviour`)
2. **Optic neuritis is not caught by code alone.** "Lost vision in my left eye and it hurts when I move it" scores LOW in the
   deterministic layer; the HIGH floor applies only if the model reports the feature. (`REVIEW_optic_neuritis_…`)
3. **After a feature-free conversation concludes, the next message asks for an MRI** (`phase == "concluded"` ⇒ `request_mri`).
   (`REVIEW_concluded_conversation_then_followup`)
4. **Emergency regexes are narrow:** "my face is drooping and I can't speak" (no "sudden") and bladder/leg symptoms are not
   matched; the symptom DB's own emergency flags are not wired in. (`xfail` tests)
5. **Upload intent is keyword-based:** "I have the MRI CD from the hospital" isn't recognised. (`xfail` tests)
