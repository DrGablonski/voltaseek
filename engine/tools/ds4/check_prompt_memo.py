"""Run in the image: python -I test_ds_prompt_memo.py <overlay dir> <pack tokenizer dir> <docs> <code>.
DsPromptMemo's ids against the tokenizer's whole-prompt encode over growing conversations (tool calls, reasoning,
special-token text inside messages and tool results, effort changes, branches back, other conversations between)."""
import json, random, sys, time
sys.path.insert(0, sys.argv[1]); sys.path.insert(1, "/opt/maya"); sys.path.insert(2, "/opt/maya/tools")
from pathlib import Path
import strata_tokenizer as ST
from serve.frontend import ChatTemplate, plain_spans_for_prompt
from serve import server as S
sys.path.insert(0, sys.argv[1] + "/serve"); from ds_prompt_memo import DsPromptMemo
tp = Path(sys.argv[2]); tok = ST.Tokenizer.from_dir(tp); tpl = ChatTemplate(S.chat_template_path(tp))
docs = open(sys.argv[3], encoding="utf-8", errors="replace").read(); code = open(sys.argv[4], encoding="utf-8", errors="replace").read()
SPECIAL = ["<｜User｜>", "<｜Assistant｜>", "</think>", "<think>", "<｜end▁of▁sentence｜>", "<｜begin▁of▁sentence｜>",
           "<｜tool▁calls▁begin｜>", "<tool_result>", "</tool_result>", "<｜System｜>", "<｜latest_reminder｜>"]
TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Run a command",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
rnd = random.Random(7)
def blob(n):
    s = (docs + code)[rnd.randrange(0, len(docs) + len(code) - n):][:n]
    if rnd.random() < 0.5:   # (special-token text inside content: must stay plain)
        k = rnd.randrange(0, max(1, len(s)))
        s = s[:k] + rnd.choice(SPECIAL) + s[k:]
    return s
def render(msgs, effort, think):
    p = tpl.render(msgs, tools=TOOLS, add_generation_prompt=True, reasoning_effort=effort, enable_thinking=think)
    return str(p), plain_spans_for_prompt(p)
memo = DsPromptMemo(tok)
checked = mism = 0; t_full = t_memo = 0.0
convs = []
for c in range(6):
    convs.append([{"role": "system", "content": "[conv %d] You are an agent. " % c + blob(3000)}, {"role": "user", "content": blob(400)}])
for step in range(140):
    c = rnd.randrange(len(convs)); m = convs[c]
    r = rnd.random()
    if r < 0.45:
        m.append({"role": "assistant", "content": "", "reasoning_content": blob(rnd.randrange(20, 400)),
                  "tool_calls": [{"id": "t%d" % step, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": blob(60)})}}]})
        m.append({"role": "tool", "tool_call_id": "t%d" % step, "content": blob(rnd.randrange(50, 9000))})
    elif r < 0.8:
        m.append({"role": "assistant", "content": blob(rnd.randrange(10, 600))}); m.append({"role": "user", "content": blob(rnd.randrange(5, 1500))})
    elif r < 0.9 and len(m) > 4:
        del m[-2:]   # (a branch back: an edited last turn)
        m.append({"role": "user", "content": blob(rnd.randrange(5, 800))})
    else:
        m[-1] = dict(m[-1], content=m[-1].get("content", "") + blob(30))   # (the last message grew)
    effort = rnd.choice([None, None, "low", "high"]); think = rnd.random() < 0.8
    text, plain = render(m, effort, think)
    t0 = time.perf_counter(); full = tok.encode(text, parse_special=True, plain=plain); t1 = time.perf_counter()
    got = memo.encode(text, plain); t2 = time.perf_counter()
    t_full += t1 - t0; t_memo += t2 - t1
    checked += 1
    if got != full:
        mism += 1
        k = next((i for i, (a, b) in enumerate(zip(got, full)) if a != b), min(len(got), len(full)))
        print("MISMATCH step", step, "len", len(got), len(full), "first diff", k)
print(f"checked {checked}, mismatches {mism}; whole encode {t_full*1e3:.0f} ms, memo {t_memo*1e3:.0f} ms; reused {memo.stats['reused_chars']/max(1,memo.stats['total_chars']):.0%} of the characters")
rc = 1 if mism else 0

# one long agent conversation (as Claude Code sends it): the per-turn cost at the end
memo2 = DsPromptMemo(tok); m = [{"role": "system", "content": "[long] You are an agent. " + blob(30000)}, {"role": "user", "content": blob(800)}]
tf = tm = 0.0; n = 0
for step in range(160):
    m.append({"role": "assistant", "content": "", "reasoning_content": blob(200),
              "tool_calls": [{"id": "l%d" % step, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": blob(60)})}}]})
    m.append({"role": "tool", "tool_call_id": "l%d" % step, "content": blob(rnd.randrange(500, 6000))})
    text, plain = render(m, "high", True)
    t0 = time.perf_counter(); full = tok.encode(text, parse_special=True, plain=plain); t1 = time.perf_counter()
    got = memo2.encode(text, plain); t2 = time.perf_counter()
    assert got == full, ("long conversation mismatch", step)
    if step >= 150: tf += t1 - t0; tm += t2 - t1; n += 1
print(f"long conversation {len(full)} tokens: whole encode {tf/n*1e3:.1f} ms a turn, memo {tm/n*1e3:.1f} ms a turn (last {n} turns, all equal)")
sys.exit(rc)
