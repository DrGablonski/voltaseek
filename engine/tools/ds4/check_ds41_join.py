"""python -I test_ds41_join.py <orig ds41_encoding.py> <new ds41_encoding.py> <docs> <code>: the same text and spans."""
import importlib.util, json, random, sys, time
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
A = load("ds_a", sys.argv[1]); B = load("ds_b", sys.argv[2])
docs = open(sys.argv[3], encoding="utf-8", errors="replace").read(); code = open(sys.argv[4], encoding="utf-8", errors="replace").read()
rnd = random.Random(3)
def blob(n):
    s = (docs + code)[rnd.randrange(0, len(docs) + len(code) - n):][:n]
    return s + ("</think>" if rnd.random() < 0.2 else "")
tools = [{"type": "function", "function": {"name": "bash", "description": "x", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]
m = [{"role": "system", "content": blob(20000)}, {"role": "user", "content": blob(500)}]
ta = tb = 0.0; checks = 0
for step in range(220):
    if rnd.random() < 0.6:
        m.append({"role": "assistant", "content": "", "reasoning_content": blob(150), "tool_calls": [{"id": "c%d" % step, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": blob(40)})}}]})
        m.append({"role": "tool", "tool_call_id": "c%d" % step, "content": blob(rnd.randrange(200, 5000))})
    else:
        m.append({"role": "assistant", "content": blob(300), "reasoning_content": blob(100)}); m.append({"role": "user", "content": blob(400)})
    if step % 20 == 19:
        for mode, eff in (("thinking", "high"), ("chat", None), ("thinking", None)):
            msgs = [dict(x) for x in m]
            if step % 40 == 39: msgs[0] = dict(msgs[0], tools=tools)
            t0 = time.perf_counter(); a = A.encode_messages(msgs, thinking_mode=mode, reasoning_effort=eff); t1 = time.perf_counter()
            b = B.encode_messages(msgs, thinking_mode=mode, reasoning_effort=eff); t2 = time.perf_counter()
            assert str(a) == str(b) and getattr(a, "special_spans", None) == getattr(b, "special_spans", None), ("differ", step, mode)
            ta += t1 - t0; tb += t2 - t1; checks += 1
print(f"{checks} renders equal (text and spans); last conversation {len(str(a))} chars; old {ta*1e3:.0f} ms, new {tb*1e3:.0f} ms in all")
