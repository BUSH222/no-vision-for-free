"""Stdlib-only tests for the no-vision-for-free plugin.

Run from anywhere:  python3 tests/test_plugin.py
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("no_vision_for_free", ROOT / "__init__.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class FakeCtx:
    def __init__(self):
        self.hooks, self.middleware, self.sections = {}, {}, {}

    def register_hook(self, name, cb):
        self.hooks[name] = cb

    def register_middleware(self, kind, cb):
        self.middleware[kind] = cb

    def register_system_prompt_section(self, sid, content, *, position="after_memory", max_chars=4000):
        self.sections[sid] = (content, position, max_chars)


ctx = FakeCtx()
mod.register(ctx)
assert set(ctx.hooks) == {"pre_llm_call", "pre_tool_call"}, ctx.hooks
assert "llm_request" in ctx.middleware
assert list(ctx.sections) == ["no-vision-for-free.rule"]
content, pos, maxc = ctx.sections["no-vision-for-free.rule"]
assert pos == "after_memory" and maxc == 2000

pre_llm = ctx.hooks["pre_llm_call"]
pre_tool = ctx.hooks["pre_tool_call"]
mw = ctx.middleware["llm_request"]

FREE = "deepseek/deepseek-v4.1-flash-1214-free"
PAID = "anthropic/claude-sonnet-4"

# --- model matching: "free" at the end, case-insensitive
for m in [FREE, "deepseek-v4.1-flash-1017-free", "qwen3-235b-a22b:free", "x-FREE", "free"]:
    assert mod.is_free_model(m), m
for m in [PAID, "openai/gpt-4o", "free-model", "freevision", "", None]:
    assert not mod.is_free_model(m), m

# --- prompt section: free only, bounded, instructs to ask the user
sec_free = content({"session_id": "s1", "model": FREE, "provider": "custom", "platform": "desktop"})
sec_paid = content({"session_id": "s2", "model": PAID})
assert sec_paid == "", repr(sec_paid)
assert 0 < len(sec_free) <= 2000, len(sec_free)
assert "vision_analyze" in sec_free and "ask the user" in sec_free.lower()

# --- free model: a normal turn blocks vision tools, other tools untouched
pre_llm(session_id="s1", model=FREE, user_message="Открой файл /tmp/photo.png и скажи размер", platform="desktop")
r = pre_tool(tool_name="vision_analyze", args={"image_url": "/tmp/photo.png"}, session_id="s1")
assert isinstance(r, dict) and r.get("action") == "block", r
assert pre_tool(tool_name="vision_analyze", args={}, session_id="s1")["action"] == "block"
assert pre_tool(tool_name="video_analyze", args={}, session_id="s1")["action"] == "block"
assert pre_tool(tool_name="terminal", args={"command": "ls"}, session_id="s1") is None
assert pre_tool(tool_name="read_file", args={"path": "/tmp/a.txt"}, session_id="s1") is None

# --- llm_request strips images for a free model, leaves text
req = {
    "model": FREE,
    "messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]},
        {"role": "tool", "tool_call_id": "t1", "content": [
            {"type": "text", "text": "result"},
            {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
        ]},
    ],
    "input": [
        {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]},
    ],
}
orig_texts = json.dumps(req)
res = mw(request=json.loads(orig_texts), model=FREE, session_id="s1")
assert isinstance(res, dict) and "request" in res, res
out = res["request"]
assert out["messages"][1]["content"][0] == {"type": "text", "text": "what is this?"}
assert out["messages"][1]["content"][1]["type"] == "text"
assert "image omitted" in out["messages"][1]["content"][1]["text"]
assert out["messages"][2]["content"][0] == {"type": "text", "text": "result"}
assert "image omitted" in out["messages"][2]["content"][1]["text"]
assert out["input"][0]["content"][0]["type"] == "text"
assert "image omitted" in out["input"][0]["content"][0]["text"]

# text-only request unchanged -> None
plain = {"model": FREE, "messages": [{"role": "user", "content": "hello"}]}
assert mw(request=plain, model=FREE, session_id="s1") is None

# --- paid model: nothing happens
pre_llm(session_id="s2", model=PAID, user_message="look at this screenshot")
assert pre_tool(tool_name="vision_analyze", args={}, session_id="s2") is None
req2 = json.loads(orig_texts)
assert mw(request=req2, model=PAID, session_id="s2") is None
assert any(p.get("type") == "image_url" for p in req2["messages"][1]["content"])

# --- explicit instruction lifts the block for that turn (EN / RU / variants)
for msg in [
    "Please use vision on /tmp/a.png",
    "look at this screenshot: /tmp/x.png",
    "Can you see this image? /tmp/x.png",
    "Describe the image at /tmp/x.png",
    "посмотри на картинку /tmp/a.png, что там?",
    "Проанализируй скриншот /tmp/x.png",
    "Используй vision для /tmp/x.png",
    "Что на этой картинке?",
    "vision_analyze /tmp/x.png",
]:
    assert mod.is_explicit_vision_request(msg), msg

# --- negations and ordinary messages do NOT lift the block
for msg in [
    "don't use vision for this one",
    "do not use vision, ask me instead",
    "не используй vision",
    "без vision, пожалуйста",
    "Yes, please do.",
    "Открой файл /tmp/photo.png и скажи размер",
    "Summarize /tmp/report.pdf",
    "Is the plugin enabled?",
    "",
]:
    assert not mod.is_explicit_vision_request(msg), msg

pre_llm(session_id="s1", model=FREE, user_message="Please use vision on /tmp/a.png")
assert pre_tool(tool_name="vision_analyze", args={}, session_id="s1") is None
assert mw(request=json.loads(orig_texts), model=FREE, session_id="s1") is None
# next normal turn blocks again
pre_llm(session_id="s1", model=FREE, user_message="thanks, now summarize /tmp/notes.md")
assert pre_tool(tool_name="vision_analyze", args={}, session_id="s1")["action"] == "block"
assert mw(request=json.loads(orig_texts), model=FREE, session_id="s1") is not None

# multi-part user_message (list) also detected
assert mod.is_explicit_vision_request([{"type": "text", "text": "look at this image"}])

print("ALL TESTS PASSED")
