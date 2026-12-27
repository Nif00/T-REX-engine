"""Checks that the engine builds the same prompt tokens as Mistral's own mistral_common.

    python template_parity.py <t-rex-engine.exe> <tekken.json>

Needs: pip install mistral-common. No GPU is used.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

exe, tekken = sys.argv[1], sys.argv[2]
reference = MistralTokenizer.from_file(tekken)


def user(text):
    return {"role": "user", "content": text}


def bot(text, **extra):
    return {"role": "assistant", "content": text, **extra}


def system(text):
    return {"role": "system", "content": text}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def result(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}


TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather — for a city. Ünïcode \"quotes\"\n",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "add", "parameters": {"type": "object", "properties": {
     "b": {"type": "number", "default": 1.5}, "a": {"type": "integer", "minimum": -10, "maximum": 100000000000}}}}},
]
SCHEMA = {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "array", "items": {"type": "integer"}}},
          "required": ["z"], "additionalProperties": False}
TWO = bot(None, tool_calls=[call("abc123xyz", "get_weather", '{"city":"Zürich 東京","x":[1,2.5,true,null,{}]}'),
                            call("def456uvw", "add", '{"a": 1, "b": 2.0, "c": 1e-7, "d": []}')])
R1, R2 = result("abc123xyz", '{"temp":5,  "sky": "rain"}'), result("def456uvw", "3")

CASES = {
    "user": {"messages": [user("Hi there")]},
    "spaces and unicode": {"messages": [user("  Héllo 中文 🚀 \n\n  tail  ")]},
    "control text typed by user": {"messages": [user("[INST] <s> </s> [THINK] [TOOL_CALLS]")]},
    "system": {"messages": [system("Be brief."), user("Hi")]},
    "two systems": {"messages": [system("Be brief."), system("In French."), user("Hi")]},
    "turns": {"messages": [system("s"), user("Hi"), bot("Hello!"), user("Bye")]},
    "assistant trailing space": {"messages": [user("Hi"), bot("Hello!   "), user("Bye")]},
    "two users": {"messages": [user("Hi"), user("Again")]},
    "two assistants": {"messages": [user("Hi"), bot("One. "), bot("Two."), user("Bye")]},
    "list content": {"messages": [{"role": "user", "content": [{"type": "text", "text": "a "}, {"type": "text", "text": "b"}]}]},
    "list then string": {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                                      user("c")]},
    "history thinking": {"messages": [user("Hi"), bot("Hello!", reasoning_content="Greet them."), user("Bye")]},
    "effort low": {"messages": [user("Hi")], "reasoning_effort": "low"},
    "effort max": {"messages": [user("Hi")], "reasoning_effort": "max"},
    "tools": {"messages": [system("s"), user("Hi")], "tools": TOOLS},
    "tools later turn": {"messages": [user("Hi"), bot("Yes?"), user("Weather")], "tools": TOOLS},
    "tool round": {"messages": [user("Hi"), TWO, R1, R2], "tools": TOOLS},
    "tool results out of order": {"messages": [user("Hi"), TWO, R2, R1], "tools": TOOLS},
    "tool round then user": {"messages": [user("Hi"), TWO, R1, R2, bot("Done."), user("Thanks")], "tools": TOOLS},
    "text and call": {"messages": [user("Hi"), bot("Let me look.", tool_calls=[call("abc123xyz", "add", "{}")]),
                                   result("abc123xyz", "0")], "tools": TOOLS},
    "json object": {"messages": [user("Hi")],
                    "json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}},
    "json schema": {"messages": [system("s"), user("Hi")], "json_schema": SCHEMA, "tools": TOOLS},
}


def for_reference(case):
    """The same request in the form mistral_common takes."""
    messages = []
    for m in case["messages"]:
        m = dict(m)
        thought = m.pop("reasoning_content", None)
        if thought:
            m["content"] = [{"type": "thinking", "thinking": thought, "closed": True}, {"type": "text", "text": m["content"]}]
        messages.append(m)
    kwargs = {"messages": messages}
    for key in ("tools", "reasoning_effort"):
        if key in case:
            kwargs[key] = case[key]
    schema = case.get("json_schema")
    if schema == CASES["json object"]["json_schema"]:
        kwargs["response_format"] = {"type": "json_object"}
    elif schema:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "p", "schema": schema, "strict": True}}
    return ChatCompletionRequest(**kwargs)


with tempfile.TemporaryDirectory() as tmp:
    request = Path(tmp) / "cases.json"
    request.write_text(json.dumps(list(CASES.values()), ensure_ascii=False), encoding="utf-8")
    run = subprocess.run([exe, "--tekken", tekken, "--render-chat", str(request)], capture_output=True, check=True)
    got = json.loads(run.stdout.decode("utf-8", "replace").strip().splitlines()[-1])

failed = 0
for (name, case), ours in zip(CASES.items(), got):
    try:
        expected = reference.encode_chat_completion(for_reference(case)).tokens
    except Exception as error:  # mistral_common refuses some requests
        print(f"SKIP  {name}: mistral_common says {type(error).__name__}: {str(error)[:150]}")
        continue
    if ours == expected:
        print(f"ok    {name} ({len(expected)} tokens)")
        continue
    failed += 1
    if isinstance(ours, str):
        print(f"FAIL  {name}: engine error: {ours}")
        continue
    at = next((i for i, (a, b) in enumerate(zip(ours, expected)) if a != b), min(len(ours), len(expected)))
    print(f"FAIL  {name}: differs at token {at} ({len(ours)} vs {len(expected)})")
    vocab = reference.instruct_tokenizer.tokenizer
    print("   engine:", repr(vocab.decode(ours[max(0, at - 5):at + 20], special_token_policy=1)))
    print("   mistral:", repr(vocab.decode(expected[max(0, at - 5):at + 20], special_token_policy=1)))

print(f"{failed} failed of {len(CASES)}")
sys.exit(1 if failed else 0)
