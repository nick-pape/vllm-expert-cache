"""Small OpenAI-API benchmark for the Qwen4 runs (run inside the vLLM container: has aiohttp).

  python3 bench.py decode   -> 1/2/4 concurrent streams, prose + code, 512-token cap, thinking off
  python3 bench.py prefill  -> TTFT on random-text prompts (default 2k, 8k, 28k tokens)
  python3 bench.py quality  -> arithmetic, tool call, one thinking-mode question
Every prompt starts with a random run id so the prefix cache can't help.
"""
import asyncio
import json
import os
import random
import string
import sys
import time

import aiohttp

URL = os.environ.get("URL", "http://localhost:8000/v1/chat/completions")
MODEL = os.environ.get("MODEL", "qwen4")
OUT = int(os.environ.get("OUT", "512"))

PROSE = ["Write a detailed, multi-section essay on the history of the printing press and its effect on "
         "European science, religion and politics.",
         "Explain, in depth and with examples, how a city water treatment plant works from intake to tap.",
         "Write a long short story about a lighthouse keeper who discovers a message in a bottle.",
         "Describe the causes, major battles and consequences of the Hundred Years' War in detail."]
CODE = ["Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, "
        "type hints, docstrings and a full pytest test suite.",
        "Write a TypeScript Express server with CRUD endpoints for a todo app, input validation, "
        "error handling middleware and unit tests.",
        "Implement Dijkstra, A* and Bellman-Ford in Python with a shared graph class, docstrings and tests.",
        "Write a Rust command-line tool that recursively finds duplicate files by hash, with clap args "
        "and error handling."]


def rid():
    return "run-" + "".join(random.choices(string.ascii_lowercase + string.digits, k=12))


async def chat(session, messages, max_tokens=OUT, think=False, **extra):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0.7, "top_p": 0.8,
            "chat_template_kwargs": {"enable_thinking": think}, **extra}
    t0 = time.perf_counter()
    first = None
    usage = None
    text, reasoning, tools = [], [], []
    async with session.post(URL, json=body) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:500]}")
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                if (piece or d.get("tool_calls")) and first is None:
                    first = time.perf_counter()
                if d.get("content"):
                    text.append(d["content"])
                if d.get("reasoning_content") or d.get("reasoning"):
                    reasoning.append(d.get("reasoning_content") or d.get("reasoning"))
                if d.get("tool_calls"):
                    tools.extend(d["tool_calls"])
    t1 = time.perf_counter()
    n = usage["completion_tokens"] if usage else 0
    return {"ttft": (first or t1) - t0, "total": t1 - t0, "out": n,
            "prompt": usage["prompt_tokens"] if usage else 0,
            "decode_tps": (n - 1) / (t1 - first) if first and n > 1 and t1 > first else 0.0,
            "text": "".join(text), "reasoning": "".join(reasoning), "tools": tools}


async def decode():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        await chat(s, [{"role": "user", "content": "Say hi."}], max_tokens=16)  # warm
        for kind, prompts in (("prose", PROSE), ("code", CODE)):
            for conc in (1, 2, 4):
                reps = 3 if conc == 1 else 1
                for _ in range(reps):
                    msgs = [[{"role": "user", "content": f"[{rid()}] {prompts[i % len(prompts)]}"}]
                            for i in range(conc)]
                    t0 = time.perf_counter()
                    res = await asyncio.gather(*(chat(s, m) for m in msgs))
                    wall = time.perf_counter() - t0
                    tot = sum(r["out"] for r in res)
                    per = [round(r["decode_tps"], 1) for r in res]
                    print(f"{kind:5} conc={conc}  per-stream t/s={per}  total={tot / wall:.1f} t/s "
                          f"(tokens={tot}, wall={wall:.1f}s, ttft={max(r['ttft'] for r in res):.2f}s)",
                          flush=True)


def filler(n_tokens):
    words = ["alpha", "river", "stone", "copper", "window", "garden", "signal", "harbor", "ember",
             "lattice", "orbit", "meadow", "quartz", "violet", "thunder", "canvas"]
    return " ".join(random.choice(words) for _ in range(n_tokens))


async def prefill():
    sizes = [int(x) for x in os.environ.get("SIZES", "2000,8000,28000").split(",")]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for n in sizes:
            for rep in range(int(os.environ.get("REPS", "2"))):
                msgs = [{"role": "user", "content": f"[{rid()}] {filler(n)}\n\nHow many times does the word "
                                                    f"'river' appear above? Answer with a number only."}]
                r = await chat(s, msgs, max_tokens=1)
                print(f"prefill ~{n:>6} words: prompt={r['prompt']:>7} tok  ttft={r['ttft']:.2f}s  "
                      f"=> {r['prompt'] / r['ttft']:.0f} t/s", flush=True)


async def quality():
    tool = {"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"]}}}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        r = await chat(s, [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}], 32)
        print("17*23 ->", repr(r["text"].strip()))
        r = await chat(s, [{"role": "user", "content": "What's the weather in Tokyo in celsius?"}], 256,
                       tools=[tool], tool_choice="auto")
        print("tool  ->", json.dumps(r["tools"])[:300] or repr(r["text"][:200]))
        q = ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
             "How much does the ball cost? Then: how many r's are in 'strawberry'?")
        r = await chat(s, [{"role": "user", "content": q}], 4096, think=True)
        print(f"think -> {r['out']} tokens ({len(r['reasoning'])} chars reasoning), "
              f"{r['decode_tps']:.1f} t/s; answer: {r['text'].strip()[:300]!r}")


if __name__ == "__main__":
    asyncio.run({"decode": decode, "prefill": prefill, "quality": quality}[sys.argv[1]]())
