"""Decode speed with a long prompt already in context (run where aiohttp is available, e.g. inside the vLLM container).

  URL=http://localhost:8000/v1/chat/completions MODEL=qwen4 N=95000 python3 bench_longctx.py
"""
import asyncio, os, random, sys
import aiohttp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_openai as bench
async def main():
    n = int(os.environ.get("N", "100000"))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        msgs = [{"role": "user", "content": f"[{bench.rid()}] {bench.filler(n)}\n\nNow ignore the words above and write a detailed 400-word essay about lighthouses."}]
        r = await bench.chat(s, msgs, max_tokens=400)
        print(f"decode with {r['prompt']} tokens of context: {r['decode_tps']:.1f} t/s ({r['out']} tokens), ttft {r['ttft']:.1f}s")
asyncio.run(main())
