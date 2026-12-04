"""Probe a running llama-server with a fixed greedy prompt set; save tokens, top-10 probs and timings.

Usage: python kv_probe.py PORT LABEL OUT.json SOURCE_DIR
  SOURCE_DIR: any folder of .py files, used to build a ~40K-token long-context prompt (a 'needle' is
  planted in the middle). Use the same SOURCE_DIR for every config you compare.

Start the server with temperature-independent settings you want to test (e.g. -ctk q8_0 -ctv q4_0),
no speculative decoding, then run this once per config and compare with kv_compare.py.
"""
import glob, json, math, os, sys, urllib.request

port, label, out, source_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
BASE = f"http://127.0.0.1:{port}"
NEEDLE = "QX-7391-HELIOS"


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def build_long_context(target_tokens=40000):
    text = ""
    for f in sorted(glob.glob(os.path.join(source_dir, "**", "*.py"), recursive=True)):
        text += f"\n\n# ===== FILE: {os.path.basename(f)} =====\n" + open(f, encoding="utf-8", errors="replace").read()
        if len(text) > target_tokens * 5:
            break
    toks = post("/tokenize", {"content": text})["tokens"][:target_tokens]
    text = post("/detokenize", {"tokens": toks})["content"]
    mid = text.rfind("\n", 0, len(text) // 2)
    return text[:mid] + f"\n# NOTE: the maintenance unlock code for this project is {NEEDLE}.\n" + text[mid:]


PROMPTS = [
    ("reason", "Question: A train leaves at 9:40 and travels 237 km at an average of 79 km/h, then waits 25 minutes, "
               "then travels 96 km at 64 km/h. At what time does it arrive? Think step by step.\nAnswer:", 320),
    ("code", "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals, "
             "with a docstring and three doctest examples.\n\n```python\n", 400),
    ("facts", "List the planets of the solar system in order from the Sun, and for each give one distinctive fact.\n\n1.", 320),
]
LONG_PROMPTS = [
    ("long_needle", "\n\nQuestion: What is the maintenance unlock code mentioned in the code above? Answer with just the code.\nAnswer:", 40),
    ("long_code", "\n\nQuestion: Summarise in 5 bullet points what the code above does, naming the most important functions.\nAnswer:\n-", 300),
]


def run(name, prompt, n):
    d = post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0.0, "top_k": 1,
                             "n_probs": 10, "cache_prompt": False, "seed": 1})
    steps = []
    for item in d.get("completion_probabilities", []):
        tok = item.get("token", item.get("content", ""))
        if "top_logprobs" in item:
            top = {t["token"]: math.exp(t["logprob"]) for t in item["top_logprobs"]}
        else:
            top = {t.get("tok_str", t.get("token")): t["prob"] for t in item.get("probs", [])}
        steps.append({"tok": tok, "top": top})
    t = d.get("timings", {})
    print(f"  {label:6s} {name:12s} prompt {t.get('prompt_n', 0):6d} tok @ {t.get('prompt_per_second', 0):7.1f} t/s | "
          f"decode {t.get('predicted_n', 0):4d} tok @ {t.get('predicted_per_second', 0):5.1f} t/s", flush=True)
    return {"name": name, "text": d.get("content", ""), "steps": steps, "timings": t}


post("/completion", {"prompt": "Hello.", "n_predict": 8, "temperature": 0.0})  # warm-up
results = [run(n, p, k) for n, p, k in PROMPTS]
long_ctx = build_long_context()
results += [run(n, long_ctx + q, k) for n, q, k in LONG_PROMPTS]
json.dump({"label": label, "results": results}, open(out, "w", encoding="utf-8"), indent=1)
