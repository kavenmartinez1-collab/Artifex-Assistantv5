"""Compare two kv_probe.py outputs (A = reference q8/q8, B = q8/q4).
Usage: python kv_compare.py A.json B.json
"""
import json, math, sys

A = json.load(open(sys.argv[1], encoding="utf-8"))
B = json.load(open(sys.argv[2], encoding="utf-8"))
print(f"\nQUALITY ({B['label']} vs reference {A['label']}, greedy)")
print(f"{'prompt':12s} {'same tokens':>14s} {'mean KL':>9s} {'chosen-token prob A->B':>24s}")
for ra, rb in zip(A["results"], B["results"]):
    sa, sb = ra["steps"], rb["steps"]
    n = min(len(sa), len(sb))
    div = next((i for i in range(n) if sa[i]["tok"] != sb[i]["tok"]), n)
    kls, pa_l, pb_l = [], [], []
    for i in range(div):  # identical context up to the first divergence
        pa, pb = sa[i]["top"], sb[i]["top"]
        kls.append(sum(p * math.log(p / max(pb.get(t, 1e-6), 1e-6)) for t, p in pa.items() if p > 0))
        tok = sa[i]["tok"]
        pa_l.append(pa.get(tok, 0)); pb_l.append(pb.get(tok, 0))
    kl = sum(kls) / len(kls) if kls else float("nan")
    same = f"{div}/{n}" + (" (all)" if div == n else "")
    cp = f"{sum(pa_l)/max(len(pa_l),1):.3f} -> {sum(pb_l)/max(len(pb_l),1):.3f}"
    print(f"{ra['name']:12s} {same:>14s} {kl:9.5f} {cp:>24s}")
for ra, rb in zip(A["results"], B["results"]):
    if ra["name"] == "long_needle":
        print(f"\nneedle answer  {A['label']}: {ra['text'].strip()[:60]!r}\n               {B['label']}: {rb['text'].strip()[:60]!r}")

print(f"\nSPEED")
print(f"{'prompt':12s} {A['label']+' prompt/decode':>24s} {B['label']+' prompt/decode':>24s}")
for ra, rb in zip(A["results"], B["results"]):
    ta, tb = ra["timings"], rb["timings"]
    fa = f"{ta.get('prompt_per_second',0):7.0f} / {ta.get('predicted_per_second',0):5.1f}"
    fb = f"{tb.get('prompt_per_second',0):7.0f} / {tb.get('predicted_per_second',0):5.1f}"
    print(f"{ra['name']:12s} {fa:>24s} {fb:>24s}")
