"""Analysis of the 4B bf16 / jevforge-default-prompt runs (queue j; <=20 options in training, scoring forced to 'cache').
Same helpers and definitions as analyze_4b_full.py; baseline = untrained 4B with the same prompt and mode.
Usage: python analyze_4b_default.py [ROOT] [OUT.md]     ROOT = folder that contains results/q4j (default: ../results/server_B)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_jevbench_run as A  # noqa: E402

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "server_B"
OUTF = sys.argv[2] if len(sys.argv) > 2 else None
rng = np.random.default_rng(0)
OUT = []


def say(s=""):
    OUT.append(s)
    print(s)


def paired(ca, cb, conf_a, conf_b, n_boot=4000):
    won, lost = int((~ca & cb).sum()), int((ca & ~cb).sum())
    idx = np.arange(len(ca))
    d_acc, d_ece = [], []
    for _ in range(n_boot):
        s = rng.choice(idx, len(idx))
        d_acc.append(cb[s].mean() - ca[s].mean())
        d_ece.append(A.ece(conf_b[s], cb[s].astype(float), 10) - A.ece(conf_a[s], ca[s].astype(float), 10))
    q = lambda d: tuple(np.percentile(d, [2.5, 97.5]))  # noqa: E731
    return {"won": won, "lost": lost, "p": A.sign_test(won, lost), "dacc": cb.mean() - ca.mean(), "dacc_ci": q(d_acc),
            "dece": A.ece(conf_b, cb.astype(float), 10) - A.ece(conf_a, ca.astype(float), 10), "dece_ci": q(d_ece)}


def verdict(ci):
    return "differs from 0" if (ci[0] > 0 or ci[1] < 0) else "CI contains 0"


# queue j (results/q4j) and the follow-up queue k (results/q4k); paths are relative to ROOT
JBN = {"base": "q4j/base/jevbench", "i100": "q4j/i100_eval/jevbench", "i300": "q4j/i300_eval/jevbench",
       "i100_s2": "q4k/i100_s2_eval/jevbench"}
B7N = {"base": "q4j/base/eval", "i100": "q4j/i100_eval/eval", "i300": "q4k/i300_b77/eval", "i100_s2": "q4k/i100_s2_eval/eval"}
JB = {k: A.load(ROOT / v / "results.jsonl") for k, v in JBN.items() if (ROOT / v / "summary.json").exists()}  # only complete runs
say("# 4B bf16, jevforge default prompt, <=20 options (computed from per-item files)\n")
say("Paper 4B: original 81.4 / ECE .057 / yes 36 / Banking77 69.0; Intent-100 77.5 / .092 / 55 / 74.6; Intent-1ep 74.9 / .134 / 49 / 76.7; Reason-9k 81.4 / .067 / 44 / 75.9.\n")
say("## JevBench-231\n")
say("| run | acc | ECE10 | harness acc | harness ECE | predicted yes (of 74; gold 35) | mean P(yes) | conf on wrong | wrong with conf>=.9 | predicted catch-all | mean catch-all mass |")
say("|---|---|---|---|---|---|---|---|---|---|---|")
for k, rows in JB.items():
    s = A.summarize(rows)
    sj = json.loads((ROOT / JBN[k] / "summary.json").read_text(encoding="utf-8"))
    he = sj["ece"]["ece"] if isinstance(sj["ece"], dict) else sj["ece"]
    say(f"| {k} | {s['acc']:.4f} | {s['ece10']:.4f} | {sj['accuracy']:.4f} | {he:.4f} | {s['yes_pred']} | {s['mean_p_yes']:.3f} | {s['conf_wrong']:.3f} | "
        f"{s['wrong_ge90']:.1%} | {s['pred_catchall']} | {s['mean_catchall_mass']:.3f} |")


def arr(rows):
    ids = sorted(rows)
    return ids, np.array([A.conf_and_correct(rows[i])[0] for i in ids], dtype=float), np.array([bool(rows[i]["correct"]) for i in ids])


say("\n## Paired tests on JevBench vs the same-prompt baseline (95% bootstrap CI, 4000 resamples)\n")
say("| run | won / lost | sign test p | acc diff [CI] | ECE diff [CI] | ECE verdict |")
say("|---|---|---|---|---|---|")
i0, cf0, cr0 = arr(JB["base"])
for k in JB:
    if k == "base":
        continue
    i1, cf1, cr1 = arr(JB[k])
    assert i0 == i1
    r = paired(cr0, cr1, cf0, cf1)
    say(f"| {k} | {r['won']} / {r['lost']} | {r['p']:.3f} | {r['dacc']:+.3f} [{r['dacc_ci'][0]:+.3f}, {r['dacc_ci'][1]:+.3f}] | "
        f"{r['dece']:+.3f} [{r['dece_ci'][0]:+.3f}, {r['dece_ci'][1]:+.3f}] | {verdict(r['dece_ci'])} |")

say("\n## Paired tests between tuned runs (JevBench)\n")
say("| A -> B | won / lost | sign test p | acc diff [CI] | ECE diff [CI] | ECE verdict |")
say("|---|---|---|---|---|---|")
for a, b in (("i100", "i100_s2"), ("i100", "i300")):
    if a in JB and b in JB:
        ia, ca_, ra = arr(JB[a])
        ib, cb_, rb = arr(JB[b])
        r = paired(ra, rb, ca_, cb_)
        say(f"| {a} -> {b} | {r['won']} / {r['lost']} | {r['p']:.3f} | {r['dacc']:+.3f} [{r['dacc_ci'][0]:+.3f}, {r['dacc_ci'][1]:+.3f}] | "
            f"{r['dece']:+.3f} [{r['dece_ci'][0]:+.3f}, {r['dece_ci'][1]:+.3f}] | {verdict(r['dece_ci'])} |")

B7 = {}
for k, v in B7N.items():
    p = ROOT / v / "banking77.jsonl"
    if (ROOT / v / "summary.json").exists() and p.exists():
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        pr = np.array([r["jev"] for r in rows], dtype=float)
        gold = np.array([r["gold"] for r in rows])
        B7[k] = {"conf": pr.max(1), "correct": pr.argmax(1) == gold, "gold": gold}
if "base" in B7:
    say("\n## Banking77 (1000 questions)\n")
    say("| run | acc | ECE10 | mean confidence | wrong with conf>=.9 | won / lost | sign p | acc diff [CI] | ECE diff [CI] |")
    say("|---|---|---|---|---|---|---|---|---|")
    b0 = B7["base"]
    for k, b in B7.items():
        wrong = ~b["correct"]
        row = f"| {k} | {b['correct'].mean():.4f} | {A.ece(b['conf'], b['correct'].astype(float), 10):.4f} | {b['conf'].mean():.3f} | {(b['conf'][wrong] >= .9).mean():.1%} |"
        if k == "base":
            say(row + " | | | | |")
            continue
        assert (b0["gold"] == b["gold"]).all()
        r = paired(b0["correct"], b["correct"], b0["conf"], b["conf"])
        say(row + f" {r['won']} / {r['lost']} | {r['p']:.4f} | {r['dacc']:+.3f} [{r['dacc_ci'][0]:+.3f}, {r['dacc_ci'][1]:+.3f}] | "
                  f"{r['dece']:+.3f} [{r['dece_ci'][0]:+.3f}, {r['dece_ci'][1]:+.3f}] |")

if OUTF:
    Path(OUTF).write_text("\n".join(OUT), encoding="utf-8")
    print(f"\n[written to {OUTF}]")
