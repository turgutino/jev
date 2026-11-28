"""queue_q4k.json: what still fits into the remaining time of the 4B bf16 / default-prompt series (see gen_queue_q4j.py):
  1. Banking77 of the Intent-300 adapter (results/q4j/i300, trained in queue j; that evaluation was cut off when we made room for the professor's job),
  2. Intent-100 with a second seed (20260923) + JevBench + Banking77, to show the seed-to-seed noise.
Reason-9k (about 2.5 h) and the other repeats do not fit and are NOT run. New output directories only (results/q4k/...), the cut-off partial file of queue j is not touched.
Same settings as queue j: bf16, jevforge default prompt, <=20 options per training question, scoring forced to 'cache'."""
import json

M4 = "Qwen/Qwen3.5-4B"
K = "results/q4k"
ENV = {"PROMPT_VARIANT": "default", "FORCE_MODE": "cache"}
jobs = []


def add(id, args, marker, env, requires=None):
    j = {"id": id, "runner": "jf_q4b.py", "args": args, "marker": marker, "need_mib": 9500, "env": env}
    if requires:
        j["requires"] = requires
    jobs.append(j)


def b77(id, adapter, out, label):
    add(id, ["eval", "--model", M4, "--adapter", adapter, "--label", label, "--tasks", "banking77", "--limit", "1000", "--readouts", "jev",
             "--out", f"{K}/{out}"], f"{K}/{out}/eval/summary.json", {**ENV, "CAP_GIB": 22}, f"{adapter}/adapter_model.safetensors")


b77("k1_i300_b77", "results/q4j/i300", "i300_b77", "4B bf16 intent-300 default-prompt")
add("k2_i100_s2_train", ["train", "--model", M4, "--mix", "intent", "--max-examples", "3000", "--batch-size", "30", "--seed", "20260923",
                        "--label", "4B bf16 intent-100 seed2 (opts<=20) default-prompt", "--out", f"{K}/i100_s2"],
    f"{K}/i100_s2/adapter_model.safetensors", {**ENV, "MAX_OPTS": 20, "CAP_GIB": 22})
add("k3_i100_s2_jevbench", ["jevbench", "--model", M4, "--adapter", f"{K}/i100_s2", "--label", "4B bf16 intent-100 seed2 default-prompt",
                           "--out", f"{K}/i100_s2_eval"], f"{K}/i100_s2_eval/jevbench/summary.json", {**ENV, "CAP_GIB": 22},
    f"{K}/i100_s2/adapter_model.safetensors")
b77("k4_i100_s2_b77", f"{K}/i100_s2", "i100_s2_eval", "4B bf16 intent-100 seed2 default-prompt")

json.dump(jobs, open("queue_q4k.json", "w", encoding="utf-8"), indent=1)
print(len(jobs), "jobs in queue_q4k.json")
for j in jobs:
    print(j["id"], j["env"].get("CAP_GIB"), j.get("requires", "-"))
