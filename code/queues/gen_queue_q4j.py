"""queue_q4j.json: the 4B experiments again in the setting that is closest to the paper:
  * bf16 base weights (no 4-bit),
  * jevforge's DEFAULT prompt (PROMPT_VARIANT=default) - with it the untrained 4B reproduces the paper's baseline (79.2 / ECE .035 vs paper 81.4 / .057),
    while all earlier 4B fine-tuning used the paper-literal prompt (paperA, baseline 72.7),
  * <=20 options per training question (the uncapped bf16 job runs out of memory on the 24 GB GPU, verified),
  * scoring mode forced to 'cache'.
Everything goes to NEW directories (results/q4j/...). One job at a time. Order = value first:
  baseline (default prompt, cache mode) -> Intent-100 -> Intent-300 -> Reason-9k -> second seeds of Intent-100 and Reason-9k.
Each training job is followed by JevBench and Banking77 (1000 questions). retry_args shortens --max-len if an OOM happens."""
import json

M4 = "Qwen/Qwen3.5-4B"
J = "results/q4j"
REASON = "clinc150,massive,bitext,reclor,logiqa2,cosmos_qa,piqa,anli,proofwriter"
ENV = {"PROMPT_VARIANT": "default", "FORCE_MODE": "cache"}
jobs = []


def add(id, args, marker, env, requires=None, retry=None):
    j = {"id": id, "runner": "jf_q4b.py", "args": args, "marker": marker, "need_mib": 9500, "env": env}
    if requires:
        j["requires"] = requires
    if retry:
        j["retry_args"] = retry
    jobs.append(j)


def train(id, mix_args, out, label, retry=None):
    add(id, ["train", "--model", M4, *mix_args, "--label", label, "--out", f"{J}/{out}"], f"{J}/{out}/adapter_model.safetensors",
        {**ENV, "MAX_OPTS": 20, "CAP_GIB": 22}, retry=retry)


def jevbench(id, adapter, out, label):
    ad = ["--adapter", f"{J}/{adapter}"] if adapter else []
    add(id, ["jevbench", "--model", M4, *ad, "--label", label, "--out", f"{J}/{out}"], f"{J}/{out}/jevbench/summary.json",
        {**ENV, "CAP_GIB": 22}, f"{J}/{adapter}/adapter_model.safetensors" if adapter else None)


def b77(id, adapter, out, label):
    ad = ["--adapter", f"{J}/{adapter}"] if adapter else []
    add(id, ["eval", "--model", M4, *ad, "--label", label, "--tasks", "banking77", "--limit", "1000", "--readouts", "jev",
             "--out", f"{J}/{out}"], f"{J}/{out}/eval/summary.json", {**ENV, "CAP_GIB": 22},
        f"{J}/{adapter}/adapter_model.safetensors" if adapter else None)


def block(tag, mix_args, label, retry=None):
    train(f"{tag}_train", mix_args, tag, f"4B bf16 {label} (opts<=20) default-prompt", retry)
    jevbench(f"{tag}_jevbench", tag, f"{tag}_eval", f"4B bf16 {label} default-prompt")
    b77(f"{tag}_b77", tag, f"{tag}_eval", f"4B bf16 {label} default-prompt")


# baseline in exactly the same mode (cache forced), default prompt
jevbench("f0_base_jevbench", None, "base", "4B bf16 base default-prompt (cache forced)")
b77("f0_base_b77", None, "base", "4B bf16 base default-prompt (cache forced)")

I100 = ["--mix", "intent", "--max-examples", "3000", "--batch-size", "30"]
I300 = ["--mix", "intent", "--max-examples", "9000", "--batch-size", "30"]
R9K = ["--mix", REASON, "--max-examples", "9000", "--max-len", "450"]
S2 = ["--seed", "20260923"]
block("i100", I100, "intent-100")
block("i300", I300, "intent-300")
block("r9k", R9K, "reason-9k", retry=["--max-len", "350"])
block("i100_s2", I100 + S2, "intent-100 seed2")
block("r9k_s2", R9K + S2, "reason-9k seed2", retry=["--max-len", "350"])

ids = [j["id"] for j in jobs]
assert len(ids) == len(set(ids))
json.dump(jobs, open("queue_q4j.json", "w", encoding="utf-8"), indent=1)
print(len(jobs), "jobs in queue_q4j.json")
for j in jobs:
    print(f"{j['id']:20s} cap={j['env']['CAP_GIB']} prompt={j['env']['PROMPT_VARIANT']} opts={j['env'].get('MAX_OPTS', '-')} "
          f"retry={j.get('retry_args', '-')} requires={j.get('requires', '-')}")
