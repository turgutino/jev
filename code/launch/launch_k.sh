#!/bin/bash
# Starts the "k" scheduler (queue_q4k.json) detached. Own children only; STOP file: sched/STOP_K.
cd /root/turgutino/jev || exit 2
export HF_HOME=/root/autodl-tmp/turgutino/jev/hf
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TMPDIR=/root/turgutino/jev/tmp
export XDG_CACHE_HOME=/root/turgutino/jev/cache
export TRITON_CACHE_DIR=/root/turgutino/jev/triton
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=16
export CUDA_VISIBLE_DEVICES=0
export MIN_FREE_HF_GB=1.0
export SCHED_TAG=k
export MAX_TOTAL_MIB=22500
export MAX_PARALLEL=1
if [ -e sched/K_LOG.txt ] || [ -e sched/state_k.json ]; then echo "k scheduler files already exist - not starting"; exit 3; fi
if pgrep -f "scheduler_max4.py|jf_q4b.py|jf_max.py" > /dev/null; then echo "another job/scheduler of ours is running - not starting"; exit 4; fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)
if [ "${used:-0}" -gt 1500 ]; then echo "GPU is in use by someone else (${used} MiB) - not starting"; exit 5; fi
echo "GPU free (${used} MiB); disk:"; df -h /root/autodl-tmp | tail -n 1
setsid nohup ./venv/bin/python scheduler_max4.py /root/turgutino/jev queue_q4k.json > sched/k.out 2>&1 < /dev/null &
sleep 12
echo "--- started"; ps -eo pid,etime,args | grep -E "scheduler_max4" | grep -v grep | cut -c1-120
echo "--- K_LOG"; tail -n 5 sched/K_LOG.txt 2>/dev/null | cut -c1-200
