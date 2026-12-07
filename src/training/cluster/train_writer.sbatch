#!/bin/bash
# Slurm job for the writer LoRA settings search. Submit from the project folder (the one holding data/ and src/):
#     sbatch src/training/cluster/train_writer.sbatch            # whole search (7 runs)
#     sbatch src/training/cluster/train_writer.sbatch --quick    # 2-minute check
# Check your cluster's documentation for the partition name and GPU request syntax, and edit the lines below.
#SBATCH --job-name=writer-lora
#SBATCH --partition=compsci-gpu      # Duke CS GPU partition
#SBATCH --gres=gpu:a6000:1           # one A6000 (48 GB); if the queue is long, use gpu:a5000:1 (24 GB)
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G                    # CPU memory: the 8 GB model passes through it while loading
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out        # the log, in the folder you submitted from

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv-cluster/bin/activate    # made once: python3 -m venv .venv-cluster, then pip install -r src/training/cluster/requirements.txt
nvidia-smi
python -u src/training/train_lora_cluster.py "$@"
