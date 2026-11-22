#!/usr/bin/env bash
# A4000 上跑 SmolVLA 仿真微调（vla_sim 数据集，100 集 / 36100 帧）
# 环境变量：STEPS / BATCH / OUT / JOB / GPU / SAVE_FREQ
set -uo pipefail

ROOT=/home/ei/lerobot-act
V=$ROOT/.venv
export HF_HOME=/home/ei/.cache/huggingface
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
# A4000 双卡：GPU0 常被队友占用，默认用 GPU1
export CUDA_VISIBLE_DEVICES=${GPU:-1}

STEPS=${STEPS:-8000}
BATCH=${BATCH:-16}
JOB=${JOB:-vlasim}
OUT=${OUT:-$ROOT/outputs/$JOB}
SAVE_FREQ=${SAVE_FREQ:-8000}

echo "===== $(date '+%F %T') 开始  steps=$STEPS batch=$BATCH gpu=$CUDA_VISIBLE_DEVICES out=$OUT ====="
$V/bin/lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=local/vla_sim \
  --dataset.root="$ROOT/datasets/vla_sim" \
  --dataset.video_backend=pyav \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.scheduler_decay_steps="$STEPS" \
  --rename_map='{"observation.images.front": "observation.images.camera1"}' \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --num_workers=4 \
  --save_freq="$SAVE_FREQ" \
  --output_dir="$OUT" \
  --policy.train_expert_only=true \
  --wandb.enable=false
echo "===== $(date '+%F %T') 结束 ====="
