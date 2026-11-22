#!/usr/bin/env bash
# A4000 上跑 SmolVLA 物理仿真微调（phys_sort 数据集：100 集 / 19332 帧 / 192×192 第三人称）
# 环境变量：STEPS / BATCH / OUT / JOB / GPU / SAVE_FREQ
set -uo pipefail

ROOT=/home/ei/lerobot-act
V=$ROOT/.venv
export HF_HOME=/home/ei/.cache/huggingface
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${GPU:-1}

STEPS=${STEPS:-12000}
BATCH=${BATCH:-16}
JOB=${JOB:-physvla}
OUT=${OUT:-$ROOT/outputs/$JOB}
SAVE_FREQ=${SAVE_FREQ:-12000}

echo "===== $(date '+%F %T') 开始  steps=$STEPS batch=$BATCH gpu=$CUDA_VISIBLE_DEVICES out=$OUT ====="
$V/bin/lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=local/phys_sort \
  --dataset.root="$ROOT/datasets/phys_sort" \
  --dataset.video_backend=pyav \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.scheduler_decay_steps="$STEPS" \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --num_workers=4 \
  --save_freq="$SAVE_FREQ" \
  --output_dir="$OUT" \
  --policy.train_expert_only=true \
  --wandb.enable=false
echo "===== $(date '+%F %T') 结束 ====="
