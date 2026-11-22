#!/usr/bin/env bash
# A4000 上从 physvla/012000 续训，数据集换成"只含普通抓取策略"的干净子集
#   phys_sort_clean：68 集 / 13156 帧 / 192×192（剔除 32 集闭合补偿，消除双峰）
# 环境变量：STEPS / BATCH / OUT / JOB / GPU / SAVE_FREQ / WARM / DATASET / DSROOT
set -uo pipefail

ROOT=/home/ei/lerobot-act
V=$ROOT/.venv
export HF_HOME=/home/ei/.cache/huggingface
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${GPU:-1}

STEPS=${STEPS:-2500}
BATCH=${BATCH:-16}
JOB=${JOB:-physclean}
OUT=${OUT:-$ROOT/outputs/$JOB}
SAVE_FREQ=${SAVE_FREQ:-2500}
DATASET=${DATASET:-local/phys_sort_clean}
DSROOT=${DSROOT:-$ROOT/datasets/phys_sort_clean}
# 从上一轮 12000 步的检查点热启动（不是 --resume，避免沿用旧 optimizer/scheduler）
WARM=${WARM:-$ROOT/outputs/physvla/checkpoints/012000/pretrained_model}

echo "===== $(date '+%F %T') 开始  steps=$STEPS batch=$BATCH gpu=$CUDA_VISIBLE_DEVICES ====="
echo "  数据集 $DATASET @ $DSROOT"
echo "  热启动 $WARM"
ls -d "$WARM" >/dev/null || { echo "!! 热启动目录不存在"; exit 2; }

$V/bin/lerobot-train \
  --policy.path="$WARM" \
  --dataset.repo_id="$DATASET" \
  --dataset.root="$DSROOT" \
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
