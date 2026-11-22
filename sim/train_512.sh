#!/usr/bin/env bash
# A4000：512×512 单策略数据集上继续微调（验证"分辨率是深度感知瓶颈"这一假设）
#   数据 phys_sort_512：68 集，全部来自"无补偿"单一抓取策略（单峰）
#   热启动：上一轮 physclean/002500（192 训得），因为视觉塔固定吃 512，输入形状一致
set -uo pipefail

ROOT=/home/ei/lerobot-act
V=$ROOT/.venv
export HF_HOME=/home/ei/.cache/huggingface
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${GPU:-1}

STEPS=${STEPS:-3000}
BATCH=${BATCH:-16}
JOB=${JOB:-phys512}
OUT=${OUT:-$ROOT/outputs/$JOB}
SAVE_FREQ=${SAVE_FREQ:-3000}
DATASET=${DATASET:-local/phys_sort_512}
DSROOT=${DSROOT:-$ROOT/datasets/phys_sort_512}
WARM=${WARM:-$ROOT/outputs/physclean/checkpoints/002500/pretrained_model}

echo "===== $(date '+%F %T') 开始  steps=$STEPS batch=$BATCH gpu=$CUDA_VISIBLE_DEVICES ====="
echo "  数据集 $DATASET @ $DSROOT"
echo "  热启动 $WARM"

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
