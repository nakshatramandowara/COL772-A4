#!/usr/bin/env bash
set -euo pipefail

# --- Configuration ---
TEACHER="Qwen/Qwen2.5-7B-Instruct-AWQ"
OUT_DIR="runs"
# 4825,1902,1342,847,697
mkdir -p $OUT_DIR

export HF_TOKEN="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"
# echo "[1/3] Generating dataset..."
# python3 dataset_generation.py \
#     --teacher_model $TEACHER \
#     --num_samples 4825,1902,1342,847,697 \
#     --output_file $OUT_DIR/train.jsonl \
#     --val_output_file $OUT_DIR/val.jsonl \
#     --dataset_path data/dataset.jsonl\
#     --retry_n 3
# "meta-llama/Llama-3.2-1B-Instruct"
# --- Train & Evaluate Both Students ---
 for STUDENT in "Qwen/Qwen2.5-1.5B-Instruct"; do
    NAME=$(basename $STUDENT)
    STUDENT_OUT="$OUT_DIR/$NAME"
    if [ "$STUDENT" = "Qwen/Qwen2.5-1.5B-Instruct" ]; then
        LR="1e-4"
        bsz=3
        asteps=5
    else
        LR="2e-4"
        bsz=5
        asteps=3
    fi
    echo "[2/3] Training $NAME..."
    python3 train_distill.py \
        --teacher_model $TEACHER \
        --student_model $STUDENT \
        --train_data $OUT_DIR/train.jsonl \
        --output_dir $STUDENT_OUT \
        --val_batch_size 16 \
        --val_subsample 0\
        --batch_size $bsz \
        --lr $LR \
        --gradient_accumulation_steps $asteps \
        --epochs 2 \

    if [ -f "$OUT_DIR/val.jsonl" ]; then
        echo "[3/3] Evaluating $NAME..."
        python3 inference_eval.py \
            --base_model $STUDENT \
            --adapter_path $STUDENT_OUT \
            --test_data $OUT_DIR/val.jsonl \
            --output_predictions predictions_$NAME.jsonl \
            --report_file metrics_$NAME.txt \
            --max_test_rows 1000
            # --enforce_eager
    fi
done

echo "Pipeline complete."