#!/usr/bin/env bash
set -euo pipefail

# --- Configuration ---
TEACHER="Qwen/Qwen2.5-7B-Instruct-AWQ"
FINAL_DIR="./final_student"
mkdir -p "$FINAL_DIR/llama/model" "$FINAL_DIR/llama/adapter" "$FINAL_DIR/qwen/base" "$FINAL_DIR/qwen/adapter"
OUT_DIR="outputs"
# 4825,1902,1342,847,697
mkdir -p $OUT_DIR

export HF_TOKEN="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"
# echo "[1/3] Generating dataset..."
# python3 dataset_generation.py \
#     --teacher_model $TEACHER \
#     --num_samples 4800,1900,1400,840,700 \
#     --output_file $OUT_DIR/train.jsonl \
#     --val_output_file $OUT_DIR/val.jsonl \
#     --dataset_path data/dataset.jsonl\
#     --retry_n 3

# --- Train & Evaluate Both Students ---
 for STUDENT in "meta-llama/Llama-3.2-1B-Instruct"; do
    NAME=$(basename $STUDENT)
    if [ "$STUDENT" = "Qwen/Qwen2.5-1.5B-Instruct" ]; then
        LR="1e-4"
        bsz=2
        asteps=6
        STUDENT_OUT="$FINAL_DIR/qwen/adapter"
    else
        LR="2e-4"
        bsz=5
        asteps=3
        STUDENT_OUT="model_adapters/distilled_llama1b"
    fi
    # echo "[2/3] Training $NAME..."
    # python3 train_distill.py \
    #     --teacher_model $TEACHER \
    #     --student_model $STUDENT \
    #     --train_data $OUT_DIR/train.jsonl \
    #     --output_dir $STUDENT_OUT \
    #     --val_batch_size 16 \
    #     --batch_size $bsz \
    #     --lr $LR \
    #     --gradient_accumulation_steps $asteps \
    #     --epochs 2 \

    
    echo "[3/3] Evaluating $NAME..."
    python3 inference_eval.py \
        --base_model $STUDENT \
        --adapter_path $STUDENT_OUT \
        --test_data data/dataset.jsonl \
        --output_predictions $OUT_DIR/predictions_$NAME.jsonl \
        --report_file $OUT_DIR/metrics_$NAME.txt \
        --max_test_rows 100 \
        --enforce_eager
  
done
#disable enforce_eager for final evaluation on the entire test set 
echo "Pipeline complete."