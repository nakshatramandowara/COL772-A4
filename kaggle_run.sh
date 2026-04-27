#!/usr/bin/env bash
set -euo pipefail
# 4825,1902,1342,847,697
# --- Configuration ---
TEACHER="Qwen/Qwen2.5-7B-Instruct-AWQ"
OUT_DIR="runs"
mkdir -p $OUT_DIR
mkdir -p $OUT_DIR/logs

# --- Step 1: Generate dataset (uses GPU 0) ---
echo "[1/3] Generating dataset..."
CUDA_VISIBLE_DEVICES=0,1 python3 dataset_generation.py \
    --teacher_model $TEACHER \
    --num_samples 4825,1902,1342,847,697 \
    --output_file $OUT_DIR/train.jsonl \
    --val_output_file $OUT_DIR/val.jsonl \
    --dataset_path data/dataset.jsonl \
    --tensor_parallel_size 2 \

# # --- Step 2: Train both students in parallel, one per GPU ---
# echo "[2/3] Training both students in parallel..."

# # Qwen on GPU 0
# CUDA_VISIBLE_DEVICES=0 \
# PYTORCH_ALLOC_CONF=expandable_segments:True \
# TOKENIZERS_PARALLELISM=false \
# python3 -u train_distill.py \
#     --student_model "Qwen/Qwen2.5-1.5B-Instruct" \
#     --train_data $OUT_DIR/train.jsonl \
#     --output_dir $OUT_DIR/Qwen2.5-1.5B-Instruct \
#     --batch_size 2 \
#     --gradient_accumulation_steps 6 \
#     --epochs 2 \
#     --lr 1e-4 \
#     --warmup_ratio 0.03 \
#     --max_length 2048 \
#     --val_batch_size 20 \
#     --val_subsample 100 \
#     --val_max_new_tokens 1024 \
#     --evals_per_epoch 1 \
#     --logging_steps 10 \
#     --num_workers 2 \
#     --seed 42 \
#     > $OUT_DIR/logs/qwen.log 2>&1 &
# QWEN_PID=$!

# # Llama on GPU 1
# CUDA_VISIBLE_DEVICES=1 \
# PYTORCH_ALLOC_CONF=expandable_segments:True \
# TOKENIZERS_PARALLELISM=false \
# python3 -u train_distill.py \
#     --student_model "meta-llama/Llama-3.2-1B-Instruct" \
#     --train_data $OUT_DIR/train.jsonl \
#     --output_dir $OUT_DIR/Llama-3.2-1B-Instruct \
#     --batch_size 3 \
#     --gradient_accumulation_steps 4 \
#     --epochs 2 \
#     --lr 2e-4 \
#     --warmup_ratio 0.03 \
#     --max_length 2048 \
#     --val_batch_size 20 \
#     --val_subsample 100 \
#     --val_max_new_tokens 1024 \
#     --evals_per_epoch 1 \
#     --logging_steps 10 \
#     --num_workers 2 \
#     --seed 42 \
#     > $OUT_DIR/logs/llama.log 2>&1 &
# LLAMA_PID=$!

# echo "  Qwen  pid=$QWEN_PID (GPU 0, log: $OUT_DIR/logs/qwen.log)"
# echo "  Llama pid=$LLAMA_PID (GPU 1, log: $OUT_DIR/logs/llama.log)"
# echo "  Waiting for both to finish..."

# # Wait for both, capture exit codes individually
# wait $QWEN_PID && QWEN_RC=0 || QWEN_RC=$?
# wait $LLAMA_PID && LLAMA_RC=0 || LLAMA_RC=$?
# echo "  Qwen  exit: $QWEN_RC"
# echo "  Llama exit: $LLAMA_RC"

# if [ $QWEN_RC -ne 0 ] && [ $LLAMA_RC -ne 0 ]; then
#     echo "Both training jobs failed. Aborting."
#     exit 1
# fi

# # --- Step 3: Evaluate both, sequentially on GPU 0 ---
# echo "[3/3] Evaluating both students sequentially..."

# eval_student () {
#     local STUDENT=$1
#     local NAME=$2
#     local STUDENT_OUT=$3
#     if [ ! -d "$STUDENT_OUT" ]; then
#         echo "  Skipping $NAME (no adapter at $STUDENT_OUT)"
#         return
#     fi
#     echo "  Evaluating $NAME..."
#     CUDA_VISIBLE_DEVICES=0,1 \
#     PYTORCH_ALLOC_CONF=expandable_segments:True \
#     python3 inference_eval.py \
#         --base_model "$STUDENT" \
#         --adapter_path "$STUDENT_OUT" \
#         --test_data $OUT_DIR/val.jsonl \
#         --output_predictions predictions_$NAME.jsonl \
#         --report_file metrics_$NAME.txt \
#         --enforce_eager \
#         --gpu_memory_utilization 0.85\
#         --tensor_parallel_size 2 \
#         --max_test_rows 1000 
# }   

# if [ -f "$OUT_DIR/val.jsonl" ]; then
#     [ $QWEN_RC -eq 0 ]  && eval_student "Qwen/Qwen2.5-1.5B-Instruct"   "Qwen2.5-1.5B-Instruct"  "$OUT_DIR/Qwen2.5-1.5B-Instruct"
#     [ $LLAMA_RC -eq 0 ] && eval_student "meta-llama/Llama-3.2-1B-Instruct" "Llama-3.2-1B-Instruct" "$OUT_DIR/Llama-3.2-1B-Instruct"
# fi

# echo "Pipeline complete."