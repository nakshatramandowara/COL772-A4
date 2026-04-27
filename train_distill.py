from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import bitsandbytes as bnb
from dataset_generation import format_teacher_prompt, _build_instruction
from utils import ANSWER_RE, read_jsonl, setup_logger, LANGUAGES, normalize_language


LOGGER = logging.getLogger(__name__)

# Set in main() before any function that defaults from it is called.
args: argparse.Namespace | None = None

LORA_CONFIG = {
    "r": 32,
    "alpha": 32,
    "dropout": 0.0,
    "target_modules": "q_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    "last_n_layers": 0,
}

def _terminator_for(tokenizer) -> str:
    eos = tokenizer.eos_token or ""
    if "im_end" in eos:
        return "<|im_end|>\n"
    if "eot_id" in eos:
        return "<|eot_id|>"
    raise ValueError(f"Unknown tokenizer family; eos={eos!r}")

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA SFT distillation")
    parser.add_argument("--student_model", required=True)
    parser.add_argument("--teacher_model", required=False)
    parser.add_argument("--train_data", default="train.jsonl")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--val_batch_size", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--prompt_template", default="4", choices=["1", "2", "3", "4"])
    parser.add_argument("--val_subsample", type=int, default=300)
    parser.add_argument("--val_max_new_tokens", type=int, default=1536)
    parser.add_argument("--evals_per_epoch", type=int, default=1)
    parser.add_argument("--eval_at_start", action="store_false",default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    return parser.parse_args()


@dataclass
class TokenizedExample:
    input_ids: list[int]
    labels: list[int]
    language: str


class DistillDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=None, prompt_template=None):
        max_length = max_length if max_length is not None else args.max_length
        prompt_template = prompt_template if prompt_template is not None else args.prompt_template

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples: list[TokenizedExample] = []

        terminator = _terminator_for(tokenizer)
        n_overlong = 0
        for row in rows:
            teacher_gen = row["teacher_generation"]
            assert teacher_gen, f"Empty teacher_generation in row: {row}"

            lang = normalize_language(row.get("language", ""))
            prompt_messages = format_teacher_prompt(instruction=row["question"], language=lang, subject=row.get("subject", "") or "", template_name=prompt_template)
            prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
            assistant_text = teacher_gen + terminator

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
            assistant_ids = tokenizer(assistant_text, add_special_tokens=False).input_ids
            full_ids = prompt_ids + assistant_ids

            if len(full_ids) > max_length:
                n_overlong += 1
                continue

            labels = [-100] * len(prompt_ids) + list(assistant_ids)
            self.examples.append(TokenizedExample(input_ids=full_ids, labels=labels, language=lang))
        if self.examples:
            ex = self.examples[0]
            n_supervised = sum(1 for l in ex.labels if l != -100)
            n_masked = sum(1 for l in ex.labels if l == -100)
            preview = tokenizer.decode([t for t, l in zip(ex.input_ids, ex.labels) if l != -100])[:200]
            LOGGER.info("Sanity: example 0 has %d masked, %d supervised tokens", n_masked, n_supervised)
            LOGGER.info("Sanity: supervised text starts with: %r", preview)
        LOGGER.info("Built dataset: kept=%d, dropped_overlong=%d (max_length=%d)", len(self.examples), n_overlong, max_length)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        return {"input_ids": ex.input_ids, "labels": ex.labels}


def make_collator(pad_token_id: int):
    def collate(batch: list[dict]) -> dict:
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids, attention_mask, labels = [], [], []
        for b in batch:
            pad_n = max_len - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append([1] * len(b["input_ids"]) + [0] * pad_n)
            labels.append(b["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


def build_lora_target_modules(model, base_module_names, last_n_layers):
    if not last_n_layers or last_n_layers <= 0:
        return base_module_names

    layers = None
    layers_path = None
    for attr_path in ("model.layers", "transformer.h", "model.model.layers"):
        obj = model
        try:
            for attr in attr_path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, (list, torch.nn.ModuleList)):
            layers = obj
            layers_path = attr_path
            break

    assert layers is not None, "Could not locate transformer layer list on this model (tried model.layers, transformer.h, model.model.layers)."

    n_total = len(layers)
    start_idx = max(0, n_total - last_n_layers)
    LOGGER.info("LoRA restricted to layers [%d, %d) of %d total", start_idx, n_total, n_total)

    paths: list[str] = []
    attn_modules = {"q_proj", "k_proj", "v_proj", "o_proj"}
    for i in range(start_idx, n_total):
        for mod_name in base_module_names:
            sub = "self_attn" if mod_name in attn_modules else "mlp"
            paths.append(f"{layers_path}.{i}.{sub}.{mod_name}")
    return paths


def stratified_val_subsample(val_rows, target=None, rng=None):
    target = target if target is not None else args.val_subsample
    if rng is None:
        rng = random.Random(args.seed)
    if target >= len(val_rows):
        return val_rows
    by_lang: dict[str, list[dict[str, Any]]] = {}
    for row in val_rows:
        lang = normalize_language(row.get("language", "")) or "unknown"
        by_lang.setdefault(lang, []).append(row)

    present = [lang for lang in LANGUAGES if lang in by_lang]
    extras = sorted(set(by_lang) - set(present))
    ordered = present + extras

    per_lang, remainder = divmod(target, len(ordered))
    chosen = []
    for i, lang in enumerate(ordered):
        bucket = by_lang[lang]
        n = min(per_lang + (1 if i < remainder else 0), len(bucket))
        chosen.extend(rng.sample(bucket, n))
    return chosen


@torch.inference_mode()
def evaluate_val_accuracy(model, tokenizer, val_rows):
    model.eval()
    saved_use_cache = model.config.use_cache
    model.config.use_cache = True
    saved_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    correct_per_lang: dict[str, int] = {}
    total_per_lang: dict[str, int] = {}

    prompts: list[str] = []
    for row in val_rows:
        instruction = _build_instruction(row)
        lang = normalize_language(row.get("language", ""))
        messages = format_teacher_prompt(instruction=instruction, language=lang, subject=row.get("subject", "") or "", template_name=args.prompt_template)
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    device = next(model.parameters()).device

    pbar = tqdm(range(0, len(prompts), args.val_batch_size), desc="val", leave=False)
    for start in pbar:
        end = min(start + args.val_batch_size, len(prompts))
        batch_prompts = prompts[start:end]
        batch_rows = val_rows[start:end]

        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length, add_special_tokens=False).to(device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            out_ids = model.generate(**enc, max_new_tokens=args.val_max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)

        gen_only = out_ids[:, enc["input_ids"].shape[1]:]
        decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)

        for row, text in zip(batch_rows, decoded):
            lang = normalize_language(row.get("language", "")) or "unknown"
            gold = (row.get("gold_answer") or "").upper()[:1]
            total_per_lang[lang] = total_per_lang.get(lang, 0) + 1
            m = ANSWER_RE.search(text)
            pred = m.group(1).upper() if m else ""
            if pred and pred == gold:
                correct_per_lang[lang] = correct_per_lang.get(lang, 0) + 1

    tokenizer.padding_side = saved_padding_side
    model.config.use_cache = saved_use_cache
    model.train()

    per_lang = {lang: correct_per_lang.get(lang, 0) / total_per_lang[lang] for lang in total_per_lang}
    total_correct = sum(correct_per_lang.values())
    total_n = sum(total_per_lang.values())
    mean_acc = sum(per_lang.values()) / max(len(per_lang), 1)

    return {
        "mean_acc": mean_acc,
        "micro_acc": total_correct / total_n if total_n else 0.0,
        "per_lang": per_lang,
        "per_lang_counts": dict(total_per_lang),
        "per_lang_correct": dict(correct_per_lang),
        "n": total_n,
    }


def log_val_metrics(metrics, prefix):
    LOGGER.info("%s mean=%.2f%% micro=%.2f%% n=%d", prefix, metrics["mean_acc"] * 100, metrics["micro_acc"] * 100, metrics["n"])
    for lang in sorted(metrics["per_lang"].keys()):
        acc = metrics["per_lang"][lang]
        n = metrics["per_lang_counts"][lang]
        c = metrics["per_lang_correct"].get(lang, 0)  # <-- .get with default 0
        LOGGER.info("    %-8s %5.2f%%  (%d/%d)", lang, acc * 100, c, n)

def save_adapter(model, tokenizer, output_dir, metadata):
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    with (output_dir / "training_metadata.json").open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2, default=str)


def main() -> None:
    global args
    args = parse_args()
    setup_logger(args.log_level)
    set_seed(args.seed)
    # Fused cross-entropy: avoids materializing full logits tensor.
    # Critical for Qwen2.5 (152K vocab) on memory-constrained GPUs.
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen2, apply_liger_kernel_to_llama
        apply_liger_kernel_to_qwen2()
        apply_liger_kernel_to_llama()
        LOGGER.info("Liger kernel applied (fused cross-entropy)")
    except ImportError:
        LOGGER.warning("liger-kernel not installed; using standard cross-entropy")

    # ... rest of main unchanged
    train_path = Path(args.train_data)
    val_path = train_path.parent / "val.jsonl"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Train data: %s", train_path)
    LOGGER.info("Val data:   %s", val_path)
    LOGGER.info("Output dir: %s", output_dir)

    train_rows = read_jsonl(train_path)
    val_rows_full = read_jsonl(val_path)
    LOGGER.info("Loaded %d train rows, %d val rows", len(train_rows), len(val_rows_full))

    rng = random.Random(args.seed)
    val_rows_sub = stratified_val_subsample(val_rows_full, rng=rng)
    LOGGER.info("In-loop val subsample: %d rows", len(val_rows_sub))

    LOGGER.info("Loading tokenizer + model: %s", args.student_model)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        LOGGER.info("Set pad_token = eos_token (%s)", tokenizer.eos_token)
    tokenizer.padding_side = "right"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.student_model, 
        quantization_config=bnb_config, 
        trust_remote_code=True, 
        attn_implementation="sdpa"
    )

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LORA_CONFIG
    LOGGER.info("LoRA config: %s", lora_cfg)
    base_modules = [m.strip() for m in lora_cfg["target_modules"].split(",") if m.strip()]
    target_modules = build_lora_target_modules(model=model, base_module_names=base_modules, last_n_layers=lora_cfg["last_n_layers"])
    peft_cfg = LoraConfig(r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"], lora_dropout=lora_cfg["dropout"], bias="none", task_type=TaskType.CAUSAL_LM, target_modules=target_modules)
    model = get_peft_model(model, peft_cfg)
  
    model.print_trainable_parameters()
    model.cuda()

    train_ds = DistillDataset(rows=train_rows, tokenizer=tokenizer)

    collator = make_collator(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=args.num_workers, pin_memory=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    eval_every_steps = max(1, steps_per_epoch // max(args.evals_per_epoch, 1))
    LOGGER.info("Schedule: %d steps/epoch x %d epochs = %d total (warmup=%d, eval_every=%d, eff_batch=%d)", steps_per_epoch, args.epochs, total_steps, warmup_steps, eval_every_steps, args.batch_size * args.gradient_accumulation_steps)

    scaler = torch.amp.GradScaler("cuda")

    train_log: list[dict[str, Any]] = []
    best_val = -1.0
    best_step = -1

    def maybe_eval_and_save(step: int, epoch_frac: float) -> None:
        nonlocal best_val, best_step
        t0 = time.time()
        metrics = evaluate_val_accuracy(model, tokenizer, val_rows_sub)
        elapsed = time.time() - t0
        log_val_metrics(metrics, prefix=f"[step {step} | epoch {epoch_frac:.2f}] VAL")
        LOGGER.info("  (val took %.1fs)", elapsed)

        train_log.append({"step": step, "epoch_frac": epoch_frac, "val_metrics": metrics})
        with (output_dir / "training_log.json").open("w", encoding="utf-8") as fp:
            json.dump(train_log, fp, ensure_ascii=False, indent=2)

        if metrics["mean_acc"] > best_val:
            best_val = metrics["mean_acc"]
            best_step = step
            LOGGER.info("  >> new best mean_acc=%.4f, saving to %s", best_val, output_dir)
            save_adapter(model, tokenizer, output_dir, metadata={"best_step": step, "best_epoch_frac": epoch_frac, "best_mean_val_acc": best_val, "args": vars(args), "lora_config": lora_cfg, "train_log": train_log})

    model.train()
    global_step = 0
    optim_step = 0
    recent_loss_sum = 0.0
    recent_micro_count = 0

    if not args.eval_at_start:
        maybe_eval_and_save(step=0, epoch_frac=0.0)

    pbar = tqdm(total=total_steps, desc="train")
    for epoch in range(args.epochs):
        # CHANGE 1: Track the batch index within the current epoch
        for batch_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = model(**batch)
                loss = outputs.loss / args.gradient_accumulation_steps

            scaler.scale(loss).backward()
            recent_loss_sum += loss.item() * args.gradient_accumulation_steps
            recent_micro_count += 1
            global_step += 1

            # CHANGE 2: Sync accumulation to the epoch's batch count, not the continuous global_step
            if batch_idx % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optim_step += 1

                if optim_step % args.logging_steps == 0:
                    avg_loss = recent_loss_sum / recent_micro_count
                    pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}", "best_val": f"{best_val*100:.2f}%" if best_val >= 0 else "-"})
                    recent_loss_sum = 0.0
                    recent_micro_count = 0

                pbar.update(1)

                if optim_step % eval_every_steps == 0:
                    epoch_frac = optim_step / steps_per_epoch
                    maybe_eval_and_save(optim_step, epoch_frac)

        # CHANGE 3: Flush and step the optimizer for any leftover batches at the end of the epoch
        if len(train_loader) % args.gradient_accumulation_steps != 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optim_step += 1
            pbar.update(1)

            if optim_step % eval_every_steps == 0:
                epoch_frac = optim_step / steps_per_epoch
                maybe_eval_and_save(optim_step, epoch_frac)

        # CHANGE 4: Fallback eval logic remains, but will now only trigger if evals don't align cleanly
        if optim_step % eval_every_steps != 0:
            maybe_eval_and_save(optim_step, float(epoch + 1))
  
    # After the epoch loop, before pbar.close():
    if best_step == -1:
        LOGGER.warning("No eval triggered during training; saving final adapter unconditionally.")
        save_adapter(model, tokenizer, output_dir, metadata={"args": vars(args), "lora_config": lora_cfg})
    pbar.close()
   

    # if len(val_rows_full) > len(val_rows_sub):
    #     LOGGER.info("Running final eval on FULL val set (%d rows)", len(val_rows_full))
    #     full_metrics = evaluate_val_accuracy(model, tokenizer, val_rows_full)
    #     log_val_metrics(full_metrics, prefix="FINAL FULL-VAL")
    #     with (output_dir / "final_full_val.json").open("w", encoding="utf-8") as fp:
    #         json.dump(full_metrics, fp, ensure_ascii=False, indent=2)

    # LOGGER.info("Done. Best mean val accuracy = %.4f at step %d. Adapter saved to %s", best_val, best_step, output_dir)


if __name__ == "__main__":
    main()