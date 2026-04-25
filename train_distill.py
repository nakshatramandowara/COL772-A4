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
from transformers import AutoModelForCausalLM,AutoTokenizer,get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType

from dataset_generation import (format_teacher_prompt,_build_instruction,ANSWER_RE,LANGUAGE_LABELS
)


LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LoRA hyperparameter config (sweep this)
# ---------------------------------------------------------------------------
LORA_CONFIG = {
    "r": 32,
    "alpha": 32,
    "dropout": 0.0,
    # Modern default = attn + MLP. Attention-only: "q_proj,k_proj,v_proj,o_proj"
    "target_modules": "q_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    # 0 = all layers. Positive int = restrict to last N transformer layers.
    "last_n_layers": 0,
}

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup_logger(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA SFT distillation")
    # Required by assignment spec
    parser.add_argument("--student_model", required=True)
    parser.add_argument("--teacher_model", required=False)
    parser.add_argument("--train_data", default="data/train.jsonl")
    parser.add_argument("--output_dir", required=True)

    # Training
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--mask_prompt_tokens", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")

    # Prompt template
    parser.add_argument("--prompt_template", default="3",
                        choices=["1", "2", "3"])

    # Validation
    parser.add_argument("--val_subsample", type=int, default=300)
    parser.add_argument("--val_max_new_tokens", type=int, default=1536)
    parser.add_argument("--evals_per_epoch", type=int, default=1)
    parser.add_argument("--no_eval_at_start", action="store_true")

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])

    return parser.parse_args()

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class TokenizedExample:
    input_ids: list[int]
    labels: list[int]
    language: str


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class DistillDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer,
        max_length: int,
        prompt_template: str,
        mask_prompt_tokens: bool,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples: list[TokenizedExample] = []

        n_overlong = 0
        for row in rows:
            teacher_gen = row["teacher_generation"]
            assert teacher_gen, f"Empty teacher_generation in row: {row}"

            prompt_messages = format_teacher_prompt(
                instruction=row["question"],
                language=row.get("language", ""),
                subject=row.get("subject", "") or "",
                template_name=prompt_template,
            )
            full_messages = prompt_messages + [
                {"role": "assistant", "content": teacher_gen}
            ]

            prompt_ids = tokenizer.apply_chat_template(
                prompt_messages, tokenize=True, add_generation_prompt=True,
            )
            full_ids = tokenizer.apply_chat_template(
                full_messages, tokenize=True, add_generation_prompt=False,
            )

            assert full_ids[:len(prompt_ids)] == prompt_ids, (
                "Prompt prefix mismatch between add_generation_prompt=True and "
                "the prefix of the full chat-templated sequence. Tokenizer "
                "templates are inconsistent; masking would be wrong."
            )
            assert len(full_ids) > len(prompt_ids), (
                "full_ids has no assistant tokens beyond the prompt"
            )

            if len(full_ids) > max_length:
                n_overlong += 1
                continue

            labels = list(full_ids)
            if mask_prompt_tokens:
                for i in range(len(prompt_ids)):
                    labels[i] = -100

            self.examples.append(TokenizedExample(
                input_ids=list(full_ids),
                labels=labels,
                language=row.get("language", ""),
            ))

        LOGGER.info(
            "Built dataset: kept=%d, dropped_overlong=%d (max_length=%d)",
            len(self.examples), n_overlong, max_length,
        )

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


# ---------------------------------------------------------------------------
# LoRA target-module selection
# ---------------------------------------------------------------------------

def build_lora_target_modules(
    model,
    base_module_names: list[str],
    last_n_layers: int,
) -> list[str]:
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

    assert layers is not None, (
        f"Could not locate transformer layer list on this model "
        f"(tried model.layers, transformer.h, model.model.layers). "
        f"last_n_layers={last_n_layers} cannot be applied."
    )

    n_total = len(layers)
    start_idx = max(0, n_total - last_n_layers)
    LOGGER.info("LoRA restricted to layers [%d, %d) of %d total",
                start_idx, n_total, n_total)

    paths: list[str] = []
    attn_modules = {"q_proj", "k_proj", "v_proj", "o_proj"}
    for i in range(start_idx, n_total):
        for mod_name in base_module_names:
            sub = "self_attn" if mod_name in attn_modules else "mlp"
            paths.append(f"{layers_path}.{i}.{sub}.{mod_name}")
    return paths


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def stratified_val_subsample(
    val_rows: list[dict[str, Any]],
    target: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if target >= len(val_rows):
        return val_rows
    by_lang: dict[str, list[dict[str, Any]]] = {}
    for row in val_rows:
        by_lang.setdefault(row.get("language", "?"), []).append(row)
    n_langs = len(by_lang)
    per_lang = target // n_langs
    remainder = target - per_lang * n_langs
    chosen = []
    for i, lang in enumerate(sorted(by_lang.keys())):
        bucket = by_lang[lang]
        n = min(per_lang + (1 if i < remainder else 0), len(bucket))
        chosen.extend(rng.sample(bucket, n))
    return chosen


@torch.inference_mode()
def evaluate_val_accuracy(
    model,
    tokenizer,
    val_rows: list[dict[str, Any]],
    prompt_template: str,
    max_new_tokens: int,
    max_length: int,
    batch_size: int = 4,
) -> dict[str, Any]:
    model.eval()
    saved_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    correct_per_lang: dict[str, int] = {}
    total_per_lang: dict[str, int] = {}

    prompts: list[str] = []
    for row in val_rows:
        instruction = _build_instruction(row)
        messages = format_teacher_prompt(
            instruction=instruction,
            language=row.get("language", ""),
            subject=row.get("subject", "") or "",
            template_name=prompt_template,
        )
        prompts.append(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        ))

    device = next(model.parameters()).device

    pbar = tqdm(range(0, len(prompts), batch_size), desc="val", leave=False)
    for start in pbar:
        end = min(start + batch_size, len(prompts))
        batch_prompts = prompts[start:end]
        batch_rows = val_rows[start:end]

        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        ).to(device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        gen_only = out_ids[:, enc["input_ids"].shape[1]:]
        decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)

        for row, text in zip(batch_rows, decoded):
            lang = row.get("language", "?")
            gold = (row.get("gold_answer") or "").upper()[:1]
            total_per_lang[lang] = total_per_lang.get(lang, 0) + 1
            m = ANSWER_RE.search(text)
            pred = m.group(1).upper() if m else ""
            if pred and pred == gold:
                correct_per_lang[lang] = correct_per_lang.get(lang, 0) + 1

    tokenizer.padding_side = saved_padding_side
    model.train()

    per_lang = {
        lang: correct_per_lang.get(lang, 0) / total_per_lang[lang]
        for lang in total_per_lang
    }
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


def log_val_metrics(metrics: dict[str, Any], prefix: str) -> None:
    LOGGER.info(
        "%s mean=%.2f%% micro=%.2f%% n=%d",
        prefix,
        metrics["mean_acc"] * 100,
        metrics["micro_acc"] * 100,
        metrics["n"],
    )
    for lang in sorted(metrics["per_lang"].keys()):
        acc = metrics["per_lang"][lang]
        n = metrics["per_lang_counts"][lang]
        c = metrics["per_lang_correct"][lang]
        LOGGER.info("    %-8s %5.2f%%  (%d/%d)", lang, acc * 100, c, n)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_adapter(model, tokenizer, output_dir: Path,
                 metadata: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    with (output_dir / "training_metadata.json").open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2, default=str)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)
    set_seed(args.seed)

    train_path = Path(args.train_data)
    val_path = train_path.parent / "val.jsonl"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Train data: %s", train_path)
    LOGGER.info("Val data:   %s", val_path)
    LOGGER.info("Output dir: %s", output_dir)

    train_rows = _read_jsonl(train_path)
    val_rows_full = _read_jsonl(val_path)
    LOGGER.info("Loaded %d train rows, %d val rows",
                len(train_rows), len(val_rows_full))

    rng = random.Random(args.seed)
    val_rows_sub = stratified_val_subsample(
        val_rows_full, args.val_subsample, rng,
    )
    LOGGER.info("In-loop val subsample: %d rows", len(val_rows_sub))

    # ----- Model + tokenizer -----
    LOGGER.info("Loading tokenizer + model: %s", args.student_model)
    tokenizer = AutoTokenizer.from_pretrained(
        args.student_model, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        LOGGER.info("Set pad_token = eos_token (%s)", tokenizer.eos_token)
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    # ----- LoRA -----
    lora_cfg= LORA_CONFIG
    LOGGER.info("LoRA config: %s", lora_cfg)
    base_modules = [m.strip() for m in lora_cfg["target_modules"].split(",")
                    if m.strip()]
    target_modules = build_lora_target_modules(
        model=model,
        base_module_names=base_modules,
        last_n_layers=lora_cfg["last_n_layers"],
    )
    peft_cfg = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    model.cuda()

    # ----- Datasets / loaders -----
    train_ds = DistillDataset(
        rows=train_rows,
        tokenizer=tokenizer,
        max_length=args.max_length,
        prompt_template=args.prompt_template,
        mask_prompt_tokens=args.mask_prompt_tokens,
    )

    collator = make_collator(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ----- Optimizer + scheduler -----
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr,
                      weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(
        len(train_loader) / args.gradient_accumulation_steps
    )
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    eval_every_steps = max(1, steps_per_epoch // max(args.evals_per_epoch, 1))
    LOGGER.info(
        "Schedule: %d steps/epoch x %d epochs = %d total "
        "(warmup=%d, eval_every=%d, eff_batch=%d)",
        steps_per_epoch, args.epochs, total_steps, warmup_steps,
        eval_every_steps,
        args.batch_size * args.gradient_accumulation_steps,
    )

    scaler = torch.amp.GradScaler("cuda")

    train_log: list[dict[str, Any]] = []
    best_val = -1.0
    best_step = -1

    def maybe_eval_and_save(step: int, epoch_frac: float) -> None:
        nonlocal best_val, best_step
        t0 = time.time()
        metrics = evaluate_val_accuracy(
            model=model,
            tokenizer=tokenizer,
            val_rows=val_rows_sub,
            prompt_template=args.prompt_template,
            max_new_tokens=args.val_max_new_tokens,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
        elapsed = time.time() - t0
        log_val_metrics(metrics, prefix=f"[step {step} | epoch {epoch_frac:.2f}] VAL")
        LOGGER.info("  (val took %.1fs)", elapsed)

        train_log.append({
            "step": step, "epoch_frac": epoch_frac, "val_metrics": metrics,
        })
        with (output_dir / "training_log.json").open("w", encoding="utf-8") as fp:
            json.dump(train_log, fp, ensure_ascii=False, indent=2)

        if metrics["mean_acc"] > best_val:
            best_val = metrics["mean_acc"]
            best_step = step
            LOGGER.info("  >> new best mean_acc=%.4f, saving to %s",
                        best_val, output_dir)
            save_adapter(
                model, tokenizer, output_dir,
                metadata={
                    "best_step": step,
                    "best_epoch_frac": epoch_frac,
                    "best_mean_val_acc": best_val,
                    "args": vars(args),
                    "lora_config": lora_cfg,
                    "train_log": train_log,
                },
            )

    # ----- Train -----
    model.train()
    global_step = 0
    optim_step = 0
    recent_loss_sum = 0.0
    recent_micro_count = 0

    if not args.no_eval_at_start:
        maybe_eval_and_save(step=0, epoch_frac=0.0)

    pbar = tqdm(total=total_steps, desc="train")
    for epoch in range(args.epochs):
        for batch in train_loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = model(**batch)
                loss = outputs.loss / args.gradient_accumulation_steps

            scaler.scale(loss).backward()
            recent_loss_sum += loss.item() * args.gradient_accumulation_steps
            recent_micro_count += 1
            global_step += 1

            if global_step % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, args.max_grad_norm,
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optim_step += 1

                if optim_step % args.logging_steps == 0:
                    avg_loss = recent_loss_sum / recent_micro_count
                    pbar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                        "best_val": f"{best_val*100:.2f}%" if best_val >= 0 else "-",
                    })
                    recent_loss_sum = 0.0
                    recent_micro_count = 0

                pbar.update(1)

                if optim_step % eval_every_steps == 0:
                    epoch_frac = optim_step / steps_per_epoch
                    maybe_eval_and_save(optim_step, epoch_frac)

        if optim_step % eval_every_steps != 0:
            maybe_eval_and_save(optim_step, float(epoch + 1))

    pbar.close()

    # ----- Final full-val eval -----
    if len(val_rows_full) > len(val_rows_sub):
        LOGGER.info("Running final eval on FULL val set (%d rows)",
                    len(val_rows_full))
        full_metrics = evaluate_val_accuracy(
            model=model,
            tokenizer=tokenizer,
            val_rows=val_rows_full,
            prompt_template=args.prompt_template,
            max_new_tokens=args.val_max_new_tokens,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
        log_val_metrics(full_metrics, prefix="FINAL FULL-VAL")
        with (output_dir / "final_full_val.json").open("w", encoding="utf-8") as fp:
            json.dump(full_metrics, fp, ensure_ascii=False, indent=2)

    LOGGER.info(
        "Done. Best mean val accuracy = %.4f at step %d. Adapter saved to %s",
        best_val, best_step, output_dir,
    )


if __name__ == "__main__":
    main()