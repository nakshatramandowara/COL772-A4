from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
import re
from dataset_generation import format_teacher_prompt, _build_instruction, parse_generation
from utils import (
    LANGUAGES,
    normalize_language,
    read_jsonl,
    setup_logger,
    load_vllm_llm,
    prompt_vllm,
)

LOGGER = logging.getLogger(__name__)



ANSWER_PATTERNS = [
    re.compile(r"####\s*ANSWER\s*:\s*[\[\(]?\s*([A-J])", re.IGNORECASE),
    re.compile(r"\b(?:the\s+)?(?:correct\s+)?answer\s+is\s*:?\s*[\[\(]?\s*([A-J])\b", re.IGNORECASE),
    re.compile(r"\b(?:option|choice)\s*[\[\(]?\s*([A-J])[\]\)]?\s+is\s+(?:correct|right)", re.IGNORECASE),
    re.compile(r"\bfinal\s+answer\s*:?\s*[\[\(]?\s*([A-J])\b", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*\(?\s*([A-J])\s*\)?\s*\}", re.IGNORECASE),
]

def extract_answer(text: str) -> str:
    for pat in ANSWER_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return matches[-1].upper()
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        m = re.fullmatch(r"[\[\(]?\s*([A-J])\s*[\]\)\.]?", line)
        if m:
            return m.group(1).upper()
    return ""
def _parse_gold_answer(row: dict) -> str:
    """Parse gold answer using the same parser style used for generations."""
    raw_gold = row.get("gold_answer")
    if raw_gold is None:
        raw_gold = row.get("answer", "")

    parsed = parse_generation(f"#### ANSWER: {raw_gold}")
    if parsed["final_answer"]:
        return parsed["final_answer"]

    fallback = str(raw_gold or "").strip().upper()
    return fallback[:1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run student inference on test JSONL and report per-language accuracy.")
    # Required by spec
    parser.add_argument("--base_model", required=True, help="Path or HF ID of base student model.")
    parser.add_argument("--adapter_path", default="", help="Optional PEFT/LoRA adapter dir. If given, merged into base before vLLM load.")
    parser.add_argument("--test_data", required=True, help="Test JSONL path.")
    parser.add_argument("--output_predictions", required=True, help="Predictions JSONL path.")
    parser.add_argument("--report_file", required=True, help="Per-language metrics text file.")

    # Generation
    parser.add_argument("--max_new_tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--prompt_template", default="4", choices=["1", "2", "3", "4"])

    # vLLM
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    return parser.parse_args()


def merge_lora_into_base(base_model: str, adapter_path: str, out_dir: Path) -> str:
    """Load base + adapter via PEFT, merge, save merged model to out_dir. Returns path."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    LOGGER.info("Merging adapter %s into base %s ...", adapter_path, base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    merged = model.merge_and_unload()

    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    LOGGER.info("Merged model written to %s", out_dir)

    # Free GPU memory before vLLM load.
    del merged, model, base
    torch.cuda.empty_cache()
    return str(out_dir)


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)

    test_rows = read_jsonl(Path(args.test_data))
    LOGGER.info("Loaded %d test rows from %s", len(test_rows), args.test_data)

    # Decide which model path to load into vLLM.
    tmp_dir: Path | None = None
    if args.adapter_path:
        tmp_dir = Path(tempfile.mkdtemp(prefix="merged_student_"))
        model_path = merge_lora_into_base(args.base_model, args.adapter_path, tmp_dir)
    else:
        model_path = args.base_model

    LOGGER.info("Loading student into vLLM: %s", model_path)
    llm, tokenizer = load_vllm_llm(
        model_id=model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
    )

    # Build prompts using the same template the student was trained on.
    batch_messages = []
    for row in test_rows:
        instruction = _build_instruction(row)
        lang = normalize_language(row.get("language", ""))
        batch_messages.append(format_teacher_prompt(
            instruction=instruction,
            language=lang,
            subject=row.get("subject", "") or "",
            template_name=args.prompt_template,
        ))

    LOGGER.info("Generating %d predictions ...", len(batch_messages))
    generations = prompt_vllm(
        llm=llm,
        tokenizer=tokenizer,
        batch_messages=batch_messages,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        n=1,
        repetition_penalty=args.repetition_penalty,
    )

    # Parse and write predictions JSONL.
    pred_path = Path(args.output_predictions)
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    correct_per_lang: dict[str, int] = defaultdict(int)
    total_per_lang: dict[str, int] = defaultdict(int)

    with pred_path.open("w", encoding="utf-8") as fp:
        for row, gen_list in zip(test_rows, generations):
            text = gen_list[0]  # n=1, take the single sample
            parsed = parse_generation(text)
            pred = parsed["final_answer"] or extract_answer(text)
            gold = _parse_gold_answer(row)
            lang = normalize_language(row.get("language", "")) or "unknown"

            total_per_lang[lang] += 1
            if pred and pred == gold:
                correct_per_lang[lang] += 1

            # Spec-required output format
            fp.write(json.dumps({
                "language": lang,
                "subject": row.get("subject"),
                "question": row.get("question"),
                "gold_answer": gold,
                "predicted_answer": pred,
                "generation": text,
            }, ensure_ascii=False) + "\n")

    LOGGER.info("Wrote %d predictions to %s", len(test_rows), pred_path)

    # Write per-language report in spec-required format: "<LANGUAGE> ACCURACY: xx.xx"
    report_path = Path(args.report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fp:
        for lang in LANGUAGES:
            n = total_per_lang.get(lang, 0)
            c = correct_per_lang.get(lang, 0)
            acc = (c / n * 100) if n else 0.0
            label = lang.upper()
            fp.write(f"{label} ACCURACY: {acc:.2f}\n")
            LOGGER.info("  %-8s %5.2f%%  (%d/%d)", label, acc, c, n)
        # Overall (not in spec but useful)
        total_n = sum(total_per_lang.values())
        total_c = sum(correct_per_lang.values())
        overall = (total_c / total_n * 100) if total_n else 0.0
        mean_per_lang = sum(
            (correct_per_lang[l] / total_per_lang[l]) for l in total_per_lang if total_per_lang[l] > 0
        ) / max(len([l for l in total_per_lang if total_per_lang[l] > 0]), 1) * 100
        fp.write(f"# OVERALL_MICRO: {overall:.2f}\n")
        fp.write(f"# OVERALL_MEAN_PER_LANG: {mean_per_lang:.2f}\n")

    LOGGER.info("Wrote report to %s", report_path)

    # Cleanup merged model if we created one.
    if tmp_dir is not None and tmp_dir.exists():
        shutil.rmtree(tmp_dir)
        LOGGER.info("Cleaned up temp merge dir %s", tmp_dir)


if __name__ == "__main__":
    main()