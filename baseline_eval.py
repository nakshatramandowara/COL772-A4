"""
Simple baseline eval: runs a base model on the test set with a minimal
direct-answer prompt (no CoT scaffolding, no adapter, no template tuning).
Use this to measure how much your distilled student actually improved.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
import re
from utils import (
    ANSWER_RE,
    LANGUAGES,
    LANGUAGE_LABELS,
    read_jsonl,
    setup_logger,
    load_vllm_llm,
    prompt_vllm,
)

LOGGER = logging.getLogger(__name__)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def build_baseline_messages(row: dict) -> list[dict]:
    options = row["options"]
    choices = "\n".join(f"({LETTERS[i]}) {opt}" for i, opt in enumerate(options))
    user = (
        f"{row['question']}\n\n{choices}\n\n"
        f"On the final line, output exactly: #### ANSWER: [LETTER]"
    )
    return [{"role": "user", "content": user}]
# Robust answer extraction: try the strict format first, then common phrasings,
# then last-ditch a final isolated letter.
ANSWER_PATTERNS = [
    re.compile(r"####\s*ANSWER\s*:\s*[\[\(]?\s*([A-J])", re.IGNORECASE),
    re.compile(r"\b(?:the\s+)?(?:correct\s+)?answer\s+is\s*:?\s*[\[\(]?\s*([A-J])\b", re.IGNORECASE),
    re.compile(r"\b(?:option|choice)\s*[\[\(]?\s*([A-J])[\]\)]?\s+is\s+(?:correct|right)", re.IGNORECASE),
    re.compile(r"\bfinal\s+answer\s*:?\s*[\[\(]?\s*([A-J])\b", re.IGNORECASE),
    re.compile(r"\b\\boxed\{\s*\(?\s*([A-J])\s*\)?\s*\}", re.IGNORECASE),
]

def extract_answer(text: str) -> str:
    # Walk patterns in priority order; for each, take the LAST match in the text
    # (the model's final commitment, not an earlier mention).
    for pat in ANSWER_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return matches[-1].upper()
    # Last resort: a lone letter on the final non-empty line, e.g. "(C)" or "C."
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        m = re.fullmatch(r"[\[\(]?\s*([A-J])\s*[\]\)\.]?", line)
        if m:
            return m.group(1).upper()
    return ""

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Baseline (no-adapter, no-CoT-prompt) eval.")
    p.add_argument("--base_model", required=True)
    p.add_argument("--test_data", required=True)
    p.add_argument("--output_predictions", required=True)
    p.add_argument("--report_file", required=True)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--enforce_eager", action="store_true")
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)

    test_rows = read_jsonl(Path(args.test_data))
    LOGGER.info("Loaded %d test rows", len(test_rows))

    LOGGER.info("Loading base model: %s", args.base_model)
    llm, tokenizer = load_vllm_llm(
        model_id=args.base_model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
    )

    batch_messages = [build_baseline_messages(row) for row in test_rows]
    LOGGER.info("Generating %d predictions ...", len(batch_messages))
    generations = prompt_vllm(
        llm=llm,
        tokenizer=tokenizer,
        batch_messages=batch_messages,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        n=1,
    )

    pred_path = Path(args.output_predictions)
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    correct: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)

    with pred_path.open("w", encoding="utf-8") as fp:
        for row, gen_list in zip(test_rows, generations):
            text = gen_list[0]
            pred = extract_answer(text)
            gold = (row.get("gold_answer") or row.get("answer") or "").strip().upper()[:1]
            lang = row.get("language", "?")

            total[lang] += 1
            if pred and pred == gold:
                correct[lang] += 1

            fp.write(json.dumps({
                "language": lang,
                "subject": row.get("subject"),
                "question": row.get("question"),
                "gold_answer": gold,
                "predicted_answer": pred,
                "generation": text,
            }, ensure_ascii=False) + "\n")

    LOGGER.info("Wrote predictions to %s", pred_path)

    report_path = Path(args.report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fp:
        for lang in LANGUAGES:
            n, c = total.get(lang, 0), correct.get(lang, 0)
            acc = (c / n * 100) if n else 0.0
            label = LANGUAGE_LABELS.get(lang, lang).upper()
            fp.write(f"{label} ACCURACY: {acc:.2f}\n")
            LOGGER.info("  %-8s %5.2f%%  (%d/%d)", label, acc, c, n)

        total_n, total_c = sum(total.values()), sum(correct.values())
        overall = (total_c / total_n * 100) if total_n else 0.0
        nonzero_langs = [l for l in total if total[l] > 0]
        mean_per_lang = (
            sum(correct[l] / total[l] for l in nonzero_langs) / max(len(nonzero_langs), 1) * 100
        )
        fp.write(f"# OVERALL_MICRO: {overall:.2f}\n")
        fp.write(f"# OVERALL_MEAN_PER_LANG: {mean_per_lang:.2f}\n")

    LOGGER.info("Wrote report to %s", report_path)


if __name__ == "__main__":
    main()