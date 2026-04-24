from __future__ import annotations
import pandas as pd
import argparse
import heapq
import json
import logging
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset

from data.mmlupro import MMLUPro
from utils import build_vllm_prompt, load_vllm_llm, prompt_vllm


LOGGER = logging.getLogger(__name__)

# Canonical language keys as defined by MMLUPro.LANGUAGE_ALIASES.
# The inconsistency (English is 'en', others are full names) is inherited
# Order matches --num_samples (english, hindi, bengali, kannada, tamil).
LANGUAGES = ["en", "hindi", "bengali", "kannada", "tamil"]
LANGUAGE_NAMES = {
    "en": "english",
    "hindi": "hindi",
    "bengali": "bengali",
    "kannada": "kannada",
    "tamil": "tamil",
}

ANSWER_RE = re.compile(r"####\s*ANSWER\s*:\s*\(?\s*([A-J])", re.IGNORECASE)
REASONING_BLOCK_RE = re.compile(
    r"<reasoning>(.*?)</reasoning>",
    re.IGNORECASE | re.DOTALL,
)

FILTER_MODES = ("keep_all", "keep_correct", "relabel")
PROMPT_TEMPLATES = ("basic", "structured")


def setup_logger(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def _options_to_text(options: list[str]) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "\n".join(
        f"({letters[idx]}) {choice}" for idx, choice in enumerate(options))


def _build_instruction(row: dict[str, Any]) -> str:
    options = row["options"]
    if not isinstance(options, list):
        options = list(options)
    return f"{row['question']}\n\n{_options_to_text(options)}"


def _sample_one_language(rows: list[dict[str, Any]],target: int,subject_alpha: float,rng: random.Random) -> list[dict[str, Any]]:
    df = pd.DataFrame(rows)
    if target >= len(df):
        return df.sample(frac=1, random_state=rng.randint(0, 2**31)).to_dict("records")

    df["subject"] = df["subject"].fillna("__unknown__")
    counts = df["subject"].value_counts()

    # Largest-remainder allocation on subject counts ^ alpha.
    weights = counts.astype(float) ** subject_alpha
    float_targets = weights / weights.sum() * target
    int_targets = float_targets.astype(int)
    remainder = target - int_targets.sum()
    if remainder > 0:
        fracs = float_targets - int_targets
        top = fracs.nlargest(remainder).index
        int_targets.loc[top] += 1 #increase byy 1 for top k  and here k is remainder

    # Sample per subject, capped at pool size.
    seed = rng.randint(0, 2**31)
    parts = []
    leftover = []
    for subj, group in df.groupby("subject"):
        t = int(int_targets.get(subj, 0))
        take = min(t, len(group))
        shuffled = group.sample(frac=1, random_state=seed)
        parts.append(shuffled.iloc[:take])
        if take < len(shuffled):
            leftover.append(shuffled.iloc[take:])
        seed += 1

    chosen = pd.concat(parts) 
    deficit = target - len(chosen)
    if deficit > 0 and leftover:
        pool = pd.concat(leftover).sample(frac=1, random_state=rng.randint(0, 2**31))
        chosen = pd.concat([chosen, pool.iloc[:deficit]])

    return chosen.sample(frac=1, random_state=rng.randint(0, 2**31)).to_dict("records")

def sample_datasets(
    samples_per_language: list[int],
    seed: int,
    subject_alpha: float,
) -> Dataset:
    """Load per-language splits via MMLUPro and sample each."""
  
    rng = random.Random(seed)
    collected = []
    for lang, target in zip(LANGUAGES, samples_per_language):
        if target <= 0:
            continue
        mmlupro = MMLUPro(language=lang, logger=LOGGER)
        unified = mmlupro.get_unified_dataset()
        pool = unified.to_pandas().to_dict("records")
        if not pool:
            LOGGER.warning("No rows found for language %s; skipping", lang)
            continue
        LOGGER.info(
            "Language %s: pool=%d, requested=%d",
            lang, len(pool), target,
        )
        chosen = _sample_one_language(rows=pool,target=target,subject_alpha=subject_alpha,rng=rng,)
        if len(chosen) < target:
            LOGGER.warning(
                "Language %s: wanted %d samples but pool only yielded %d",lang, target, len(chosen))
        collected.extend(chosen)

    rng.shuffle(collected)
    return Dataset.from_list(collected)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------


_BASIC_SYSTEM = (
    "You are an expert tutor who solves multiple-choice questions carefully. "
    "Always think step by step before answering."
)

_BASIC_USER = (
    "Answer the following multiple choice question.\n"
    "First, show your full reasoning inside <reasoning>...</reasoning> tags. "
    "Then on the final line, output exactly: #### ANSWER: [LETTER]\n"
    "where [LETTER] is the single capital letter of the correct option.\n\n"
    "{instruction}"
)

_STRUCTURED_SYSTEM = (
    "You are an expert tutor who solves multiple-choice questions carefully. "
    "You must follow the output format exactly."
)

_STRUCTURED_USER = (
    "Answer the following multiple choice question using this exact format:\n"
    "<reasoning>\n"
    "Your step-by-step reasoning here. Consider each option if helpful.\n"
    "</reasoning>\n"
    "#### ANSWER: [LETTER]\n\n"
    "Rules:\n"
    "- [LETTER] must be a single capital letter matching one of the options.\n"
    "- The `#### ANSWER:` line must be the very last line of your response.\n"
    "- Do not output anything after the answer line.\n\n"
    "Question:\n{instruction}"
)


def format_teacher_prompt(
    instruction: str,
    language: str,  # currently unused; reserved for future language-aware prompts
    template_name: str = "basic",
) -> list[dict[str, str]]:
    """Build a chat-format message list for the teacher."""
    del language
    if template_name == "basic":
        system = _BASIC_SYSTEM
        user = _BASIC_USER.format(instruction=instruction)
    elif template_name == "structured":
        system = _STRUCTURED_SYSTEM
        user = _STRUCTURED_USER.format(instruction=instruction)
    else:
        raise ValueError(
            f"Unknown prompt_template {template_name!r}; "
            f"expected one of {PROMPT_TEMPLATES}"
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Parsing + filtering
# ---------------------------------------------------------------------------


def parse_generation(raw_text: str) -> dict[str, str]:
    """Extract reasoning block and final answer letter from a raw generation.

    Returns a dict with keys: reasoning (may be ''), final_answer (may be ''),
    raw_generation (always the original string).
    """
    reasoning = ""
    reasoning_match = REASONING_BLOCK_RE.search(raw_text)
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip()

    final_answer = ""
    answer_match = ANSWER_RE.search(raw_text)
    if answer_match:
        final_answer = answer_match.group(1).upper()

    return {
        "reasoning": reasoning,
        "final_answer": final_answer,
        "raw_generation": raw_text,
    }


def _relabel_teacher_generation(raw: str, gold: str) -> str:
    """Rewrite (or append) the `#### ANSWER:` line to contain `gold`.

    Everything after the `#### ANSWER:` marker is dropped and replaced with a
    clean single-letter answer line.
    """
    match = ANSWER_RE.search(raw)
    if match:
        prefix = raw[: match.start()].rstrip()
    else:
        prefix = raw.rstrip()
    return f"{prefix}\n#### ANSWER: {gold}"


def apply_filter(
    record: dict[str, Any],
    mode: str,
) -> dict[str, Any] | None:
    """Apply the configured filter. Returns the (possibly modified) record,
    or None to drop it.
    """
    gold = (record.get("gold_answer") or "").upper()
    predicted = (record.get("final_answer") or "").upper()

    if mode == "keep_all":
        return record

    if mode == "keep_correct":
        if not gold or not predicted:
            return None
        if predicted != gold:
            return None
        return record

    if mode == "relabel":
        if not gold:
            return None
        new_record = dict(record)
        new_record["teacher_generation"] = _relabel_teacher_generation(
            record.get("teacher_generation", ""), gold
        )
        new_record["final_answer"] = gold
        return new_record

    raise ValueError(f"Unknown filter mode: {mode!r}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_num_samples(raw_value: str) -> list[int]:
    parts = [part.strip() for part in raw_value.split(",") if part.strip()]
    if len(parts) != len(LANGUAGES):
        raise ValueError(
            "--num_samples must contain exactly 5 comma-separated integers "
            "for english,hindi,bengali,kannada,tamil"
        )
    try:
        counts = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError("--num_samples must contain only integers") from exc
    if any(count < 0 for count in counts):
        raise ValueError("--num_samples values must be >= 0")
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query teacher and build train corpus JSONL")
    # Required
    parser.add_argument("--teacher_model", required=True)
    parser.add_argument("--num_samples", type=str, required=True, help="Comma-separated counts for en,hi,bn,kn,ta")
    parser.add_argument("--output_file", required=True)
    # Sampling
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject_alpha", type=float, default=0.5, help="0=uniform, 1=proportional")
    parser.add_argument("--oversample_factor", type=float, default=1.0)
    # Generation
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--prompt_template", default="basic", choices=PROMPT_TEMPLATES)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.6)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    # Filtering
    parser.add_argument("--filter_mode", default="keep_correct", choices=FILTER_MODES)
    # Misc
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    return parser.parse_args()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _new_lang_stats() -> dict[str, int]:
    return {"requested": 0,"drawn": 0,"parsed_ok": 0,"correct": 0,"written": 0,}


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)

    # Optional dataset-path override (applies class-wide to MMLUPro).
    if args.dataset_path:
        MMLUPro.LOCAL_DATASET_PATH = Path(args.dataset_path).resolve()
        LOGGER.info("Overrode MMLUPro.LOCAL_DATASET_PATH = %s",
                    MMLUPro.LOCAL_DATASET_PATH)

    samples_per_language = _parse_num_samples(args.num_samples)
    LOGGER.info(
        "Requested samples per language (pre-oversample): %s",
        dict(zip(LANGUAGES, samples_per_language)),
    )

    # Only oversample when we'll actually be dropping records.
    if args.filter_mode == "keep_correct" and args.oversample_factor > 1.0:
        draw_counts = [
            int(round(c * args.oversample_factor)) for c in samples_per_language
        ]
    else:
        draw_counts = list(samples_per_language)
    LOGGER.info(
        "Draw counts (post-oversample): %s",
        dict(zip(LANGUAGES, draw_counts)),
    )

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Sample ---
    sampled = sample_datasets(
        samples_per_language=draw_counts,
        seed=args.seed,
        subject_alpha=args.subject_alpha,
    )
    LOGGER.info("Collected %d sampled rows", len(sampled))
    if len(sampled) == 0:
        raise RuntimeError("No samples collected; aborting")

    # --- Build prompts (batched) ---
    batch_messages: list[list[dict[str, str]]] = []
    instructions: list[str] = []
    rows: list[dict[str, Any]] = []
    for row in sampled:
        instruction = _build_instruction(row)
        messages = format_teacher_prompt(
            instruction=instruction,
            language=row.get("language", ""),
            template_name=args.prompt_template,
        )
        batch_messages.append(messages)
        instructions.append(instruction)
        rows.append(row)

    # --- Load teacher ---
    LOGGER.info("Loading teacher: %s", args.teacher_model)
    teacher, tokenizer = load_vllm_llm(
        model_id=args.teacher_model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    # Render the actual prompt strings for the `prompt` output field.
    prompt_strings = [build_vllm_prompt(tokenizer, msgs) for msgs in batch_messages]

    # --- Generate ---
    LOGGER.info(
        "Generating (n=%d, max_new_tokens=%d, temperature=%.2f)",
        len(batch_messages), args.max_new_tokens, args.temperature,
    )
    t0 = time.time()
    generations = prompt_vllm(
        llm=teacher,
        tokenizer=tokenizer,
        batch_messages=batch_messages,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    gen_seconds = time.time() - t0
    LOGGER.info("Teacher generation finished in %.1fs", gen_seconds)

    # --- Parse, filter, write ---
    stats: dict[str, dict[str, int]] = {lang: _new_lang_stats() for lang in LANGUAGES}
    for lang, req in zip(LANGUAGES, samples_per_language):
        stats[lang]["requested"] = req

    written = 0
    with output_path.open("w", encoding="utf-8") as fp:
        for row, instruction, prompt_str, gen_text in zip(
            rows, instructions, prompt_strings, generations
        ):
            lang = row.get("language", "")
            if lang in stats:
                stats[lang]["drawn"] += 1

            parsed = parse_generation(gen_text)

            # MMLUPro.get_answer_letter handles int/digit/letter answers robustly.
            gold = MMLUPro.get_answer_letter(row) or ""
            gold = gold.upper()[:1]

            if parsed["final_answer"] and lang in stats:
                stats[lang]["parsed_ok"] += 1
                if parsed["final_answer"] == gold:
                    stats[lang]["correct"] += 1

            record = {
                "question": instruction,
                "reasoning": parsed["reasoning"],
                "final_answer": parsed["final_answer"],
                "gold_answer": gold,
                "language": lang,
                "subject": row.get("subject"),
                "prompt": prompt_str,
                "teacher_generation": parsed["raw_generation"],
            }

            filtered = apply_filter(record, mode=args.filter_mode)
            if filtered is None:
                continue

            fp.write(json.dumps(filtered, ensure_ascii=False) + "\n")
            written += 1
            if lang in stats:
                stats[lang]["written"] += 1

    LOGGER.info("Wrote %d records to %s", written, output_path)

    # --- Sidecar stats ---
    stats_path = output_path.with_suffix(output_path.suffix + ".stats.json")
    teacher_accuracy = {}
    for lang, s in stats.items():
        denom = s["drawn"]
        teacher_accuracy[lang] = (s["correct"] / denom) if denom else 0.0
    payload = {
        "teacher_model": args.teacher_model,
        "filter_mode": args.filter_mode,
        "prompt_template": args.prompt_template,
        "subject_alpha": args.subject_alpha,
        "oversample_factor": args.oversample_factor,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "generation_seconds": gen_seconds,
        "total_drawn": int(sum(s["drawn"] for s in stats.values())),
        "total_written": written,
        "per_language": stats,
        "teacher_accuracy": teacher_accuracy,
    }
    with stats_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    LOGGER.info("Wrote sidecar stats to %s", stats_path)

    LOGGER.info("Per-language summary:")
    for lang in LANGUAGES:
        s = stats[lang]
        acc = teacher_accuracy[lang] * 100
        LOGGER.info(
            "  %s (%s): drawn=%d parsed_ok=%d correct=%d (%.1f%%) written=%d",
            lang, LANGUAGE_NAMES[lang],
            s["drawn"], s["parsed_ok"], s["correct"], acc, s["written"],
        )


if __name__ == "__main__":
    main()