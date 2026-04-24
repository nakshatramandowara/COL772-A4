from __future__ import annotations
import pandas as pd
import argparse
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any

from datasets import Dataset

from data.mmlupro import MMLUPro
from dataset_generation import parse_args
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

# Default validation set sizes per language (en, hindi, bengali, kannada, tamil).
DEFAULT_VAL_NUM_SAMPLES = "600,100,100,100,100"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query teacher and build train + val corpus JSONL")
    # Required
    parser.add_argument("--teacher_model", required=True)
    parser.add_argument("--num_samples", type=str, required=True,
                        help="Comma-separated TRAIN counts for en,hi,bn,kn,ta")
    parser.add_argument("--output_file", required=True,
                        help="Path to save train JSONL")
    # Validation set
    parser.add_argument("--val_output_file", default=None,
                        help="Path to save val JSONL. If unset and --val_num_samples"
                             " sums to >0, defaults to <output_file>.val.jsonl")
    parser.add_argument("--val_num_samples", type=str, default=DEFAULT_VAL_NUM_SAMPLES,
                        help="Comma-separated VAL counts for en,hi,bn,kn,ta "
                             "(default: 600,100,100,100,100). Set to '0,0,0,0,0' to disable.")
    # Sampling
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject_alpha", type=float, default=0.5,
                        help="0=uniform, 1=proportional")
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
    parser.add_argument("--log_level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    return parser.parse_args()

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
        int_targets.loc[top] += 1  # increase by 1 for top k (k = remainder)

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


def _split_val_from_pool(
    pool: list[dict[str, Any]],
    val_target: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Randomly hold out `val_target` rows from `pool` for validation.

    Returns (val_rows, remaining_rows). Selection is a simple uniform random
    sample so val is representative of the raw distribution, not of the
    subject-tilted training sample.
    """
    if val_target <= 0:
        return [], list(pool)
    if val_target >= len(pool):
        LOGGER.warning(
            "val_target %d >= pool size %d; using entire pool as val and "
            "leaving no rows for training in this language",
            val_target, len(pool),
        )
        shuffled = list(pool)
        rng.shuffle(shuffled)
        return shuffled, []

    indices = list(range(len(pool)))
    rng.shuffle(indices)
    val_idx = set(indices[:val_target])
    val_rows = [pool[i] for i in indices[:val_target]]
    remaining = [row for i, row in enumerate(pool) if i not in val_idx]
    return val_rows, remaining


def sample_datasets_with_val(
    train_samples_per_language: list[int],
    val_samples_per_language: list[int],
    seed: int,
    subject_alpha: float,
) -> tuple[Dataset, Dataset]:
    """Load per-language splits, carve out val first, then sample train.

    Returns (train_dataset, val_dataset). Train and val are guaranteed
    disjoint because val rows are removed from each language's pool before
    train sampling runs.
    """
    rng = random.Random(seed)
    train_collected = []
    val_collected = []

    for lang, train_target, val_target in zip(
        LANGUAGES, train_samples_per_language, val_samples_per_language
    ):
        if train_target <= 0 and val_target <= 0:
            continue

        mmlupro = MMLUPro(language=lang, logger=LOGGER)
        unified = mmlupro.get_unified_dataset()
        pool = unified.to_pandas().to_dict("records")
        if not pool:
            LOGGER.warning("No rows found for language %s; skipping", lang)
            continue

        LOGGER.info(
            "Language %s: pool=%d, train_requested=%d, val_requested=%d",
            lang, len(pool), train_target, val_target,
        )

        # Carve out val first so train sampling cannot draw the same rows.
        val_rows, remaining = _split_val_from_pool(
            pool=pool, val_target=val_target, rng=rng,
        )
        val_collected.extend(val_rows)

        if train_target <= 0:
            continue

        if not remaining:
            LOGGER.warning(
                "Language %s: no rows left after val split; skipping train",
                lang,
            )
            continue

        chosen = _sample_one_language(
            rows=remaining,
            target=train_target,
            subject_alpha=subject_alpha,
            rng=rng,
        )
        if len(chosen) < train_target:
            LOGGER.warning(
                "Language %s: wanted %d train samples but pool only yielded %d",
                lang, train_target, len(chosen),
            )
        train_collected.extend(chosen)

    rng.shuffle(train_collected)
    rng.shuffle(val_collected)
    return Dataset.from_list(train_collected), Dataset.from_list(val_collected)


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
    """Rewrite (or append) the `#### ANSWER:` line to contain `gold`."""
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
# Generation + writing helpers
# ---------------------------------------------------------------------------


def _new_lang_stats() -> dict[str, int]:
    return {"requested": 0, "drawn": 0, "parsed_ok": 0, "correct": 0, "written": 0}


def _generate_and_write(
    rows_dataset: Dataset,
    teacher,
    tokenizer,
    output_path: Path,
    prompt_template: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    filter_mode: str,
    requested_per_language: list[int],
    label: str,
) -> tuple[int, float, dict[str, dict[str, int]]]:
    """Build prompts, run the teacher, filter, and write JSONL.

    Returns (num_written, generation_seconds, per_language_stats).
    """
    if len(rows_dataset) == 0:
        LOGGER.warning("[%s] no rows to generate; writing empty file", label)
        output_path.write_text("", encoding="utf-8")
        stats = {lang: _new_lang_stats() for lang in LANGUAGES}
        for lang, req in zip(LANGUAGES, requested_per_language):
            stats[lang]["requested"] = req
        return 0, 0.0, stats

    batch_messages: list[list[dict[str, str]]] = []
    instructions: list[str] = []
    rows: list[dict[str, Any]] = []
    for row in rows_dataset:
        instruction = _build_instruction(row)
        messages = format_teacher_prompt(
            instruction=instruction,
            language=row.get("language", ""),
            template_name=prompt_template,
        )
        batch_messages.append(messages)
        instructions.append(instruction)
        rows.append(row)

    prompt_strings = [build_vllm_prompt(tokenizer, msgs) for msgs in batch_messages]

    LOGGER.info(
        "[%s] Generating (n=%d, max_new_tokens=%d, temperature=%.2f)",
        label, len(batch_messages), max_new_tokens, temperature,
    )
    t0 = time.time()
    generations = prompt_vllm(
        llm=teacher,
        tokenizer=tokenizer,
        batch_messages=batch_messages,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    gen_seconds = time.time() - t0
    LOGGER.info("[%s] Teacher generation finished in %.1fs", label, gen_seconds)

    stats: dict[str, dict[str, int]] = {lang: _new_lang_stats() for lang in LANGUAGES}
    for lang, req in zip(LANGUAGES, requested_per_language):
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

            filtered = apply_filter(record, mode=filter_mode)
            if filtered is None:
                continue

            fp.write(json.dumps(filtered, ensure_ascii=False) + "\n")
            written += 1
            if lang in stats:
                stats[lang]["written"] += 1

    LOGGER.info("[%s] Wrote %d records to %s", label, written, output_path)
    return written, gen_seconds, stats


def _write_stats_sidecar(
    output_path: Path,
    args: argparse.Namespace,
    stats: dict[str, dict[str, int]],
    gen_seconds: float,
    written: int,
    extra: dict[str, Any] | None = None,
) -> None:
    stats_path = output_path.with_suffix(output_path.suffix + ".stats.json")
    teacher_accuracy = {
        lang: (s["correct"] / s["drawn"]) if s["drawn"] else 0.0
        for lang, s in stats.items()
    }
    payload: dict[str, Any] = {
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
    if extra:
        payload.update(extra)
    with stats_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    LOGGER.info("Wrote sidecar stats to %s", stats_path)

    LOGGER.info("Per-language summary (%s):", output_path.name)
    for lang in LANGUAGES:
        s = stats[lang]
        acc = teacher_accuracy[lang] * 100
        LOGGER.info(
            "  %s (%s): drawn=%d parsed_ok=%d correct=%d (%.1f%%) written=%d",
            lang, LANGUAGE_NAMES[lang],
            s["drawn"], s["parsed_ok"], s["correct"], acc, s["written"],
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_num_samples(raw_value: str, arg_name: str) -> list[int]:
    parts = [part.strip() for part in raw_value.split(",") if part.strip()]
    if len(parts) != len(LANGUAGES):
        raise ValueError(
            f"{arg_name} must contain exactly 5 comma-separated integers "
            "for english,hindi,bengali,kannada,tamil"
        )
    try:
        counts = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"{arg_name} must contain only integers") from exc
    if any(count < 0 for count in counts):
        raise ValueError(f"{arg_name} values must be >= 0")
    return counts



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)

    # Optional dataset-path override (applies class-wide to MMLUPro).
    if args.dataset_path:
        MMLUPro.LOCAL_DATASET_PATH = Path(args.dataset_path).resolve()
        LOGGER.info("Overrode MMLUPro.LOCAL_DATASET_PATH = %s",
                    MMLUPro.LOCAL_DATASET_PATH)

    train_samples_per_language = _parse_num_samples(args.num_samples, "--num_samples")
    val_samples_per_language = _parse_num_samples(args.val_num_samples, "--val_num_samples")
    LOGGER.info(
        "Requested TRAIN samples per language (pre-oversample): %s",
        dict(zip(LANGUAGES, train_samples_per_language)),
    )
    LOGGER.info(
        "Requested VAL samples per language: %s",
        dict(zip(LANGUAGES, val_samples_per_language)),
    )

    val_enabled = sum(val_samples_per_language) > 0
    if val_enabled and args.val_output_file is None:
        default_val = Path(args.output_file)
        # Turn e.g. train.jsonl -> train.val.jsonl
        args.val_output_file = str(
            default_val.with_suffix("").with_suffix(".val.jsonl")
            if default_val.suffix == ".jsonl"
            else default_val.with_name(default_val.name + ".val.jsonl")
        )
        LOGGER.info("val_output_file not provided; defaulting to %s",
                    args.val_output_file)

    # Only oversample TRAIN when we'll actually be dropping records.
    if args.filter_mode == "keep_correct" and args.oversample_factor > 1.0:
        train_draw_counts = [
            int(round(c * args.oversample_factor)) for c in train_samples_per_language
        ]
    else:
        train_draw_counts = list(train_samples_per_language)
    LOGGER.info(
        "TRAIN draw counts (post-oversample): %s",
        dict(zip(LANGUAGES, train_draw_counts)),
    )

    train_output_path = Path(args.output_file)
    train_output_path.parent.mkdir(parents=True, exist_ok=True)
    val_output_path = Path(args.val_output_file) if val_enabled else None
    if val_output_path is not None:
        val_output_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Sample train + val (val carved out first so no overlap) ---
    train_sampled, val_sampled = sample_datasets_with_val(
        train_samples_per_language=train_draw_counts,
        val_samples_per_language=val_samples_per_language,
        seed=args.seed,
        subject_alpha=args.subject_alpha,
    )
    LOGGER.info("Collected %d train rows and %d val rows",
                len(train_sampled), len(val_sampled))
    if len(train_sampled) == 0 and len(val_sampled) == 0:
        raise RuntimeError("No samples collected; aborting")

    # --- Load teacher once, reuse for both train and val ---
    LOGGER.info("Loading teacher: %s", args.teacher_model)
    teacher, tokenizer = load_vllm_llm(
        model_id=args.teacher_model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager = True
    )

    # --- Generate train ---
    train_written, train_seconds, train_stats = _generate_and_write(
        rows_dataset=train_sampled,
        teacher=teacher,
        tokenizer=tokenizer,
        output_path=train_output_path,
        prompt_template=args.prompt_template,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        filter_mode=args.filter_mode,
        requested_per_language=train_samples_per_language,
        label="train",
    )
    _write_stats_sidecar(
        output_path=train_output_path,
        args=args,
        stats=train_stats,
        gen_seconds=train_seconds,
        written=train_written,
        extra={"split": "train"},
    )

    # --- Generate val (reusing the same teacher) ---
    if val_output_path is not None:
        # For val we always keep every teacher generation so we can measure
        # teacher accuracy honestly on val. Even if the user chose
        # keep_correct for train, the val file uses keep_all.
        val_written, val_seconds, val_stats = _generate_and_write(
            rows_dataset=val_sampled,
            teacher=teacher,
            tokenizer=tokenizer,
            output_path=val_output_path,
            prompt_template=args.prompt_template,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            filter_mode="keep_all",
            requested_per_language=val_samples_per_language,
            label="val",
        )
        _write_stats_sidecar(
            output_path=val_output_path,
            args=args,
            stats=val_stats,
            gen_seconds=val_seconds,
            written=val_written,
            extra={"split": "val", "val_filter_mode": "keep_all"},
        )


if __name__ == "__main__":
    main()