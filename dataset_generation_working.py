from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset

from data.mmlupro import MMLUPro
from utils import build_vllm_prompt, load_vllm_llm, prompt_vllm


LOGGER = logging.getLogger(__name__)

# Canonical language keys as defined by MMLUPro.LANGUAGE_ALIASES.
# English is 'en'; others are full names. Order matches --num_samples.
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

MODES = ("probe", "generate")
FILTER_MODES = ("keep_all", "keep_correct", "relabel")
PROMPT_TEMPLATES = ("basic", "structured")

# Val set (held out in probe mode, never touched in generate mode).
DEFAULT_VAL_NUM_SAMPLES = "600,100,100,100,100"
# Hard cap on teacher inference budget for generate mode (Piazza clarification).
DEFAULT_TEACHER_BUDGET = 10000


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build distillation corpus.\n"
            "  probe mode:    run teacher on full pool (minus held-out val) to "
            "find correct questions; save indices.\n"
            "  generate mode: sample from pre-computed correct indices and "
            "re-query teacher to build train JSONL (<=10K teacher calls)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", choices=MODES, required=True)

    # Always required
    parser.add_argument("--teacher_model", required=True)
    parser.add_argument(
        "--correct_indices_file", required=True,
        help="probe: written here; generate: read from here",
    )

    # Generate-mode only
    parser.add_argument(
        "--num_samples", type=str, default=None,
        help="[generate] Comma-separated TRAIN counts for en,hi,bn,kn,ta. "
             f"Sum must be <= --teacher_budget (default {DEFAULT_TEACHER_BUDGET}).",
    )
    parser.add_argument(
        "--output_file", default=None,
        help="[generate] Path to save train JSONL",
    )

    # Probe-mode only
    parser.add_argument(
        "--val_num_samples", type=str, default=DEFAULT_VAL_NUM_SAMPLES,
        help=f"[probe] Comma-separated VAL counts for en,hi,bn,kn,ta "
             f"(default: {DEFAULT_VAL_NUM_SAMPLES}). These are held out and "
             "never probed nor trained on.",
    )
    parser.add_argument(
        "--val_output_file", default=None,
        help="[probe] Path to save val JSONL (no teacher generations)",
    )

    # Shared: sampling
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--subject_alpha", type=float, default=0.5,
        help="[generate] 0=uniform across subjects, 1=proportional",
    )

    # Shared: generation
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument(
        "--prompt_template", default="basic", choices=PROMPT_TEMPLATES,
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.6)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)

    # Shared: filtering (generate mode only; probe is always keep_all internally)
    parser.add_argument(
        "--filter_mode", default="keep_all", choices=FILTER_MODES,
        help="[generate] Since we pre-filtered to correct indices, keep_all is "
             "usually fine. Use keep_correct as a belt-and-suspenders check.",
    )

    # Budget safety
    parser.add_argument(
        "--teacher_budget", type=int, default=DEFAULT_TEACHER_BUDGET,
        help="[generate] Hard cap on teacher calls.",
    )

    parser.add_argument(
        "--log_level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )

    args = parser.parse_args()
    _validate_mode_args(args)
    return args


def _validate_mode_args(args: argparse.Namespace) -> None:
    if args.mode == "generate":
        if not args.num_samples:
            raise ValueError("generate mode requires --num_samples")
        if not args.output_file:
            raise ValueError("generate mode requires --output_file")
    elif args.mode == "probe":
        if not args.val_output_file:
            raise ValueError("probe mode requires --val_output_file")


def setup_logger(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


# ---------------------------------------------------------------------------
# Helpers: formatting & parsing
# ---------------------------------------------------------------------------

def _options_to_text(options: list[str]) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "\n".join(
        f"({letters[idx]}) {choice}" for idx, choice in enumerate(options)
    )


def _build_instruction(row: dict[str, Any]) -> str:
    options = row["options"]
    if not isinstance(options, list):
        options = list(options)
    return f"{row['question']}\n\n{_options_to_text(options)}"


def parse_generation(raw_text: str) -> dict[str, str]:
    """Extract reasoning + final answer letter from a teacher generation."""
    reasoning = ""
    m = REASONING_BLOCK_RE.search(raw_text)
    if m:
        reasoning = m.group(1).strip()

    final_answer = ""
    m = ANSWER_RE.search(raw_text)
    if m:
        final_answer = m.group(1).upper()

    return {
        "reasoning": reasoning,
        "final_answer": final_answer,
        "raw_generation": raw_text,
    }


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
    language: str,
    template_name: str = "basic",
) -> list[dict[str, str]]:
    del language  # reserved for future language-aware prompts
    if template_name == "basic":
        system, user = _BASIC_SYSTEM, _BASIC_USER.format(instruction=instruction)
    elif template_name == "structured":
        system, user = _STRUCTURED_SYSTEM, _STRUCTURED_USER.format(instruction=instruction)
    else:
        raise ValueError(f"Unknown prompt_template {template_name!r}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Filtering (generate-mode only)
# ---------------------------------------------------------------------------

def _relabel_teacher_generation(raw: str, gold: str) -> str:
    m = ANSWER_RE.search(raw)
    prefix = raw[: m.start()].rstrip() if m else raw.rstrip()
    return f"{prefix}\n#### ANSWER: {gold}"


def apply_filter(record: dict[str, Any], mode: str) -> dict[str, Any] | None:
    gold = (record.get("gold_answer") or "").upper()
    predicted = (record.get("final_answer") or "").upper()

    if mode == "keep_all":
        return record
    if mode == "keep_correct":
        if not gold or not predicted or predicted != gold:
            return None
        return record
    if mode == "relabel":
        if not gold:
            return None
        new_record = dict(record)
        new_record["teacher_generation"] = _relabel_teacher_generation(
            record.get("teacher_generation", ""), gold,
        )
        new_record["final_answer"] = gold
        return new_record
    raise ValueError(f"Unknown filter mode: {mode!r}")


# ---------------------------------------------------------------------------
# Pool loading & sampling
# ---------------------------------------------------------------------------

def _load_pool(lang: str) -> list[dict[str, Any]]:
    """Load all rows for a language via MMLUPro, tagged with original index.

    The index is the row's position in the language-filtered dataset as
    returned by MMLUPro. This is stable across runs (JSONL read order is
    deterministic), so it can be used as a row identifier in correct_indices.
    """
    mmlupro = MMLUPro(language=lang, logger=LOGGER)
    unified = mmlupro.get_unified_dataset()
    rows = unified.to_pandas().to_dict("records")
    for idx, row in enumerate(rows):
        row["_idx"] = idx
    return rows


def _carve_val_indices(
    pool_size: int,
    val_target: int,
    rng: random.Random,
) -> tuple[set[int], list[int]]:
    """Pick `val_target` indices uniformly at random from [0, pool_size).

    Returns (val_indices_set, non_val_indices_list). Deterministic given rng.
    """
    if val_target <= 0:
        return set(), list(range(pool_size))
    if val_target >= pool_size:
        raise ValueError(
            f"val_target {val_target} >= pool size {pool_size}"
        )
    indices = list(range(pool_size))
    rng.shuffle(indices)
    val_set = set(indices[:val_target])
    non_val = [i for i in range(pool_size) if i not in val_set]
    return val_set, non_val


def _stratified_sample(
    rows: list[dict[str, Any]],
    target: int,
    subject_alpha: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Subject-stratified sample, largest-remainder allocation on counts^alpha."""
    df = pd.DataFrame(rows)
    if target >= len(df):
        return df.sample(
            frac=1, random_state=rng.randint(0, 2**31)
        ).to_dict("records")

    df["subject"] = df["subject"].fillna("__unknown__")
    counts = df["subject"].value_counts()

    weights = counts.astype(float) ** subject_alpha
    float_targets = weights / weights.sum() * target
    int_targets = float_targets.astype(int)
    remainder = target - int_targets.sum()
    if remainder > 0:
        fracs = float_targets - int_targets
        top = fracs.nlargest(remainder).index
        int_targets.loc[top] += 1

    seed = rng.randint(0, 2**31)
    parts, leftover = [], []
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
        pool = pd.concat(leftover).sample(
            frac=1, random_state=rng.randint(0, 2**31)
        )
        chosen = pd.concat([chosen, pool.iloc[:deficit]])

    return chosen.sample(
        frac=1, random_state=rng.randint(0, 2**31)
    ).to_dict("records")


# ---------------------------------------------------------------------------
# Teacher generation
# ---------------------------------------------------------------------------

def _run_teacher(
    rows: list[dict[str, Any]],
    teacher,
    tokenizer,
    prompt_template: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    label: str,
) -> tuple[list[str], list[str], list[str]]:
    """Build prompts, generate. Returns (instructions, prompt_strs, generations)."""
    if not rows:
        return [], [], []

    batch_messages = []
    instructions = []
    for row in rows:
        instruction = _build_instruction(row)
        batch_messages.append(format_teacher_prompt(
            instruction=instruction,
            language=row.get("language", ""),
            template_name=prompt_template,
        ))
        instructions.append(instruction)

    prompt_strings = [build_vllm_prompt(tokenizer, m) for m in batch_messages]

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
    LOGGER.info("[%s] Teacher generation finished in %.1fs",
                label, time.time() - t0)
    return instructions, prompt_strings, generations


# ---------------------------------------------------------------------------
# Probe mode
# ---------------------------------------------------------------------------

def run_probe_mode(args: argparse.Namespace) -> None:
    val_counts = _parse_num_samples(args.val_num_samples, "--val_num_samples")
    LOGGER.info("Probe mode. Val counts: %s",
                dict(zip(LANGUAGES, val_counts)))

    rng = random.Random(args.seed)

    val_rows_all: list[dict[str, Any]] = []
    probe_rows_all: list[dict[str, Any]] = []
    val_indices_by_lang: dict[str, list[int]] = {}
    pool_sizes: dict[str, int] = {}

    for lang, val_target in zip(LANGUAGES, val_counts):
        pool = _load_pool(lang)
        pool_sizes[lang] = len(pool)
        if not pool:
            LOGGER.warning("No rows for language %s; skipping", lang)
            val_indices_by_lang[lang] = []
            continue

        val_set, non_val = _carve_val_indices(
            pool_size=len(pool), val_target=val_target, rng=rng,
        )
        val_indices_by_lang[lang] = sorted(val_set)

        val_rows_all.extend(pool[i] for i in sorted(val_set))
        probe_rows_all.extend(pool[i] for i in non_val)

        LOGGER.info(
            "  %s: pool=%d, val=%d, probe=%d",
            lang, len(pool), len(val_set), len(non_val),
        )

    # Write val JSONL (held-out test set; no teacher generations).
    val_output_path = Path(args.val_output_file)
    val_output_path.parent.mkdir(parents=True, exist_ok=True)
    with val_output_path.open("w", encoding="utf-8") as fp:
        for row in val_rows_all:
            gold = (MMLUPro.get_answer_letter(row) or "").upper()[:1]
            fp.write(json.dumps({
                "question": row["question"],
                "options": list(row["options"]),
                "gold_answer": gold,
                "language": row["language"],
                "subject": row.get("subject"),
                "_idx": row["_idx"],
            }, ensure_ascii=False) + "\n")
    LOGGER.info("Wrote %d val rows to %s",
                len(val_rows_all), val_output_path)

    # Probe teacher on non-val pool.
    LOGGER.info("Loading teacher: %s", args.teacher_model)
    teacher, tokenizer = load_vllm_llm(
        model_id=args.teacher_model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
    )
    _, _, generations = _run_teacher(
        rows=probe_rows_all,
        teacher=teacher,
        tokenizer=tokenizer,
        prompt_template=args.prompt_template,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        label="probe",
    )

    # Aggregate correctness per language.
    correct_by_lang: dict[str, list[int]] = {lang: [] for lang in LANGUAGES}
    stats: dict[str, dict[str, int]] = {
        lang: {
            "pool_size": pool_sizes.get(lang, 0),
            "val": len(val_indices_by_lang.get(lang, [])),
            "probed": 0, "parsed_ok": 0, "correct": 0,
        }
        for lang in LANGUAGES
    }

    for row, gen in zip(probe_rows_all, generations):
        lang = row.get("language", "")
        if lang not in stats:
            continue
        stats[lang]["probed"] += 1
        parsed = parse_generation(gen)
        gold = (MMLUPro.get_answer_letter(row) or "").upper()[:1]
        if parsed["final_answer"]:
            stats[lang]["parsed_ok"] += 1
            if parsed["final_answer"] == gold:
                stats[lang]["correct"] += 1
                correct_by_lang[lang].append(row["_idx"])

    # Save correct indices + metadata.
    indices_path = Path(args.correct_indices_file)
    indices_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "teacher_model": args.teacher_model,
        "seed": args.seed,
        "prompt_template": args.prompt_template,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "val_indices": val_indices_by_lang,
        "correct_indices": {k: sorted(v) for k, v in correct_by_lang.items()},
        "stats": stats,
    }
    with indices_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    LOGGER.info("Wrote correct indices to %s", indices_path)

    LOGGER.info("Per-language probe summary:")
    for lang in LANGUAGES:
        s = stats[lang]
        acc = (s["correct"] / s["probed"] * 100) if s["probed"] else 0.0
        LOGGER.info(
            "  %s (%s): pool=%d val=%d probed=%d parsed_ok=%d "
            "correct=%d (%.1f%%)",
            lang, LANGUAGE_NAMES[lang],
            s["pool_size"], s["val"], s["probed"],
            s["parsed_ok"], s["correct"], acc,
        )


# ---------------------------------------------------------------------------
# Generate mode
# ---------------------------------------------------------------------------

def run_generate_mode(args: argparse.Namespace) -> None:
    train_counts = _parse_num_samples(args.num_samples, "--num_samples")
    total_requested = sum(train_counts)
    if total_requested > args.teacher_budget:
        raise ValueError(
            f"Total teacher calls {total_requested} exceeds budget "
            f"{args.teacher_budget}"
        )
    LOGGER.info(
        "Generate mode. Train counts: %s (total=%d, budget=%d)",
        dict(zip(LANGUAGES, train_counts)),
        total_requested, args.teacher_budget,
    )

    indices_path = Path(args.correct_indices_file)
    if not indices_path.exists():
        raise FileNotFoundError(
            f"correct_indices_file not found: {indices_path}. "
            "Run probe mode first."
        )
    with indices_path.open("r", encoding="utf-8") as fp:
        indices_data = json.load(fp)
    correct_by_lang = indices_data.get("correct_indices", {})
    LOGGER.info("Loaded correct indices from %s", indices_path)

    # Per-language: load pool, filter to correct indices, stratified sample.
    rng = random.Random(args.seed)
    sampled_all: list[dict[str, Any]] = []
    for lang, target in zip(LANGUAGES, train_counts):
        if target <= 0:
            continue
        correct_idx = set(correct_by_lang.get(lang, []))
        if not correct_idx:
            LOGGER.warning("No correct indices for %s; skipping", lang)
            continue

        pool = _load_pool(lang)
        filtered = [r for r in pool if r["_idx"] in correct_idx]
        LOGGER.info(
            "  %s: pool=%d, correct=%d, requested=%d",
            lang, len(pool), len(filtered), target,
        )
        if len(filtered) < target:
            LOGGER.warning(
                "  %s: only %d correct rows available, wanted %d",
                lang, len(filtered), target,
            )
        chosen = _stratified_sample(
            rows=filtered, target=target,
            subject_alpha=args.subject_alpha, rng=rng,
        )
        sampled_all.extend(chosen)
    rng.shuffle(sampled_all)
    LOGGER.info("Total sampled rows (teacher calls): %d", len(sampled_all))

    if len(sampled_all) > args.teacher_budget:
        # Belt-and-suspenders: per-lang caps should already enforce this.
        raise RuntimeError(
            f"Sampled {len(sampled_all)} > budget {args.teacher_budget}"
        )

    # Query teacher on the sampled rows (at temperature=0, these should
    # reproduce the correct answers observed in probe mode).
    LOGGER.info("Loading teacher: %s", args.teacher_model)
    teacher, tokenizer = load_vllm_llm(
        model_id=args.teacher_model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
    )
    instructions, prompt_strings, generations = _run_teacher(
        rows=sampled_all,
        teacher=teacher,
        tokenizer=tokenizer,
        prompt_template=args.prompt_template,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        label="generate",
    )

    # Apply filter and write train JSONL.
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        lang: {"requested": 0, "drawn": 0, "parsed_ok": 0,
               "correct": 0, "written": 0}
        for lang in LANGUAGES
    }
    for lang, req in zip(LANGUAGES, train_counts):
        stats[lang]["requested"] = req

    written = 0
    with output_path.open("w", encoding="utf-8") as fp:
        for row, instruction, prompt_str, gen in zip(
            sampled_all, instructions, prompt_strings, generations,
        ):
            lang = row.get("language", "")
            if lang in stats:
                stats[lang]["drawn"] += 1

            parsed = parse_generation(gen)
            gold = (MMLUPro.get_answer_letter(row) or "").upper()[:1]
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

    LOGGER.info("Wrote %d train rows to %s", written, output_path)
    LOGGER.info("Per-language generate summary:")
    for lang in LANGUAGES:
        s = stats[lang]
        acc = (s["correct"] / s["drawn"] * 100) if s["drawn"] else 0.0
        LOGGER.info(
            "  %s (%s): req=%d drawn=%d parsed_ok=%d "
            "correct=%d (%.1f%%) written=%d",
            lang, LANGUAGE_NAMES[lang],
            s["requested"], s["drawn"], s["parsed_ok"],
            s["correct"], acc, s["written"],
        )


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def _parse_num_samples(raw_value: str, arg_name: str) -> list[int]:
    parts = [p.strip() for p in raw_value.split(",") if p.strip()]
    if len(parts) != len(LANGUAGES):
        raise ValueError(
            f"{arg_name} must contain exactly 5 comma-separated integers "
            "for en,hindi,bengali,kannada,tamil"
        )
    try:
        counts = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"{arg_name} must contain only integers") from exc
    if any(c < 0 for c in counts):
        raise ValueError(f"{arg_name} values must be >= 0")
    return counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)

    if args.dataset_path:
        MMLUPro.LOCAL_DATASET_PATH = Path(args.dataset_path).resolve()
        LOGGER.info(
            "Overrode MMLUPro.LOCAL_DATASET_PATH = %s",
            MMLUPro.LOCAL_DATASET_PATH,
        )

    if args.mode == "probe":
        run_probe_mode(args)
    elif args.mode == "generate":
        run_generate_mode(args)
    else:  # pragma: no cover — argparse enforces choices
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()