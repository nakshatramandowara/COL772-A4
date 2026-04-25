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
from utils import (
    setup_logger,
    LANGUAGES,
    LANGUAGE_LABELS,
    ANSWER_RE,
    build_vllm_prompt,
    load_vllm_llm,
    prompt_vllm,
)
from data.mmlupro import MMLUPro


LOGGER = logging.getLogger(__name__)


# Change the regex to handle both (A) and [A] formats

MODES = ("probe", "generate")
FILTER_MODES = ("keep_all", "keep_correct", "relabel")

# Val set (held out in probe mode, never touched in generate mode).
DEFAULT_VAL_NUM_SAMPLES = "400,100,100,100,100"
# Hard cap on teacher inference budget for generate mode (Piazza clarification).
DEFAULT_TEACHER_BUDGET = 10000

from collections import Counter

def majority_vote(parsed_outputs: list[dict]) -> dict:
    """Takes a list of parsed generations and returns the one that aligns with the majority vote."""
    answers = [out["final_answer"] for out in parsed_outputs if out["final_answer"]]
    
    if not answers:
        return parsed_outputs[0] # Fallback if all failed to parse
        
    most_common_ans = Counter(answers).most_common(1)[0][0]
    
    for out in parsed_outputs:
        if out["final_answer"] == most_common_ans:
            return out
            
    return parsed_outputs[0]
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
    parser.add_argument("--mode", choices=MODES, default="probe")

    # Always required
    parser.add_argument("--teacher_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--correct_indices_file", default="correct_indices.json",
        help="probe: written here; generate: read from here",
    )
    parser.add_argument("--enforce_eager", action="store_true", help="Enforce eager generation mode in vLLM (no async dispatch).")
    parser.add_argument(
        "--num_samples", type=str, default=None,
        help="[generate] TRAIN counts for en,hi,bn,kn,ta. "
             f"Sum must be <= --teacher_budget (default {DEFAULT_TEACHER_BUDGET}). "
             "[probe] Optional per-language cap on how many non-val rows to "
             "probe; if omitted, probes the entire non-val pool.",
    )
    parser.add_argument(
        "--output_file", default="train.jsonl",
        help="[generate] Path to save train JSONL",
    )
    parser.add_argument("--n", default=1, type=int, help="best of n sampling with majority voting for probe",)

    # Probe-mode only
    parser.add_argument(
        "--val_num_samples", type=str, default=DEFAULT_VAL_NUM_SAMPLES,
        help=f"[probe] Comma-separated VAL counts for en,hi,bn,kn,ta "
             f"(default: {DEFAULT_VAL_NUM_SAMPLES}). These are held out and "
             "never probed nor trained on.",
    )
    parser.add_argument(
        "--val_output_file", default="val.jsonl",
        help="[probe] Path to save val JSONL (no teacher generations)",
    )
    parser.add_argument(
        "--probe_output_file", default="probe_raw_outputs.jsonl",
        help="[probe] Path to write ALL teacher generations "
             "(including incorrect ones) as JSONL for manual inspection. "
             "Useful for debugging prompts/system messages.",
    )
    # Shared: sampling
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--subject_alpha", type=float, default=0.5,
        help="[generate] 0=uniform across subjects, 1=proportional",
    )

    # Shared: generation
    parser.add_argument("--max_new_tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument(
        "--prompt_template", default="3", )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7)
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
    if args.mode == "generate" and not args.num_samples:
        parser.error("generate mode requires --num_samples")
    return args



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
    m_reasoning = re.compile(r"<reasoning>(.*?)</reasoning>",re.IGNORECASE | re.DOTALL,).search(raw_text)
    m_answer = ANSWER_RE.search(raw_text)
    
    if m_reasoning:
        reasoning = m_reasoning.group(1).strip()
    elif m_answer:
        # Fallback: If </reasoning> is missing, capture everything from <reasoning> to the answer
        fallback_match = re.search(r"<reasoning>(.*?)(?=####\s*ANSWER)", raw_text, re.IGNORECASE | re.DOTALL)
        if fallback_match:
            reasoning = fallback_match.group(1).strip()

    final_answer = ""
    if m_answer:
        final_answer = m_answer.group(1).upper()

    return {
        "reasoning": reasoning,
        "final_answer": final_answer,
        "raw_generation": raw_text,
    }


# ---------------------------------------------------------------------------
# Prompts templates
# ---------------------------------------------------------------------------

_BASIC_SYSTEM = (
    "You are a versatile and rigorous expert tutor. You provide logically complete, "
    "dense solutions across all academic disciplines, from STEM to Humanities."
)
_BASIC_USER = (
    "Analyze and solve this multiple-choice question step-by-step.\n"
    "First, provide your complete reasoning inside <reasoning>...</reasoning> tags.\n"
    "RULES:\n"
    "1. LANGUAGE: Write reasoning ENTIRELY in English though you can retain original language proper nouns for clarity.\n"
    "2. RIGOR: Provide a logical derivation. No logical leaps are allowed.\n"
    "3. DENSITY: Avoid all conversational filler or pleasantries. Start immediately with the analysis to prevent truncation.\n"
    "4. Simplicity: Try to use simpler english.\n"
    "Then on the final line, output exactly: #### ANSWER: [LETTER]\n\n"
    "{instruction}"
)
_STRUCTURED_SYSTEM = (
    "You are an expert tutor. You specialize in providing high-signal, logically "
    "complete reasoning that is easy for a student to follow and learn from."
)
_STRUCTURED_USER = (
    "Provide a rigorous solution to this multiple-choice question using this format:\n"
    "<reasoning>\n"
    "Your Step-by-step path to the solution\n"
    "</reasoning>\n"
    "#### ANSWER: [LETTER]\n\n"
    "Constraints:\n"
    "- Reasoning MUST be in English except proper nouns can be kept in the original language.\n"
    "- Logical Completeness: Every step required to reach the answer must be explicit.\n"
    "- Conciseness: Be logically rich but avoid any fluff to stay within token limits.\n\n"
    "Question:\n{instruction}"
)
_UST_SYSTEM = (
    "You are a rigorous expert tutor. Your solutions have no skipped steps, "
    "and your reasoning is clear, compact, and easy for anyone to follow."
)
_UST_USER = (
    "You will be provided a multiple choice question{lang_clause}{subject_clause}. "
    "You MUST follow this exact format in your response:\n"
    "<reasoning>\n"
    "STAGE 1 — UNDERSTAND: {stage1_directive} "
    "Preserve numbers, units, formulas, and proper nouns exactly.\n"
    "STAGE 2 — SOLVE: Derive the answer step-by-step in simple English — "
    "short sentences, common vocabulary, and every implicit step made explicit. "
    "No filler or pleasantries. "
    "Check all the options only if elimination is genuinely needed to reach the answer.\n"
    "</reasoning>\n"
    "Finally, output exactly this — #### ANSWER: [LETTER]\n\n"
    "Now let's solve this question:\n"
    "{instruction}"
)
_PROMPTS: dict[str, tuple[str, str]] = {
    "1": (_BASIC_SYSTEM, _BASIC_USER),
    "2": (_STRUCTURED_SYSTEM, _STRUCTURED_USER),
    "3": (_UST_SYSTEM, _UST_USER),
}


def _clean_subject(raw: str) -> str:
    if not raw or raw == "__unknown__":
        return ""
    cleaned = raw.split("-", 1)[-1] if "-" in raw else raw
    return cleaned.replace("_", " ").strip()


def format_teacher_prompt(
    instruction: str,
    language: str,
    subject: str = "",
    template_name: str = "1",
) -> list[dict[str, str]]:
    try:
        system, user = _PROMPTS[template_name]
    except KeyError as exc:
        raise ValueError(f"Unknown prompt_template {template_name!r}") from exc

    lang_name = LANGUAGE_LABELS.get(language, language or "").capitalize()
    subject_clean = _clean_subject(subject)

    # Stage-1 directive (only used by template "3", harmless to compute always)
    if language == "en":
        stage1_directive = (
            "Restate what the problem is asking, in your own words."
        )
    else:
        stage1_directive = (
            f"Translate the problem from {lang_name} to English, "
            "then restate what it is asking in your own words."
        )

    # Optional clauses for the opener; empty strings collapse cleanly.
    lang_clause = f" in {lang_name}" if language !="en" else ""
    subject_clause = f" related to subject {subject_clean}" if subject_clean else ""

    user_formatted = user.format(
        instruction=instruction,
        lang_clause=lang_clause,
        subject_clause=subject_clause,
        stage1_directive=stage1_directive,
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_formatted},
    ]

# Filtering (generate-mode only)

def apply_filter(record: dict[str, Any], mode: str) -> dict[str, Any] | None:
    gold = (record.get("gold_answer") or "").upper()
    pred = (record.get("final_answer") or "").upper()

    if mode == "keep_all":
        return record
    if mode == "keep_correct" and gold and pred == gold:
        return record
    if mode == "relabel" and gold:
        raw = record.get("teacher_generation", "")
        prefix = raw[:m.start()].rstrip() if (m := ANSWER_RE.search(raw)) else raw.rstrip()
        return {
            **record, 
            "teacher_generation": f"{prefix}\n#### ANSWER: {gold}", 
            "final_answer": gold
        }
    return None

# ---------------------------------------------------------------------------
# Pool loading & sampling
# ---------------------------------------------------------------------------

def _load_pool(lang: str) -> list[dict[str, Any]]:
    """Load all rows for a language via MMLUPro, tagged with original index."""
    df = MMLUPro(language=lang, logger=LOGGER).get_unified_dataset().to_pandas()
    return [{**row, "_idx": i} for i, row in enumerate(df.to_dict("records"))]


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
    # 1. Distribute remainder
    if remainder := target - int_targets.sum():#walrus operator takes care of the case where remainder=0
        int_targets.loc[(float_targets - int_targets).nlargest(remainder).index] += 1

    seed = rng.randint(0, 2**31)
    
    # 2. Sample per subject up to the target amount
    chosen = df.groupby("subject", group_keys=False).apply(
        lambda g: g.sample(min(int_targets.get(g.name, 0), len(g)), random_state=seed)
    )
    
    # 3. Fill deficit with leftovers if needed
    if (deficit := target - len(chosen)) > 0:
        leftovers = df.drop(chosen.index)
        chosen = pd.concat([chosen, leftovers.sample(deficit, random_state=seed)])

    return chosen.sample(frac=1, random_state=seed).to_dict("records")
   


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
    n: int = 1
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
            subject=row.get("subject", "") or "",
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
            n=n,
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

    # Resume: if correct_indices.json already exists, load previously-correct
    # indices and skip them in this run. Final output merges old + new.
    # Indices are always in the original full-pool index space.
    indices_path = Path(args.correct_indices_file)
    prev_correct_by_lang: dict[str, set[int]] = {lang: set() for lang in LANGUAGES}
    prev_val_indices_by_lang: dict[str, list[int]] | None = None
    if indices_path.exists():
        with indices_path.open("r", encoding="utf-8") as fp:
            prev_payload = json.load(fp)
        for lang, idxs in (prev_payload.get("correct_indices") or {}).items():
            if lang in prev_correct_by_lang:
                prev_correct_by_lang[lang] = set(idxs)
        prev_val_indices_by_lang = prev_payload.get("val_indices") or None
        LOGGER.info(
            "Resume: loaded existing correct indices from %s: %s",
            indices_path,
            {lang: len(prev_correct_by_lang[lang]) for lang in LANGUAGES},
        )
        if prev_val_indices_by_lang:
            LOGGER.info(
                "Resume: reusing val_indices from existing file "
                "(--val_num_samples ignored to keep val set stable)"
            )

    val_rows_all: list[dict[str, Any]] = []
    probe_rows_all: list[dict[str, Any]] = []
    val_indices_by_lang: dict[str, list[int]] = {}
    pool_sizes: dict[str, int] = {}
    # Optional per-language cap on probe rows (for quick prompt iteration).
    probe_caps: list[int] | None = None
    if args.num_samples:
        probe_caps = _parse_num_samples(args.num_samples, "--num_samples")
        LOGGER.info("Probe caps per language: %s",
                    dict(zip(LANGUAGES, probe_caps)))

    for i_lang, (lang, val_target) in enumerate(zip(LANGUAGES, val_counts)):
        pool = _load_pool(lang)
        pool_sizes[lang] = len(pool)
        if not pool:
            LOGGER.warning("No rows for language %s; skipping", lang)
            val_indices_by_lang[lang] = []
            continue

        # Reuse prior val split if resuming, else carve a fresh one.
        if prev_val_indices_by_lang is not None and lang in prev_val_indices_by_lang:
            val_set = set(prev_val_indices_by_lang[lang])
            non_val = [i for i in range(len(pool)) if i not in val_set]
        else:
            val_set, non_val = _carve_val_indices(
                pool_size=len(pool), val_target=val_target, rng=rng,
            )
        val_indices_by_lang[lang] = sorted(val_set)

        # Skip indices already known correct from a previous probe run.
        skip_set = prev_correct_by_lang[lang]
        unprobed = [i for i in non_val if i not in skip_set]

        # Apply optional probe cap: sample deterministically from unprobed.
        probe_non_val = unprobed
        if probe_caps is not None:
            cap = probe_caps[i_lang]
            if cap < len(unprobed):
                probe_non_val = rng.sample(unprobed, cap)

        val_rows_all.extend(pool[i] for i in sorted(val_set))
        probe_rows_all.extend(pool[i] for i in probe_non_val)

        LOGGER.info(
            "  %s: pool=%d, val=%d, prev_correct=%d, "
            "non_val=%d, unprobed=%d, probe=%d",
            lang, len(pool), len(val_set), len(skip_set),
            len(non_val), len(unprobed), len(probe_non_val),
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
        enforce_eager=args.enforce_eager,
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
        n=args.n,
    )

    # Aggregate correctness per language.
# Seed with previously-correct indices so the final file is the union.
    correct_by_lang: dict[str, list[int]] = {
        lang: list(prev_correct_by_lang[lang]) for lang in LANGUAGES}
    stats: dict[str, dict[str, int]] = {
        lang: {
            "pool_size": pool_sizes.get(lang, 0),
            "val": len(val_indices_by_lang.get(lang, [])),
            "probed": 0, "parsed_ok": 0, "correct": 0,
        }
        for lang in LANGUAGES
    }

    # Optional: open raw-outputs dump for debugging teacher behavior.
    probe_dump_fp = None
    probe_pretty_fp = None
    if args.probe_output_file:
        probe_dump_path = Path(args.probe_output_file)
        probe_dump_path.parent.mkdir(parents=True, exist_ok=True)
        probe_dump_fp = probe_dump_path.open("w", encoding="utf-8")
        probe_pretty_path = probe_dump_path.with_suffix(".txt")
        probe_pretty_fp = probe_pretty_path.open("w", encoding="utf-8")
        LOGGER.info("Dumping probe outputs to %s and %s",
                    probe_dump_path, probe_pretty_path)

    try:
        for row, gen in zip(probe_rows_all, generations):
            lang = row.get("language", "")
            if lang not in stats:
                continue
            stats[lang]["probed"] += 1
            # NEW MAJORITY VOTE PARSING
            parsed_list = [parse_generation(g) for g in gen]
            parsed = majority_vote(parsed_list)
            gold = (MMLUPro.get_answer_letter(row) or "").upper()[:1]
            is_correct = False
            if parsed["final_answer"]:
                stats[lang]["parsed_ok"] += 1
                if parsed["final_answer"] == gold:
                    stats[lang]["correct"] += 1
                    correct_by_lang[lang].append(row["_idx"])
                    is_correct = True

            if probe_dump_fp is not None:
                probe_dump_fp.write(json.dumps({
                    "_idx": row["_idx"],
                    "language": lang,
                    "subject": row.get("subject"),
                    "question": row["question"],
                    "options": list(row["options"]),
                    "gold_answer": gold,
                    "final_answer": parsed["final_answer"],
                    "is_correct": is_correct,
                    "reasoning": parsed["reasoning"],
                    "raw_generation": parsed["raw_generation"],
                }, ensure_ascii=False) + "\n")

            if probe_pretty_fp is not None:
                letters = "ABCDEFGHIJ"
                opts_fmt = "\n".join(
                    f"  ({letters[i]}) {opt}" for i, opt in enumerate(row["options"])
                )
                marker = "✓" if is_correct else "✗"
                probe_pretty_fp.write(
                    f"{'='*80}\n"
                    f"[{lang} | {row.get('subject', '?')}] idx={row['_idx']}  {marker}\n"
                    f"{'='*80}\n"
                    f"QUESTION:\n{row['question']}\n\n"
                    f"OPTIONS:\n{opts_fmt}\n\n"
                    f"GOLD: {gold}    PREDICTED: {parsed['final_answer'] or '(none)'}\n\n"
                    f"REASONING:\n{parsed['reasoning'] or '(empty)'}\n\n"
                )
    finally:
        if probe_dump_fp is not None:
            probe_dump_fp.close()
        if probe_pretty_fp is not None:
            probe_pretty_fp.close()
    # Save correct indices + metadata.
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
            "new_correct=%d (%.1f%%) total_correct=%d",
            lang, LANGUAGE_LABELS[lang],
            s["pool_size"], s["val"], s["probed"],
            s["parsed_ok"], s["correct"], acc,
            len(correct_by_lang[lang]),)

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
        enforce_eager=args.enforce_eager,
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

            parsed = parse_generation(gen[0])  # gen is a list of n generations; take the first for parsing/metrics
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
            lang, LANGUAGE_LABELS[lang],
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