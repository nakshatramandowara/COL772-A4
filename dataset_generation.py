from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from utils import (
    setup_logger,
    normalize_language,
    parse_language_csv,
    LANGUAGES,
    LANGUAGE_CSV,
    ANSWER_RE,
    build_vllm_prompt,
    load_vllm_llm,
    prompt_vllm,
    extract_answer,
)
from data.mmlupro import MMLUPro


LOGGER = logging.getLogger(__name__)

FILTER_MODES = ("keep_all", "keep_correct", "relabel")
DEFAULT_TEACHER_BUDGET = 10000


def majority_vote(parsed_outputs: list[dict]) -> dict:
    """Pick the parsed generation matching the most common final_answer."""
    answers = [out["final_answer"] for out in parsed_outputs if out["final_answer"]]
    if not answers:
        return parsed_outputs[0]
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
            "Build distillation corpus by sampling from pre-computed correct "
            "indices (correct_indices.json) and querying the teacher. "
            "Two-pass: greedy at T=0, then best-of-n at higher T on rows "
            "where the greedy pass got the answer wrong. Also materializes "
            "val.jsonl from val_indices stored in correct_indices.json."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Core
    parser.add_argument("--teacher_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--correct_indices_file", default="correct_indices.json")
    parser.add_argument("--num_samples", required=True,
        help=f"Comma-separated TRAIN counts for {LANGUAGE_CSV}. "
             f"Sum + retry budget must be <= --teacher_budget (default {DEFAULT_TEACHER_BUDGET}).")
    parser.add_argument("--output_file", default="train.jsonl")
    parser.add_argument("--val_output_file", default=None,
        help="Path to write val JSONL. Defaults to <output_file dir>/val.jsonl. "
             "Sourced from val_indices in --correct_indices_file (no teacher calls).")
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject_alpha", type=float, default=0.5,
        help="0=uniform across subjects, 1=proportional")

    # Generation (greedy first pass)
    parser.add_argument("--max_new_tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--prompt_template", default="3")

    # Retry pass for rows where greedy got it wrong
    parser.add_argument("--retry_n", type=int, default=1,
        help="Best-of-n samples on retry pass. 1 disables retries.")
    parser.add_argument("--retry_temperature", type=float, default=0.7)
    parser.add_argument("--retry_top_p", type=float, default=0.95)
    parser.add_argument("--retry_languages", default="Kannada,Tamil",
        help=f"Comma-separated languages eligible for retry. Empty = all.")
    parser.add_argument("--retry_min_agreement", type=int, default=2,
        help="Require at least this many of retry_n samples to agree on the "
             "majority answer for it to count. Else the row stays a failure.")

    # vLLM
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--enforce_eager", action="store_true")

    # Filter & budget
    parser.add_argument("--filter_mode", default="keep_correct", choices=FILTER_MODES)
    parser.add_argument("--teacher_budget", type=int, default=DEFAULT_TEACHER_BUDGET,
        help="Hard cap on total teacher calls (greedy + all retry samples).")

    parser.add_argument("--log_level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers: formatting & parsing
# ---------------------------------------------------------------------------

def _options_to_text(options: list[str]) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "\n".join(f"({letters[idx]}) {choice}" for idx, choice in enumerate(options))


def _build_instruction(row: dict[str, Any]) -> str:
    options = row["options"]
    if not isinstance(options, list):
        options = list(options)
    return f"{row['question']}\n\n{_options_to_text(options)}"

def parse_generation(raw_text: str) -> dict[str, str]:
    if raw_text.count("STAGE 1") > 2:
        return {"reasoning": "", "final_answer": "", "raw_generation": raw_text}
    
    m_answer = ANSWER_RE.search(raw_text)
    if not m_answer:
        return {"reasoning": "", "final_answer": "", "raw_generation": raw_text}
    
    final_answer = m_answer.group(1).upper()
    reasoning = raw_text[:m_answer.start()].strip()
    
    if not reasoning:
        return {"reasoning": "", "final_answer": "", "raw_generation": raw_text}
    
    return {"reasoning": reasoning, "final_answer": final_answer, "raw_generation": raw_text}
# ---------------------------------------------------------------------------
# Prompt templates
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
# _UST_USER = (
#     "You will be provided a multiple choice question{lang_clause}{subject_clause}. "
#     "You MUST follow this exact format in your response:\n"
#     "<reasoning>\n"
#     "STAGE 1 — UNDERSTAND: {stage1_directive} "
#     "Preserve numbers, units, formulas, and proper nouns exactly.\n"
#     "STAGE 2 — SOLVE: Derive the answer step-by-step in simple English — "
#     "short sentences, common vocabulary, and every implicit step made explicit. "
#     "No filler or pleasantries. "
#     "Check all the options only if elimination is genuinely needed to reach the answer.\n"
#     "</reasoning>\n"
#     "Finally, output exactly this — #### ANSWER: [LETTER]\n\n"
#     "Now let's solve this question:\n"
#     "{instruction}"
# )
_UST_USER = (
    "You will be provided a multiple choice question{lang_clause}{subject_clause}.\n"
    "Instructions:\n"
    "1. UNDERSTAND: {stage1_directive} Keep numbers/formulas exact.\n"
    "2. SOLVE: Use simple English, explicit steps, and no filler. Only evaluate options if needed.\n\n"
    "You MUST follow this exact format in your response:\n"
    "STAGE 1 — UNDERSTAND:\n"
    "[Your understanding here]\n\n"
    "STAGE 2 — SOLVE:\n"
    "[Your step-by-step solution here]\n\n"
    "Then on the last line, output exactly: #### ANSWER: [LETTER]\n\n"
    "Now let's solve this question:\n"
    "Question:\n{instruction}"
)
_MINIMAL_SYSTEM = (
    "You are an expert tutor solving multiple-choice questions."
)
_MINIMAL_USER = (
    "{instruction}\n\n"
    "Solve step by step. On the final line, output exactly: #### ANSWER: [LETTER]"
)
_PROMPTS: dict[str, tuple[str, str]] = {
    "1": (_BASIC_SYSTEM, _BASIC_USER),
    "2": (_STRUCTURED_SYSTEM, _STRUCTURED_USER),
    "3": (_UST_SYSTEM, _UST_USER),
    "4": (_MINIMAL_SYSTEM, _MINIMAL_USER),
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

    language = normalize_language(language)#clean it as dataset.jsonl has it in weird format
    subject_clean = _clean_subject(subject)

    if not language or language == "English":
        stage1_directive = "Restate what the problem is asking, in your own words."
    else:
        stage1_directive = (
            f"Translate the problem from {language} to English, "
            "then restate what it is asking in your own words."
        )

    lang_clause = f" in {language}" if language and language != "English" else ""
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
        return {**record, "teacher_generation": f"{prefix}\n#### ANSWER: {gold}", "final_answer": gold}
    return None


# ---------------------------------------------------------------------------
# Pool loading & sampling
# ---------------------------------------------------------------------------

def _load_pool(lang: str) -> list[dict[str, Any]]:
    df = MMLUPro(language=lang, logger=LOGGER).get_unified_dataset().to_pandas()
    return [{**row, "_idx": i} for i, row in enumerate(df.to_dict("records"))]


def _stratified_sample(
    rows: list[dict[str, Any]],
    target: int,
    subject_alpha: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    df = pd.DataFrame(rows)
    if target >= len(df):
        return df.sample(frac=1, random_state=rng.randint(0, 2**31)).to_dict("records")

    df["subject"] = df["subject"].fillna("__unknown__")
    counts = df["subject"].value_counts()
    weights = counts.astype(float) ** subject_alpha
    float_targets = weights / weights.sum() * target
    int_targets = float_targets.astype(int)
    if remainder := target - int_targets.sum():
        int_targets.loc[(float_targets - int_targets).nlargest(remainder).index] += 1

    seed = rng.randint(0, 2**31)
    chosen = df.groupby("subject", group_keys=False).apply(
        lambda g: g.sample(min(int_targets.get(g.name, 0), len(g)), random_state=seed)
    )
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
    n: int = 1,
) -> tuple[list[str], list[str], list[list[str]]]:
    """Returns (instructions, prompt_strings, generations).
    `generations[i]` is a list of n raw text outputs for row i."""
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

    LOGGER.info("[%s] Generating (rows=%d, n=%d, T=%.2f, max_new_tokens=%d)",
                label, len(batch_messages), n, temperature, max_new_tokens)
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
    LOGGER.info("[%s] Finished in %.1fs", label, time.time() - t0)
    return instructions, prompt_strings, generations


# ---------------------------------------------------------------------------
# Val split materialization
# ---------------------------------------------------------------------------

def _write_val_split(
    val_indices_by_lang: dict[str, list[int]],
    val_output_path: Path,
) -> int:
    """Materialize val.jsonl from per-language pool indices.

    Mirrors the probe-mode val format: question + options + gold_answer +
    language + subject + _idx. No teacher generation is run on val rows;
    the val set is held out and only used for student evaluation.
    """
    val_output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with val_output_path.open("w", encoding="utf-8") as fp:
        for lang in LANGUAGES:
            idxs = val_indices_by_lang.get(lang) or []
            if not idxs:
                continue
            pool = _load_pool(lang)
            idx_set = set(idxs)
            n_lang = 0
            for row in pool:
                if row["_idx"] not in idx_set:
                    continue
                gold = (MMLUPro.get_answer_letter(row) or "").upper()[:1]
                fp.write(json.dumps({
                    "question": row["question"],
                    "options": list(row["options"]),
                    "gold_answer": gold,
                    "language": normalize_language(row["language"]),
                    "subject": row.get("subject"),
                    "_idx": row["_idx"],
                }, ensure_ascii=False) + "\n")
                written += 1
                n_lang += 1
            LOGGER.info("  val[%s]: wrote %d rows", lang, n_lang)
    return written


# ---------------------------------------------------------------------------
# Generate
# ---------------------------------------------------------------------------

def _parse_lang_list(raw: str) -> set[str]:
    return parse_language_csv(raw, "--retry_languages")


def run_generate(args: argparse.Namespace) -> None:
    train_counts = _parse_num_samples(args.num_samples, "--num_samples")
    total_initial = sum(train_counts)
    retry_langs = _parse_lang_list(args.retry_languages) if args.retry_languages else set(LANGUAGES)

    # The greedy pass alone must fit in the budget. Retry budget is checked after
    # greedy completes, when we know the actual number of failures.
    if total_initial > args.teacher_budget:
        raise ValueError(
            f"Initial teacher calls {total_initial} already exceeds budget "
            f"{args.teacher_budget}. Reduce --num_samples."
        )

    LOGGER.info("Train counts: %s", dict(zip(LANGUAGES, train_counts)))
    LOGGER.info("Initial calls: %d. Budget: %d. Retry budget left after greedy: <= %d.",
                total_initial, args.teacher_budget, args.teacher_budget - total_initial)
    LOGGER.info("Retry eligible languages: %s (n=%d, T=%.2f, min_agreement=%d)",
                sorted(retry_langs), args.retry_n, args.retry_temperature, args.retry_min_agreement)

    # Load correct indices.
    indices_path = Path(args.correct_indices_file)
    if not indices_path.exists():
        raise FileNotFoundError(f"correct_indices_file not found: {indices_path}")
    with indices_path.open("r", encoding="utf-8") as fp:
        indices_data = json.load(fp)
    # correct_indices.json uses raw dataset labels ("en", "hindi", ...) — re-key
    # to canonical labels so the rest of this script speaks one language only.
    correct_by_lang = {
        normalize_language(k): v
        for k, v in (indices_data.get("correct_indices") or {}).items()
    }
    val_indices_by_lang = {
        normalize_language(k): v
        for k, v in (indices_data.get("val_indices") or {}).items()
    }
    LOGGER.info("Loaded correct indices from %s", indices_path)

    # Materialize val.jsonl from val_indices (carved out during probe; disjoint
    # from train by construction). No teacher calls -- val rows hold gold only.
    output_path = Path(args.output_file)
    val_output_path = (
        Path(args.val_output_file) if args.val_output_file
        else output_path.parent / "val.jsonl"
    )
    if val_indices_by_lang:
        n_val = _write_val_split(val_indices_by_lang, val_output_path)
        LOGGER.info("Wrote %d val rows to %s", n_val, val_output_path)
    else:
        LOGGER.warning(
            "No val_indices in %s; skipping val.jsonl. "
            "train_distill.py will fail unless val.jsonl is provided.",
            indices_path,
        )

    # Subject-stratified sampling per language.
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
        LOGGER.info("  %s: pool=%d, correct=%d, requested=%d",
                    lang, len(pool), len(filtered), target)
        if len(filtered) < target:
            LOGGER.warning("  %s: only %d correct rows available, wanted %d",
                          lang, len(filtered), target)
        chosen = _stratified_sample(
            rows=filtered, target=target,
            subject_alpha=args.subject_alpha, rng=rng,
        )
        sampled_all.extend(chosen)
    rng.shuffle(sampled_all)
    LOGGER.info("Total sampled rows: %d", len(sampled_all))

    # Load teacher.
    LOGGER.info("Loading teacher: %s", args.teacher_model)
    teacher, tokenizer = load_vllm_llm(
        model_id=args.teacher_model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
    )

    # Pass 1: greedy at T=0 over all rows.
    instructions, prompt_strings, gens_greedy = _run_teacher(
        rows=sampled_all,
        teacher=teacher,
        tokenizer=tokenizer,
        prompt_template=args.prompt_template,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        label="greedy",
        n=1,
    )
    teacher_calls = len(sampled_all)

    # Parse greedy outputs; identify rows to retry.
    parsed_greedy: list[dict] = []
    golds: list[str] = []
    retry_indices: list[int] = []
    for i, (row, gen) in enumerate(zip(sampled_all, gens_greedy)):
        parsed = parse_generation(gen[0])
        parsed_greedy.append(parsed)
        gold = (MMLUPro.get_answer_letter(row) or "").upper()[:1]
        golds.append(gold)
        lang = normalize_language(row.get("language", ""))
        is_correct = bool(parsed["final_answer"]) and parsed["final_answer"] == gold
        if not is_correct and lang in retry_langs and args.retry_n > 1:
            retry_indices.append(i)

    n_correct_greedy = sum(
        1 for i in range(len(parsed_greedy))
        if parsed_greedy[i]["final_answer"] == golds[i] and golds[i]
    )
    LOGGER.info("Greedy pass: %d/%d correct. Retry-eligible failures: %d",
                n_correct_greedy, len(sampled_all), len(retry_indices))

    # Pass 2: best-of-n at higher T on retry-eligible failures.
    parsed_final = list(parsed_greedy)

    if retry_indices and args.retry_n > 1:
        retry_rows = [sampled_all[i] for i in retry_indices]
        retry_extra_calls = len(retry_rows) * args.retry_n
        if teacher_calls + retry_extra_calls > args.teacher_budget:
            allowed = max(0, args.teacher_budget - teacher_calls)
            keep = allowed // args.retry_n
            LOGGER.warning(
                "Retry budget tight: %d failed rows * %d samples = %d calls, "
                "but only %d calls left in budget. Trimming retries to %d rows.",
                len(retry_rows), args.retry_n, retry_extra_calls, allowed, keep,
            )
            retry_rows = retry_rows[:keep]
            retry_indices = retry_indices[:keep]
            retry_extra_calls = len(retry_rows) * args.retry_n

        _, _, gens_retry = _run_teacher(
            rows=retry_rows, teacher=teacher, tokenizer=tokenizer,
            prompt_template=args.prompt_template,
            max_new_tokens=args.max_new_tokens,
            temperature=args.retry_temperature, top_p=args.retry_top_p,
            label="retry", n=args.retry_n,
        )
        teacher_calls += retry_extra_calls

        recovered = 0
        for orig_i, samples in zip(retry_indices, gens_retry):
            chosen = majority_vote([parse_generation(s) for s in samples])
            parsed_final[orig_i] = chosen
            if chosen["final_answer"] == golds[orig_i]:
                recovered += 1
        LOGGER.info("Retry pass: %d/%d rows recovered (now correct)",
                    recovered, len(retry_indices))

    LOGGER.info("Total teacher calls: %d / budget %d", teacher_calls, args.teacher_budget)

    # Write JSONL.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {lang: {"requested": 0, "drawn": 0, "parsed_ok": 0, "correct": 0, "written": 0}
             for lang in LANGUAGES}
    for lang, req in zip(LANGUAGES, train_counts):
        stats[lang]["requested"] = req

    written = 0
    with output_path.open("w", encoding="utf-8") as fp:
        for row, instruction, prompt_str, parsed, gold in zip(
            sampled_all, instructions, prompt_strings, parsed_final, golds,
        ):
            lang = normalize_language(row.get("language", ""))
            if lang in stats:
                stats[lang]["drawn"] += 1
                if parsed["final_answer"]:
                    stats[lang]["parsed_ok"] += 1
                    if parsed["final_answer"] == gold:
                        stats[lang]["correct"] += 1
            canonical = f"<reasoning>\n{parsed['reasoning']}\n</reasoning>\n#### ANSWER: {parsed['final_answer']}"
            record = {
                "question": instruction,
                "reasoning": parsed["reasoning"],
                "final_answer": parsed["final_answer"],
                "gold_answer": gold,
                "language": lang,
                "subject": row.get("subject"),
                "prompt": prompt_str,
                "teacher_generation": canonical,
            }
            filtered = apply_filter(record, mode=args.filter_mode)
            if filtered is None:
                continue
            fp.write(json.dumps(filtered, ensure_ascii=False) + "\n")
            written += 1
            if lang in stats:
                stats[lang]["written"] += 1

    LOGGER.info("Wrote %d train rows to %s", written, output_path)
    
        # Debug: dump rows where parsing failed
    parse_failed = [
        (row, parsed) for row, parsed in zip(sampled_all, parsed_final)
        if not parsed["final_answer"]
    ]
    if parse_failed:
        LOGGER.warning("=== %d rows had unparseable final_answer ===", len(parse_failed))
        debug_path = output_path.parent / "parse_failures.jsonl"
        with debug_path.open("w", encoding="utf-8") as fp:
            for row, parsed in parse_failed:
                fp.write(json.dumps({
                    "language": normalize_language(row.get("language", "")),
                    "subject": row.get("subject"),
                    "question": row["question"][:200],
                    "gold_answer": (MMLUPro.get_answer_letter(row) or "").upper()[:1],
                    "raw_generation_tail": parsed["raw_generation"][-500:],
                    "raw_generation_length": len(parsed["raw_generation"]),
                }, ensure_ascii=False) + "\n")
        LOGGER.warning("Wrote parse failures to %s", debug_path)
        LOGGER.info("Per-language summary:")
        for lang in LANGUAGES:
            s = stats[lang]
            acc = (s["correct"] / s["drawn"] * 100) if s["drawn"] else 0.0
            LOGGER.info("  %s: req=%d drawn=%d parsed_ok=%d correct=%d (%.1f%%) written=%d",
                        lang,
                        s["requested"], s["drawn"], s["parsed_ok"],
                        s["correct"], acc, s["written"])
            


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def _parse_num_samples(raw_value: str, arg_name: str) -> list[int]:
    parts = [p.strip() for p in raw_value.split(",") if p.strip()]
    if len(parts) != len(LANGUAGES):
        raise ValueError(f"{arg_name} must contain exactly 5 comma-separated integers "
                        f"for {LANGUAGE_CSV}")
    try:
        counts = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"{arg_name} must contain only integers") from exc
    if any(c < 0 for c in counts):
        raise ValueError(f"{arg_name} values must be >= 0")
    return counts


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)
    if args.dataset_path:
        MMLUPro.LOCAL_DATASET_PATH = Path(args.dataset_path).resolve()
        LOGGER.info("Overrode MMLUPro.LOCAL_DATASET_PATH = %s", MMLUPro.LOCAL_DATASET_PATH)
    run_generate(args)


if __name__ == "__main__":
    main()