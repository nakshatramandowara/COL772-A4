from __future__ import annotations
from typing import Iterable

import re
from vllm import LLM, SamplingParams


import json, logging
from pathlib import Path

MMLU_TEMPLATE = '''Answer the following multiple choice question. The last line of your response should be of the following format: '#### ANSWER: [LETTER]' (without quotes) where [LETTER] is one of {letters}. Think step by step before answering.

{question}

{choices}'''
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def format_mmlu(question, choices):
    choices_str = '\n'.join(
        f'({letter}) {choice}' for letter, choice in zip(LETTERS, choices)
    )
    return MMLU_TEMPLATE.format(question=question, choices=choices_str, letters=LETTERS[:len(choices)])


def build_vllm_prompt(tokenizer, messages):
    if hasattr(tokenizer, 'apply_chat_template'):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    rendered = []
    for message in messages:
        rendered.append(f"{message['role'].capitalize()}: {message['content']}")
    rendered.append('Assistant:')
    return '\n'.join(rendered)


def load_vllm_llm(model_id, tensor_parallel_size: int = 1, **kwargs):
    
    llm = LLM(
        model=model_id,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        **kwargs,
    )
    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


def prompt_vllm(
    llm,
    tokenizer,
    batch_messages: Iterable[list[dict]],
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    top_p: float = 1.0,
    use_tqdm: bool = True,
    n: int = 1, # ADDed N PARAMETER (Defaults to 1 so old code doesn't break),
    repetition_penalty: float = 1.0, # ADDED REPETITION PENALTY PARAMETER
):
    prompts = [build_vllm_prompt(tokenizer, messages) for messages in batch_messages]
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        n=n, # <--- 2. PASS N TO VLLM
        repetition_penalty=repetition_penalty, # <--- 3. PASS REPETITION PENALTY TO VLLM
    )
    outputs = llm.generate(prompts, sampling_params, use_tqdm=use_tqdm)
    
    # RETURN ALL GENERATIONS
 
    return [[out.text for out in output.outputs] for output in outputs]

# Single source of truth for language labels.
#
# - LANGUAGES_RAW: the labels as they appear in dataset.jsonl. Only used for
#   loading from MMLUPro; nothing else in this codebase should touch them.
# - LANGUAGES: the canonical/standardized labels. Use these everywhere.
# - LANGUAGE_CSV: canonical labels joined by ",", for help strings/errors.
# - normalize_language: maps any raw or canonical label to canonical form.
LANGUAGES_RAW = ["en", "hindi", "bengali", "kannada", "tamil"]
LANGUAGES = ["English", "Hindi", "Bengali", "Kannada", "Tamil"]
_RAW_TO_STANDARD = dict(zip(LANGUAGES_RAW, LANGUAGES))
_STANDARD_LOWER_TO_STANDARD = {s.lower(): s for s in LANGUAGES}
LANGUAGE_SET = set(LANGUAGES)
LANGUAGE_CSV = ",".join(LANGUAGES)


def normalize_language(value: str | None) -> str:
    """Map any raw dataset label or canonical label to canonical form."""
    if not value:
        return ""
    key = str(value).strip().lower()
    if not key:
        return ""
    if key in _RAW_TO_STANDARD:
        return _RAW_TO_STANDARD[key]
    if key in _STANDARD_LOWER_TO_STANDARD:
        return _STANDARD_LOWER_TO_STANDARD[key]
    return str(value).strip()


def parse_language_csv(raw: str, arg_name: str) -> set[str]:
    items = {normalize_language(part) for part in raw.split(",") if part.strip()}
    bad = sorted(item for item in items if item not in LANGUAGE_SET)
    if bad:
        raise ValueError(
            f"Unknown language(s) in {arg_name}: {bad}. "
            f"Expected values from: {LANGUAGE_CSV}"
        )
    return items


def setup_logger(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )
ANSWER_RE = re.compile(r"####\s*ANSWER\s*:\s*[\[\(]?\s*([A-J])", re.IGNORECASE)
ANSWER_PATTERNS = [
    ANSWER_RE,
    re.compile(r"(?:^|\n)\s*\**\s*ANSWER\s*:?\s*\**\s*[\[\(]?\s*([A-J])\b", re.IGNORECASE),
    re.compile(r"\bfinal\s+answer\s*:?\s*[\[\(]?\s*([A-J])\b", re.IGNORECASE),
    re.compile(r"\b(?:the\s+)?(?:correct\s+)?answer\s+is\s*:?\s*[\[\(]?\s*([A-J])\b", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*\(?\s*([A-J])\s*\)?\s*\}", re.IGNORECASE),
]
def extract_answer(text: str) -> str:
    for pat in ANSWER_PATTERNS:
        if matches := pat.findall(text):
            return matches[-1].upper()
    for line in reversed(text.strip().splitlines()):
        if m := re.fullmatch(r"[\[\(]?\s*([A-J])\s*[\]\)\.]?", line.strip()):
            return m.group(1).upper()
    return ""
def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]




