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
    # Some environments (including certain hosted notebooks) can fail vLLM
    # platform auto-detection, yielding a None device_type. Set device explicitly.
    if kwargs.get("device") in (None, "auto"):
        try:
            import torch

            kwargs["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            # Keep behavior predictable even if torch import probing fails.
            kwargs["device"] = "cuda"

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

LANGUAGES = ["en", "hindi", "bengali", "kannada", "tamil"]
LANGUAGE_LABELS = {
    "en": "English",
    "hindi": "Hindi",
    "bengali": "Bengali",
    "kannada": "Kannada",
    "tamil": "Tamil",
}
def setup_logger(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )
ANSWER_RE = re.compile(r"####\s*ANSWER\s*:\s*[\[\(]?\s*([A-J])", re.IGNORECASE)

def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]




