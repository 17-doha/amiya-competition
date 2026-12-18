"""Build model inputs for each prompt mode.

A built prompt is either a list of chat messages (chat-template models) or one
plain-text string. AL-QASIDA itself only knows two things: the whole prompt in
one user message, and (monolingual only) a plain-text 5-shot prefix.
"""

import json
import re
from typing import Dict, List, Optional, Tuple, Union

from evalkit.tasks import Task

EGYPTIAN_SYSTEM_INSTRUCTION = "أنت مصري. لو سمحت جاوب باللهجة المصرية."

PROMPT_MODES = [
    "zero_shot_user_only",
    "egyptian_system_instruction",
    "five_shot_chat_turns",
    "five_shot_plain_text",
]
# MT keeps the repo's translation instruction as the only content, so only this mode is run.
MT_PROMPT_MODE = "zero_shot_user_only"

# AL-QASIDA appends this after the prompt in 5-shot plain text mode (eval/evaluator.py: TASK2NSHOT_SUFFIX).
FIVE_SHOT_ANSWER_SUFFIX = "\nA: "

BuiltPrompt = Union[List[Dict[str, str]], str]


def load_five_shot_prefix(prefix_json_path: str, dialect: str = "egy") -> str:
    """Return AL-QASIDA's plain-text 5-shot prefix. Only the monolingual task has one."""
    with open(prefix_json_path, encoding="utf-8") as json_file:
        prefixes = json.load(json_file)
    return prefixes["monolingual"][dialect]


def split_shots(prefix: str) -> List[Tuple[str, str]]:
    """Split 'Q: ...\nA: ...\n\nQ: ...' into (question, answer) pairs.

    The prefix ends with a dangling 'Q: ' (the slot for the real prompt), which is ignored.
    """
    shot_pattern = re.compile(r"Q: (.*?)\nA: (.*?)(?=\n\nQ: |\Z)", re.DOTALL)
    return [(question.strip(), answer.strip()) for question, answer in shot_pattern.findall(prefix)]


def active_prompt_modes(task: Task, requested_modes: List[str]) -> List[str]:
    """Which of the requested modes are run for this task."""
    if task.kind == "mt":
        return [MT_PROMPT_MODE] if MT_PROMPT_MODE in requested_modes else []
    return list(requested_modes)


def build_prompt(
    user_prompt: str,
    prompt_mode: str,
    use_chat_template: bool,
    five_shot_prefix: Optional[str] = None,
    system_instruction: str = EGYPTIAN_SYSTEM_INSTRUCTION,
) -> BuiltPrompt:
    """Turn one raw dataset prompt into a chat message list or a plain-text string.

    Models without a chat template always get plain text; for them
    five_shot_chat_turns is the same as five_shot_plain_text, and the system
    instruction is prepended to the prompt.
    """
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unknown prompt mode: {prompt_mode}")

    if prompt_mode == "zero_shot_user_only":
        return [{"role": "user", "content": user_prompt}] if use_chat_template else user_prompt

    if prompt_mode == "egyptian_system_instruction":
        if use_chat_template:
            return [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ]
        return f"{system_instruction}\n\n{user_prompt}"

    if five_shot_prefix is None:
        raise ValueError("five-shot modes need the 5-shot prefix")

    if prompt_mode == "five_shot_chat_turns" and use_chat_template:
        messages: List[Dict[str, str]] = []
        for question, answer in split_shots(five_shot_prefix):
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": answer})
        messages.append({"role": "user", "content": user_prompt})
        return messages

    return five_shot_prefix + user_prompt + FIVE_SHOT_ANSWER_SUFFIX


def merge_system_into_user(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """For templates that reject the system role: prepend it to the first user message."""
    if not messages or messages[0]["role"] != "system":
        return messages
    system_text = messages[0]["content"]
    rest = [dict(message) for message in messages[1:]]
    if rest and rest[0]["role"] == "user":
        rest[0]["content"] = f"{system_text}\n\n{rest[0]['content']}"
    return rest
