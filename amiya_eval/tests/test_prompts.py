import os

from evalkit.prompts import (
    EGYPTIAN_SYSTEM_INSTRUCTION,
    active_prompt_modes,
    build_prompt,
    load_five_shot_prefix,
    merge_system_into_user,
    split_shots,
)
from evalkit.tasks import TASKS_BY_ID

PREFIX_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "alqasida_5shot_prefixes.json")
PREFIX = load_five_shot_prefix(PREFIX_PATH)


def test_split_shots_finds_five_pairs():
    shots = split_shots(PREFIX)
    assert len(shots) == 5
    assert all(question and answer for question, answer in shots)


def test_zero_shot():
    assert build_prompt("hello", "zero_shot_user_only", True) == [{"role": "user", "content": "hello"}]
    assert build_prompt("hello", "zero_shot_user_only", False) == "hello"


def test_system_instruction_chat_and_plain():
    chat = build_prompt("hello", "egyptian_system_instruction", True)
    assert chat[0] == {"role": "system", "content": EGYPTIAN_SYSTEM_INSTRUCTION}
    plain = build_prompt("hello", "egyptian_system_instruction", False)
    assert plain.startswith(EGYPTIAN_SYSTEM_INSTRUCTION) and plain.endswith("hello")
    merged = merge_system_into_user(chat)
    assert len(merged) == 1 and merged[0]["content"].startswith(EGYPTIAN_SYSTEM_INSTRUCTION)


def test_five_shot_chat_turns_alternate():
    messages = build_prompt("hello", "five_shot_chat_turns", True, PREFIX)
    assert len(messages) == 11
    assert [m["role"] for m in messages] == ["user", "assistant"] * 5 + ["user"]
    assert messages[-1]["content"] == "hello"


def test_five_shot_plain_text_matches_alqasida_format():
    text = build_prompt("hello", "five_shot_plain_text", True, PREFIX)
    assert text == PREFIX + "hello" + "\nA: "


def test_mt_only_runs_zero_shot():
    mt_task = TASKS_BY_ID["mt_flores_eng-egy"]
    assert active_prompt_modes(mt_task, ["zero_shot_user_only", "five_shot_plain_text"]) == ["zero_shot_user_only"]
