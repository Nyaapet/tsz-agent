import json

import pytest

from tsz_agent.supervisor.studio_context import estimate, pack


def test_actual_deepseek_chat_tokens_include_roles_and_are_not_character_counts():
    # Reference token IDs from the pinned tokenizer for this non-thinking chat:
    # 0, 128799, 19923, 128803, 24313, 20072, 16562, 7958, 62773, 128804, 128822
    text = '{"question":"test"}'
    assert estimate("Hello", text, 0, False) == 11
    assert estimate("Hello", text, 0, True) > 11
    assert estimate("Hello", text, 2, False) >= 11 + 2048


@pytest.mark.parametrize("last, expected", [(43564, 943718), (43565, 943719)])
def test_threshold_is_inclusive_and_measures_the_final_serialized_input(last, expected):
    # Each 甲 has its own token in this tokenizer. The envelope here costs 154.
    history = [{"role": "assistant", "content": "甲" * 60000}] * 15 + [
        {"role": "user", "content": "甲" * last}
    ]
    context = {"history": history}
    result = pack("sys", context, 0, False)
    assert result.input_tokens == expected
    assert result.sent_tokens == estimate("sys", result.text, 0, False)
    if expected == 943718:
        assert result.sent_tokens == expected and json.loads(result.text) == context
    else:
        assert result.event()["compressed"] and result.sent_tokens <= 786432
        assert json.loads(result.text)["history"][-2:] == history[-2:]
    assert len(context["history"]) == 16 and "earlier_excerpts" not in context
