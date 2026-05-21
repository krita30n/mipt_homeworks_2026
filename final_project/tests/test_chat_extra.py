from __future__ import annotations

from final_project.gigavibe.chat import ChatHistory


def test_build_context_without_system_prompt_returns_only_messages() -> None:
    history = ChatHistory(limit_message=None, limit_chars=None)
    _ = history.add_user_message('u')
    _ = history.add_assistant_message('a')

    context = history.build_context('')

    assert [message.role for message in context] == ['user', 'assistant']


def test_context_chars_reports_sum() -> None:
    history = ChatHistory(limit_message=None, limit_chars=None)
    _ = history.add_user_message('ab')
    _ = history.add_assistant_message('cde')

    assert history.context_chars() == 5


def test_remove_last_user_message_keeps_assistant_tail() -> None:
    history = ChatHistory(limit_message=None, limit_chars=None)
    _ = history.add_user_message('u')
    _ = history.add_assistant_message('a')

    history.remove_last_user_message()

    assert [message.content for message in history.messages] == ['u', 'a']
