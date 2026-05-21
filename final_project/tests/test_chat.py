from __future__ import annotations

from final_project.gigavibe.chat import ChatHistory


def test_limit_message_keeps_recent_messages() -> None:
    history = ChatHistory(limit_message=2, limit_chars=None)

    _ = history.add_user_message('u1')
    _ = history.add_assistant_message('a1')
    _ = history.add_user_message('u2')

    assert [message.content for message in history.messages] == ['a1', 'u2']


def test_limit_chars_trims_long_new_message() -> None:
    history = ChatHistory(limit_message=None, limit_chars=4)

    _ = history.add_user_message('123456')

    assert [message.content for message in history.messages] == ['3456']


def test_limit_chars_removes_old_messages() -> None:
    history = ChatHistory(limit_message=None, limit_chars=5)

    _ = history.add_user_message('abc')
    _ = history.add_assistant_message('de')
    _ = history.add_user_message('xyz')

    assert [message.content for message in history.messages] == ['de', 'xyz']


def test_build_context_adds_system_prompt() -> None:
    history = ChatHistory(limit_message=None, limit_chars=None)
    _ = history.add_user_message('hello')

    context = history.build_context('system')

    assert context[0].role == 'system'
    assert context[0].content == 'system'
    assert context[1].content == 'hello'


def test_remove_last_user_message() -> None:
    history = ChatHistory(limit_message=None, limit_chars=None)
    _ = history.add_user_message('q')

    history.remove_last_user_message()

    assert history.messages == ()
