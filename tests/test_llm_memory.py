"""Focused tests for astroml.llm.memory (#1377)."""

from __future__ import annotations

import pytest

import astroml.llm.memory as memory_module
from astroml.llm.memory import ConversationMemory, ConversationSummarizer


@pytest.fixture()
def memory(monkeypatch: pytest.MonkeyPatch) -> ConversationMemory:
    """A ConversationMemory forced onto its in-process fallback store.

    Redis is an external service; forcing `redis = None` for the duration
    of the test keeps these tests deterministic and offline without
    touching a real Redis connection.
    """
    monkeypatch.setattr(memory_module, "redis", None)
    return ConversationMemory(ttl=60, max_messages=5, summarize_threshold_tokens=40, recent_verbatim=2)


class TestConversationSummarizer:
    def test_needs_summarization_false_under_threshold(self) -> None:
        summarizer = ConversationSummarizer(recent_verbatim=2, token_threshold=1000)
        messages = [{"role": "user", "content": "hi"}]
        assert summarizer.needs_summarization(messages) is False

    def test_needs_summarization_true_over_threshold(self) -> None:
        summarizer = ConversationSummarizer(recent_verbatim=2, token_threshold=5)
        messages = [{"role": "user", "content": "x" * 100}]
        assert summarizer.needs_summarization(messages) is True

    def test_summarize_returns_unchanged_when_below_recent_verbatim(self) -> None:
        summarizer = ConversationSummarizer(recent_verbatim=10, token_threshold=1)
        messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        result = summarizer.summarize(messages)
        assert result == messages

    def test_summarize_collapses_older_messages(self) -> None:
        summarizer = ConversationSummarizer(recent_verbatim=2, token_threshold=1)
        messages = [{"role": "user", "content": f"msg{i}"} for i in range(5)]
        result = summarizer.summarize(messages)

        # 3 older messages collapsed into one summary + 2 recent kept verbatim.
        assert len(result) == 3
        assert result[0]["role"] == "summary"
        assert "3 earlier messages" in result[0]["content"]
        assert result[1:] == messages[-2:]

    def test_summarize_truncates_summary_to_900_chars(self) -> None:
        summarizer = ConversationSummarizer(recent_verbatim=1, token_threshold=1)
        messages = [{"role": "user", "content": "x" * 100} for _ in range(20)]
        result = summarizer.summarize(messages)
        assert len(result[0]["content"]) <= 900


class TestConversationMemorySessionLifecycle:
    def test_create_session_returns_expected_shape(self, memory: ConversationMemory) -> None:
        meta = memory.create_session()
        assert set(meta) == {"id", "created_at", "turn_count", "is_summarized"}
        assert meta["turn_count"] == 0
        assert meta["is_summarized"] is False

    def test_get_session_returns_none_for_unknown_session(self, memory: ConversationMemory) -> None:
        assert memory.get_session("does-not-exist") is None

    def test_get_session_returns_created_metadata(self, memory: ConversationMemory) -> None:
        meta = memory.create_session()
        fetched = memory.get_session(meta["id"])
        assert fetched == meta

    def test_delete_session_returns_true_when_existed(self, memory: ConversationMemory) -> None:
        meta = memory.create_session()
        assert memory.delete_session(meta["id"]) is True
        assert memory.get_session(meta["id"]) is None

    def test_delete_session_returns_false_when_missing(self, memory: ConversationMemory) -> None:
        assert memory.delete_session("never-existed") is False


class TestConversationMemoryMessages:
    def test_get_messages_empty_for_unknown_session(self, memory: ConversationMemory) -> None:
        assert memory.get_messages("unknown") == []

    def test_add_message_appends_and_truncates_content(self, memory: ConversationMemory) -> None:
        meta = memory.create_session()
        memory.add_message(meta["id"], "user", "x" * 1000)

        messages = memory.get_messages(meta["id"])
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert len(messages[0]["content"]) == 900

    def test_add_message_increments_turn_count(self, memory: ConversationMemory) -> None:
        meta = memory.create_session()
        memory.add_message(meta["id"], "user", "hello")
        memory.add_message(meta["id"], "assistant", "hi there")

        updated = memory.get_session(meta["id"])
        assert updated["turn_count"] == 2

    def test_add_message_on_session_without_metadata_does_not_raise(
        self, memory: ConversationMemory
    ) -> None:
        # No create_session() call, so no metadata exists for this id.
        memory.add_message("orphan-session", "user", "hello")

        messages = memory.get_messages("orphan-session")
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "hello"
        assert "ts" in messages[0]


class TestConversationMemoryConsolidate:
    def test_consolidate_on_empty_session_is_a_noop(self, memory: ConversationMemory) -> None:
        meta = memory.create_session()
        memory.consolidate(meta["id"])
        assert memory.get_messages(meta["id"]) == []

    def test_consolidate_trims_to_max_messages(self, memory: ConversationMemory) -> None:
        meta = memory.create_session()
        for i in range(10):
            memory.add_message(meta["id"], "user", f"message {i}")

        memory.consolidate(meta["id"])

        messages = memory.get_messages(meta["id"])
        assert len(messages) <= memory.max_messages

    def test_consolidate_is_idempotent(self, memory: ConversationMemory) -> None:
        meta = memory.create_session()
        for i in range(10):
            memory.add_message(meta["id"], "user", f"message {i}")

        memory.consolidate(meta["id"])
        first_pass = memory.get_messages(meta["id"])

        memory.consolidate(meta["id"])
        second_pass = memory.get_messages(meta["id"])

        assert first_pass == second_pass

    def test_consolidate_marks_session_summarized_when_over_token_threshold(
        self, memory: ConversationMemory
    ) -> None:
        meta = memory.create_session()
        for i in range(10):
            memory.add_message(meta["id"], "user", "x" * 20)

        memory.consolidate(meta["id"])

        updated = memory.get_session(meta["id"])
        assert updated["is_summarized"] is True
