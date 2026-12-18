"""Tests for the HuggingFace LLM provider.

Resolves #1386: Validates construction, _generate_raw() (including token
usage tracking), get_token_usage(), stream(), embed() (including the
non-list fallback), and count_tokens(), mocking huggingface_hub's
InferenceClient so no network access or API key is required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from astroml.llm.providers.huggingface import HuggingFaceProvider


class TestHuggingFaceProviderInit:
    """Tests for construction."""

    def test_defaults(self):
        provider = HuggingFaceProvider(api_key="key")
        assert provider.api_key == "key"
        assert provider.model == "meta-llama/Llama-2-7b-chat-hf"
        assert provider.last_usage == {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        assert provider.fallback_providers == []

    def test_custom_model(self):
        provider = HuggingFaceProvider(api_key="key", model="custom-model")
        assert provider.model == "custom-model"


class TestHuggingFaceProviderGenerateRaw:
    """Tests for _generate_raw()."""

    def _fake_hub_module(self, text_result):
        fake_client = MagicMock()
        fake_client.text_generation.return_value = text_result
        fake_module = MagicMock()
        fake_module.InferenceClient.return_value = fake_client
        return fake_module, fake_client

    def test_returns_generated_text(self):
        provider = HuggingFaceProvider(api_key="key")
        fake_module, fake_client = self._fake_hub_module("hello back")
        with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
            result = provider._generate_raw("hello")
        assert result == "hello back"

    def test_uses_provider_model_by_default(self):
        provider = HuggingFaceProvider(api_key="key", model="my-model")
        fake_module, fake_client = self._fake_hub_module("text")
        with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
            provider._generate_raw("hello")
        _, kwargs = fake_module.InferenceClient.call_args
        assert kwargs["model"] == "my-model"

    def test_kwarg_model_overrides_provider_model(self):
        provider = HuggingFaceProvider(api_key="key", model="default-model")
        fake_module, fake_client = self._fake_hub_module("text")
        with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
            provider._generate_raw("hello", model="override-model")
        _, kwargs = fake_module.InferenceClient.call_args
        assert kwargs["model"] == "override-model"

    def test_tracks_token_usage_after_generation(self):
        provider = HuggingFaceProvider(api_key="key")
        fake_module, fake_client = self._fake_hub_module("1234567890123456")  # 16 chars -> 4 tokens
        with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
            provider._generate_raw("12345678")  # 8 chars -> 2 tokens
        assert provider.last_usage == {
            "prompt_tokens": 2,
            "completion_tokens": 4,
            "total_tokens": 6,
        }


class TestHuggingFaceProviderGetTokenUsage:
    """Tests for get_token_usage()."""

    def test_returns_last_usage(self):
        provider = HuggingFaceProvider(api_key="key")
        provider.last_usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        assert provider.get_token_usage() == {
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "total_tokens": 3,
        }


class TestHuggingFaceProviderStream:
    """Tests for stream()."""

    def test_yields_each_streamed_token(self):
        provider = HuggingFaceProvider(api_key="key")
        fake_client = MagicMock()
        fake_client.text_generation.return_value = iter(["a", "b", "c"])
        fake_module = MagicMock()
        fake_module.InferenceClient.return_value = fake_client
        with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
            result = list(provider.stream("hello"))
        assert result == ["a", "b", "c"]
        _, kwargs = fake_client.text_generation.call_args
        assert kwargs["stream"] is True


class TestHuggingFaceProviderEmbed:
    """Tests for embed()."""

    def test_returns_floats_for_list_response(self):
        provider = HuggingFaceProvider(api_key="key")
        fake_client = MagicMock()
        fake_client.feature_extraction.return_value = [1, 2, 3]
        fake_module = MagicMock()
        fake_module.InferenceClient.return_value = fake_client
        with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
            result = provider.embed("hello")
        assert result == [1.0, 2.0, 3.0]

    def test_returns_zero_vector_fallback_for_non_list_response(self):
        provider = HuggingFaceProvider(api_key="key")
        fake_client = MagicMock()
        fake_client.feature_extraction.return_value = "not-a-list"
        fake_module = MagicMock()
        fake_module.InferenceClient.return_value = fake_client
        with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
            result = provider.embed("hello")
        assert result == [0.0] * 384


class TestHuggingFaceProviderCountTokens:
    """Tests for count_tokens()."""

    def test_uses_four_chars_per_token_heuristic(self):
        provider = HuggingFaceProvider(api_key="key")
        assert provider.count_tokens("12345678") == 2

    def test_minimum_one_token_for_short_text(self):
        provider = HuggingFaceProvider(api_key="key")
        assert provider.count_tokens("hi") == 1

    def test_empty_string_still_counts_as_one_token(self):
        provider = HuggingFaceProvider(api_key="key")
        assert provider.count_tokens("") == 1
