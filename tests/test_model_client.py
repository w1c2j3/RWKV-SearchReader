from __future__ import annotations

import json

import requests

from rwkv_search_reader.model_client import OpenAICompatibleClient


class FakeResponse:
    status_code = 200
    content = json.dumps({"choices": [{"text": "answer"}]}).encode()
    text = content.decode()


def test_completion_payload_never_contains_tools() -> None:
    client = OpenAICompatibleClient(
        base_url="http://model.test/v1",
        api_key="secret",
        model="rwkv",
        timeout_seconds=10,
    )
    captured = {}

    def post(url, **kwargs):
        captured.update({"url": url, **kwargs})
        return FakeResponse()

    client.session.post = post
    answer = client.completion(
        system="read evidence",
        user="question",
        max_tokens=128,
        temperature=0.1,
        stage="read",
    )

    assert answer == "answer"
    assert captured["url"].endswith("/v1/completions")
    assert "tools" not in captured["json"]
    assert "tool_choice" not in captured["json"]
    assert captured["json"]["prompt"].endswith("Assistant: <think></think>")


def test_completion_uses_complete_empty_think_prefill() -> None:
    client = OpenAICompatibleClient(
        base_url="http://model.test/v1",
        api_key="secret",
        model="rwkv",
        timeout_seconds=10,
    )
    response = FakeResponse()
    response.content = json.dumps({"choices": [{"text": "public answer"}]}).encode()
    response.text = response.content.decode()
    client.session.post = lambda *args, **kwargs: response

    answer = client.completion(
        system="read evidence",
        user="question",
        max_tokens=128,
        temperature=0.1,
        stage="read",
    )

    assert answer == "public answer"


def test_completion_omits_empty_system_turn() -> None:
    client = OpenAICompatibleClient(
        base_url="http://model.test/v1",
        api_key="secret",
        model="rwkv",
        timeout_seconds=10,
    )
    captured = {}

    def post(url, **kwargs):
        captured.update(kwargs)
        return FakeResponse()

    client.session.post = post
    client.completion(
        system="",
        user="网页正文\n\n总结以上网页内容。",
        max_tokens=1024,
        temperature=0.1,
        stage="summarize",
    )

    assert captured["json"]["prompt"] == (
        "User: 网页正文\n\n总结以上网页内容。\n\nAssistant: <think></think>"
    )


def test_chat_omits_empty_system_message() -> None:
    client = OpenAICompatibleClient(
        base_url="http://model.test/v1",
        api_key="secret",
        model="rwkv",
        timeout_seconds=10,
    )
    captured = {}

    def post(url, **kwargs):
        captured.update(kwargs)
        return FakeResponse()

    client.session.post = post
    client.chat(
        system="",
        user="question",
        max_tokens=128,
        temperature=0.1,
        stage="read",
    )

    assert captured["json"]["messages"] == [
        {"role": "user", "content": "question"}
    ]


def test_client_preserves_optional_access_headers() -> None:
    client = OpenAICompatibleClient(
        base_url="https://model.test/v1",
        api_key="local",
        model="rwkv",
        timeout_seconds=10,
        extra_headers={
            "CF-Access-Client-Id": "test-id",
            "CF-Access-Client-Secret": "test-secret",
        },
    )

    assert client.headers == {
        "Authorization": "Bearer local",
        "Content-Type": "application/json",
        "CF-Access-Client-Id": "test-id",
        "CF-Access-Client-Secret": "test-secret",
    }


def test_model_connection_is_retried_after_a_transient_tunnel_failure(monkeypatch) -> None:
    client = OpenAICompatibleClient(
        base_url="http://model.test/v1",
        api_key="secret",
        model="rwkv",
        timeout_seconds=10,
    )
    calls = 0

    def post(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise requests.ConnectionError("tunnel reconnecting")
        return FakeResponse()

    monkeypatch.setattr("rwkv_search_reader.model_client.time.sleep", lambda _: None)
    client.session.post = post

    answer = client.completion(
        system="",
        user="question",
        max_tokens=32,
        temperature=0.1,
        stage="read",
    )

    assert answer == "answer"
    assert calls == 2


def test_stream_answer_surfaces_http_400_body_and_uses_openai_stop_limit() -> None:
    import pytest
    from rwkv_search_reader.models import SearchReaderError

    client = OpenAICompatibleClient(
        base_url="http://openai-compat.test/v1",
        api_key="secret",
        model="rwkv7-g1n-7.2b-20261212-ctx65536",
        timeout_seconds=10,
    )
    captured = {}

    class ErrorStreamResp:
        status_code = 400
        headers = {"Content-Type": "application/json"}
        text = '{"error":{"message":"max_tokens is too large for context window"}}'

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs["json"]
        return ErrorStreamResp()

    client.session.post = post

    with pytest.raises(SearchReaderError) as exc_info:
        list(
            client.stream_answer(
                user="Translate this sentence",
                max_tokens=2048,
                temperature=0.1,
                stage="finalize",
                protocol="completions",
            )
        )

    assert "model HTTP 400" in str(exc_info.value)
    assert "max_tokens is too large for context window" in str(exc_info.value)
    assert captured["url"].endswith("/v1/completions")
    assert len(captured["json"]["stop"]) <= 4


def test_stream_answer_forwards_reasoning_deltas_on_lightning() -> None:
    client = OpenAICompatibleClient(
        base_url="http://lightning-think-stream.test/v1",
        api_key="secret",
        model="rwkv7-g1n-7.2b-20261212-ctx65536",
        timeout_seconds=10,
    )

    class StreamResp:
        status_code = 200
        headers = {"Content-Type": "text/event-stream"}
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def iter_lines(self, **kwargs):
            del kwargs
            yield b'data: {"id":"req-1","choices":[{"delta":{"content":">\\nCheck intent"},"finish_reason":null,"index":0}]}'
            yield b'data: {"id":"req-1","choices":[{"delta":{"content":"</think>\\nPlease check tomorrow\'s weather."},"finish_reason":null,"index":0}]}'
            yield b'data: {"id":"req-1","choices":[{"delta":{},"finish_reason":"stop","index":0,"matched_stop":"<EOD>"}]}'
            yield b"data: [DONE]"

    captured = {}

    def post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs["json"]
        return StreamResp()

    client.session.post = post
    reasoning: list[str] = []
    deltas = list(
        client.stream_answer(
            user="Translate",
            max_tokens=4090,
            temperature=0.3,
            stage="direct",
            protocol="lightning",
            thinking=True,
            on_reasoning_delta=reasoning.append,
        )
    )

    assert "".join(deltas) == "Please check tomorrow's weather."
    assert "Check intent" in "".join(reasoning)
    assert captured["json"]["max_tokens"] == 4096
