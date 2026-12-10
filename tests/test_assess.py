import importlib.util
import json
from types import SimpleNamespace

import httpx
import pytest

from paperpulse.config import LLM as LLMConfig
from paperpulse.config import Profile
from paperpulse.llm import (
    AnthropicLLM,
    GroqLLM,
    LLMUnavailable,
    OllamaLLM,
    create_llm,
    wake_if_needed,
)
from paperpulse.models import Assessment
from paperpulse.ranking.assess import (
    MAX_ABSTRACT_CHARS,
    assess_papers,
    build_system_prompt,
    build_user_prompt,
    cache_key,
)
from tests.conftest import FakeLLM, make_paper

PROFILE = Profile(topics=["FHIR"], preferences="Prefer original research.")
VALID = {"study_type": "original_research", "rationale": "Solid.", "relevance": 4}


def test_system_prompt_lists_topics_and_preferences():
    prompt = build_system_prompt(PROFILE)
    assert "- FHIR" in prompt
    assert "Prefer original research." in prompt
    assert "preferences" not in build_system_prompt(Profile(topics=["FHIR"]))


def test_user_prompt_truncates_long_abstracts():
    paper = make_paper(1, abstract="x" * (MAX_ABSTRACT_CHARS + 500), publication_types=["Review"])
    prompt = build_user_prompt(paper)
    assert "Publication types: Review" in prompt
    assert prompt.count("x") == MAX_ABSTRACT_CHARS


def test_assessments_are_cached(store):
    store.upsert_papers([make_paper(1)])
    llm = FakeLLM({"Paper 1": 4})
    first = assess_papers(store, llm, PROFILE, [make_paper(1)])
    second = assess_papers(store, llm, PROFILE, [make_paper(1)])
    assert first == second
    assert len(llm.calls) == 1


def test_changing_the_profile_invalidates_the_cache(store):
    store.upsert_papers([make_paper(1)])
    llm = FakeLLM()
    assess_papers(store, llm, PROFILE, [make_paper(1)])
    assess_papers(store, llm, Profile(topics=["FHIR", "NLP"]), [make_paper(1)])
    assert len(llm.calls) == 2
    assert cache_key(llm, PROFILE) != cache_key(llm, Profile(topics=["FHIR"]))


def test_invalid_response_is_retried_once(store):
    store.upsert_papers([make_paper(1)])
    llm = FakeLLM(responses=iter([{"relevance": 9}, VALID]))
    assert assess_papers(store, llm, PROFILE, [make_paper(1)]) == {"pmid:1": Assessment(**VALID)}


def test_paper_is_skipped_after_two_invalid_responses(store):
    store.upsert_papers([make_paper(1), make_paper(2)])
    llm = FakeLLM(responses=iter([{}, {}, VALID]))
    result = assess_papers(store, llm, PROFILE, [make_paper(1), make_paper(2)])
    assert list(result) == ["pmid:2"]


def test_unavailable_llm_propagates(store):
    store.upsert_papers([make_paper(1)])
    llm = FakeLLM(responses=iter([LLMUnavailable("down")]))
    with pytest.raises(LLMUnavailable):
        assess_papers(store, llm, PROFILE, [make_paper(1)])


def _ollama(handler) -> OllamaLLM:
    return OllamaLLM(
        "llama3.2",
        "http://ollama:11434/",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_ollama_sends_schema_and_parses_content():
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(VALID)}})

    result = _ollama(handler).complete("sys", "user", Assessment)
    assert result == Assessment(**VALID)
    assert sent["format"] == Assessment.model_json_schema()
    assert sent["options"] == {"temperature": 0, "num_predict": OllamaLLM.MAX_OUTPUT_TOKENS}
    assert "think" not in sent  # unset: the model's own default
    assert [m["role"] for m in sent["messages"]] == ["system", "user"]


def test_ollama_missing_model_is_unavailable():
    with pytest.raises(LLMUnavailable, match="ollama pull"):
        _ollama(lambda _: httpx.Response(404)).complete("s", "u", Assessment)


def test_ollama_connection_error_is_unavailable():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMUnavailable):
        _ollama(handler).complete("s", "u", Assessment)


requires_anthropic = pytest.mark.skipif(
    importlib.util.find_spec("anthropic") is None,
    reason="optional dependency: uv sync --extra anthropic",
)


class FakeAnthropicClient:
    """Stands in for anthropic.Anthropic(); records the request and returns a canned response."""

    def __init__(self, response=None, error=None):
        self.kwargs = None
        self.response, self.error = response, error
        self.beta = self
        self.messages = self

    def parse(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def _parsed(stop_reason="end_turn", parsed=None):
    return SimpleNamespace(stop_reason=stop_reason, parsed_output=parsed)


@requires_anthropic
def test_anthropic_requests_structured_output_with_fallback():
    client = FakeAnthropicClient(_parsed(parsed=Assessment(**VALID)))
    llm = AnthropicLLM("claude-opus-5-5", "low", client=client)

    assert llm.complete("sys", "user", Assessment) == Assessment(**VALID)
    assert client.kwargs["output_format"] is Assessment
    assert client.kwargs["output_config"] == {"effort": "low"}
    assert client.kwargs["system"] == "sys"
    assert client.kwargs["fallbacks"] == "default"
    assert client.kwargs["betas"] == ["server-side-fallback-2026-07-01"]


@requires_anthropic
def test_anthropic_refusal_is_a_bad_response_not_an_outage():
    llm = AnthropicLLM("m", "low", client=FakeAnthropicClient(_parsed("refusal")))
    with pytest.raises(ValueError, match="declined"):
        llm.complete("s", "u", Assessment)


@requires_anthropic
def test_anthropic_connection_error_is_unavailable():
    import anthropic
    import httpx2

    error = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com")
    )
    llm = AnthropicLLM("m", "low", client=FakeAnthropicClient(error=error))
    with pytest.raises(LLMUnavailable):
        llm.complete("s", "u", Assessment)


def test_provider_defaults():
    assert LLMConfig().resolved_model == "mistral"
    assert LLMConfig(provider="anthropic").resolved_model == "claude-opus-5-5"
    assert LLMConfig(provider="anthropic", model="claude-haiku-4-5").resolved_model == (
        "claude-haiku-4-5"
    )
    assert isinstance(create_llm(LLMConfig()), OllamaLLM)


@pytest.mark.parametrize(
    "handler, message",
    [
        (
            lambda _: httpx.Response(
                200, json={"done_reason": "length", "message": {"content": "{"}}
            ),
            "output limit",
        ),
        (lambda _: httpx.Response(500), "HTTP 500"),
    ],
)
def test_ollama_runaway_or_failed_answers_are_bad_responses(handler, message):
    with pytest.raises(ValueError, match=message):
        _ollama(handler).complete("s", "u", Assessment)


def test_ollama_timeout_is_a_bad_response_not_an_outage():
    def handler(request):
        raise httpx.ReadTimeout("stuck")

    with pytest.raises(ValueError, match="timed out") as excinfo:
        _ollama(handler).complete("s", "u", Assessment)
    assert not isinstance(excinfo.value, LLMUnavailable)


def test_a_stuck_paper_is_skipped_and_the_rest_assessed(store):
    store.upsert_papers([make_paper(1), make_paper(2)])
    llm = FakeLLM(responses=iter([ValueError("timed out"), ValueError("timed out"), VALID]))
    assert list(assess_papers(store, llm, PROFILE, [make_paper(1), make_paper(2)])) == ["pmid:2"]


def _server(states):
    """A fake Ollama that answers /api/version according to successive states (True = up)."""
    states = iter(states)

    def handler(request):
        if next(states):
            return httpx.Response(200, json={"version": "test"})
        raise httpx.ConnectError("asleep")

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_wake_does_nothing_when_the_server_answers():
    calls = []
    config = LLMConfig(base_url="http://srv:11434", wake_command="wakeonlan aa:bb")
    assert wake_if_needed(config, client=_server([True]), run=lambda *a, **k: calls.append(a))
    assert calls == []


def test_wake_runs_the_command_and_waits_for_the_server():
    calls = []
    config = LLMConfig(base_url="http://srv:11434", wake_command="wakeonlan aa:bb:cc")
    awake = wake_if_needed(
        config,
        client=_server([False, False, False, True]),
        run=lambda cmd, **k: calls.append(cmd),
        sleep=lambda _: None,
    )
    assert awake and calls == [["wakeonlan", "aa:bb:cc"]]


def test_wake_gives_up_after_the_timeout_or_without_a_command():
    config = LLMConfig(base_url="http://srv:11434", wake_command="wakeonlan x", wake_timeout=10)
    asleep = _server([False] * 10)
    assert not wake_if_needed(config, client=asleep, run=lambda *a, **k: None, sleep=lambda _: None)
    assert not wake_if_needed(LLMConfig(base_url="http://srv:11434"), client=_server([False]))
    assert wake_if_needed(LLMConfig(provider="anthropic"))


def _groq(handler, api_key="gsk_test", sleeps=None):
    return GroqLLM(
        "openai/gpt-oss-120b",
        "low",
        api_key=api_key,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=(sleeps.append if sleeps is not None else lambda _: None),
    )


def _groq_answer(content=VALID, finish_reason="stop"):
    return httpx.Response(
        200,
        json={
            "choices": [
                {"finish_reason": finish_reason, "message": {"content": json.dumps(content)}}
            ]
        },
    )


def test_groq_sends_a_strict_schema_and_low_reasoning_effort():
    sent = {}

    def handler(request):
        sent["auth"] = request.headers["authorization"]
        sent.update(json.loads(request.content))
        return _groq_answer()

    assert _groq(handler).complete("sys", "user", Assessment) == Assessment(**VALID)
    assert sent["auth"] == "Bearer gsk_test"
    fmt = sent["response_format"]["json_schema"]
    assert fmt["strict"] is True and fmt["name"] == "Assessment"
    assert fmt["schema"]["additionalProperties"] is False
    assert fmt["schema"]["required"] == ["study_type", "rationale", "relevance"]
    assert "minimum" not in json.dumps(fmt["schema"])
    assert (sent["reasoning_effort"], sent["include_reasoning"], sent["temperature"]) == (
        "low",
        False,
        0,
    )


def test_groq_waits_out_short_rate_limits():
    responses = iter([httpx.Response(429, headers={"retry-after": "7"}), _groq_answer()])
    sleeps = []
    assert _groq(lambda _: next(responses), sleeps=sleeps).complete("s", "u", Assessment)
    assert sleeps == [7.0]


@pytest.mark.parametrize(
    "response, api_key, match",
    [
        (httpx.Response(429, headers={"retry-after": "3600"}), "k", "daily budget"),
        (httpx.Response(401), "k", "rejected GROQ_API_KEY"),
        (httpx.Response(404), "k", "no model"),
        (None, "", "GROQ_API_KEY is not set"),
    ],
)
def test_groq_outages(response, api_key, match):
    with pytest.raises(LLMUnavailable, match=match):
        _groq(lambda _: response, api_key=api_key).complete("s", "u", Assessment)


@pytest.mark.parametrize(
    "response, match",
    [
        (_groq_answer(finish_reason="length"), "token limit"),
        (httpx.Response(400, text="context_length_exceeded"), "rejected the request"),
        (httpx.Response(503), "HTTP 503"),
        (_groq_answer({"relevance": 9}), "validation error"),
    ],
)
def test_groq_bad_answers_are_retried_per_paper_not_outages(response, match):
    with pytest.raises(ValueError, match=match) as excinfo:
        _groq(lambda _: response).complete("s", "u", Assessment)
    assert not isinstance(excinfo.value, LLMUnavailable)


def test_provider_prefixes_for_eval_models():
    from paperpulse.cli import _model_spec

    assert _model_spec("groq:openai/gpt-oss-120b", "ollama") == ("groq", "openai/gpt-oss-120b")
    assert _model_spec("ollama:qwen3:4b-instruct", "groq") == ("ollama", "qwen3:4b-instruct")
    assert _model_spec("qwen3:4b-instruct", "ollama") == ("ollama", "qwen3:4b-instruct")
    assert _model_spec("mistral", "ollama") == ("ollama", "mistral")
    assert create_llm(LLMConfig(provider="groq")).name == "openai/gpt-oss-120b"


def test_groq_retries_an_empty_schema_failure_with_more_reasoning():
    efforts = []

    def handler(request):
        efforts.append(json.loads(request.content)["reasoning_effort"])
        if len(efforts) == 1:
            return httpx.Response(400, text='{"error": {"code": "json_validate_failed"}}')
        return _groq_answer()

    assert _groq(handler).complete("s", "u", Assessment) == Assessment(**VALID)
    assert efforts == ["low", "medium"]


def test_groq_gives_up_when_more_reasoning_does_not_help():
    failure = httpx.Response(400, text='{"error": {"code": "json_validate_failed"}}')
    with pytest.raises(ValueError, match="no valid JSON \\(effort medium\\)"):
        _groq(lambda _: failure).complete("s", "u", Assessment)


@pytest.mark.parametrize(
    "think, name, num_predict",
    [
        (False, "qwen3:8b@nothink", OllamaLLM.MAX_OUTPUT_TOKENS),
        (True, "qwen3:8b@think", OllamaLLM.MAX_OUTPUT_TOKENS_THINKING),
    ],
)
def test_ollama_thinking_mode_is_sent_and_named(think, name, num_predict):
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(VALID)}})

    llm = OllamaLLM(
        "qwen3:8b",
        "http://srv",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        think=think,
    )
    llm.complete("s", "u", Assessment)
    assert llm.name == name
    assert (sent["model"], sent["think"], sent["options"]["num_predict"]) == (
        "qwen3:8b",
        think,
        num_predict,
    )
    assert create_llm(LLMConfig(model="qwen3:8b", think=think)).name == name


def test_think_suffix_in_eval_model_specs():
    from paperpulse.cli import _think_suffix

    assert _think_suffix("qwen3:8b@think", None) == ("qwen3:8b", True)
    assert _think_suffix("qwen3:8b@nothink", True) == ("qwen3:8b", False)
    assert _think_suffix("mistral", False) == ("mistral", False)
