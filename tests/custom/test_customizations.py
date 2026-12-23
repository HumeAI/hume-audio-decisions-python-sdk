"""Fails if a regeneration drops a hand-made change that nothing else in CI would miss."""

import inspect
import json
import pathlib
import typing

import httpx
import pytest

from hume_audio_decisions import DecisionsClient, FileDuration, Question_Noul
from hume_audio_decisions.decisions.client import AsyncDecisionsClient
from hume_audio_decisions.decisions.client import DecisionsClient as SyncDecisionsClient
from hume_audio_decisions.decisions.raw_client import AsyncRawDecisionsClient, RawDecisionsClient

_CI = pathlib.Path(__file__).parents[2] / ".github" / "workflows" / "ci.yml"
_CREATE = ["request", "file", "downmix_strategy", "pcm", "request_options"]
_CHUNKED = [
    "request",
    "file",
    "max_chunk_ms",
    "start_ms",
    "end_ms",
    "split",
    "downmix_strategy",
    "pcm",
    "request_options",
]


def test_upload_reference_includes_flac() -> None:
    reference = (pathlib.Path(__file__).parents[2] / "reference.md").read_text()
    assert any("**file:**" in line and "FLAC" in line for line in reference.splitlines())


@pytest.mark.parametrize("client", [SyncDecisionsClient, AsyncDecisionsClient])
@pytest.mark.parametrize(
    "method, parameters", [("create", _CREATE), ("create_chunked", _CHUNKED), ("iter_create_chunked", _CHUNKED)]
)
def test_client_keeps_the_hand_made_methods(client: type, method: str, parameters: typing.List[str]) -> None:
    signature = inspect.signature(getattr(client, method))

    assert list(signature.parameters)[1:] == parameters


@pytest.mark.parametrize(
    "client", [SyncDecisionsClient, AsyncDecisionsClient, RawDecisionsClient, AsyncRawDecisionsClient]
)
def test_create_requires_a_file(client: typing.Any) -> None:
    assert inspect.signature(client.create).parameters["file"].default is inspect.Parameter.empty


@pytest.mark.parametrize(
    "client, raw", [(SyncDecisionsClient, RawDecisionsClient), (AsyncDecisionsClient, AsyncRawDecisionsClient)]
)
def test_client_offers_everything_the_generated_raw_client_does(client: type, raw: type) -> None:
    # client.py is in .fernignore, so a method or parameter new in the API has to be added to it by hand.
    for name, method in inspect.getmembers(raw, inspect.isfunction):
        if not name.startswith("_"):
            given = inspect.signature(getattr(client, name)).parameters
            for parameter in inspect.signature(method).parameters.values():
                assert parameter.name in given, f"{name} is missing {parameter.name}"
                assert given[parameter.name].annotation == parameter.annotation


def test_only_a_version_tag_that_matches_the_package_publishes() -> None:
    publish = _CI.read_text().split("\n  publish:\n")[1]

    assert "startsWith(github.ref, 'refs/tags/v')" in publish
    assert '"${GITHUB_REF_NAME}" != "v${PKG_VERSION}"' in publish
    assert "name: pypi\n" in publish
    assert "https://pypi.org/p/hume-audio-decisions\n" in publish
    assert "id-token: write" in publish


@pytest.mark.parametrize(
    "audio, expected",
    [
        ({"audio_duration_ms": 2000}, {"audio_duration_ms": 2000}),
        (
            {"files": {"take_a": FileDuration(audio_duration_ms=2000)}},
            {"files": {"take_a": {"audio_duration_ms": 2000}}},
        ),
    ],
)
def test_input_tokens_sends_only_the_durations_given(
    audio: typing.Dict[str, typing.Any], expected: typing.Dict[str, typing.Any]
) -> None:
    sent: typing.List[typing.Dict[str, typing.Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"estimated_input_tokens": 100})

    client = DecisionsClient(api_key="test", httpx_client=httpx.Client(transport=httpx.MockTransport(respond)))
    client.decisions.input_tokens(questions={"natural": Question_Noul(instructions="Is it natural?")}, **audio)

    [body] = sent
    del body["questions"]
    assert body == expected
