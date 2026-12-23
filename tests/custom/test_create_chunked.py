import asyncio
import email.message
import email.parser
import email.policy
import io
import json
import pathlib
import random
import struct
import threading
import typing

import httpx
import pytest
from _wav_files import wav_file

from hume_audio_decisions import (
    AsyncDecisionsClient,
    BadRequestError,
    DecisionsClient,
    DecisionsRequest,
    Question_Noul,
    TooManyRequestsError,
    core,
)
from hume_audio_decisions.audio_helpers import (
    ChunkedDecisionsResult,
    ChunkResult,
    DownmixStrategy,
    _chunks,
    iter_audio_chunks,
)
from hume_audio_decisions.audio_helpers._flac import FlacAudio, _FrameBits
from hume_audio_decisions.core import ApiError

_ASSETS = pathlib.Path(__file__).parent / "assets"

_REQUEST = DecisionsRequest(
    context="A test call.",
    questions={"talks_over_caller": Question_Noul(instructions="Does the agent talk over the caller?")},
)


def _wav(milliseconds: int, *, sample_rate: int = 8000, channels: int = 1) -> bytes:
    data = random.Random(0).randbytes(sample_rate * milliseconds // 1000 * 2 * channels)
    return wav_file(data=data, sample_rate=sample_rate, channels=channels)


def _parts(request: httpx.Request) -> typing.Dict[str, email.message.Message]:
    header = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(header + request.content)
    return {typing.cast(str, part.get_param("name", header="content-disposition")): part for part in message.walk()}


def _succeeded(number: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "run_id": f"run-{number}",
            "answers": {"talks_over_caller": {"type": "noul", "noul": 0.5}},
            "received": {"input_tokens": 100},
        },
    )


def _failed(status: int, code: str, headers: typing.Optional[typing.Dict[str, str]] = None) -> httpx.Response:
    return httpx.Response(
        status, headers=headers, json={"type": "error", "code": code, "message": code, "request_id": "req"}
    )


def _rate_limited() -> httpx.Response:
    # Hume's API gateway answers a rate limit before the service does, so the body has no error code.
    return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"message": "Too many requests"})


_Respond = typing.Callable[[int], httpx.Response]
_Create = typing.Callable[..., email.message.Message]
_CreateChunked = typing.Callable[..., ChunkedDecisionsResult]
_IterCreateChunked = typing.Callable[..., typing.List[typing.Tuple[ChunkResult, int]]]


def _transport(requests: typing.List[httpx.Request], respond: _Respond) -> httpx.MockTransport:
    # `respond` receives the number of the request, starting at 1, counting retries.
    def handle(http_request: httpx.Request) -> httpx.Response:
        requests.append(http_request)
        return respond(len(requests))

    return httpx.MockTransport(handle)


@pytest.fixture(params=["sync", "async"])
def create(request: pytest.FixtureRequest) -> _Create:
    """Calls create on the sync or async client, which must behave the same, and returns the file part it uploaded."""

    def call(file: core.File, **kwargs: typing.Any) -> email.message.Message:
        requests: typing.List[httpx.Request] = []
        transport = _transport(requests, _succeeded)
        if request.param == "sync":
            client = DecisionsClient(api_key="test", httpx_client=httpx.Client(transport=transport))
            client.decisions.create(request=_REQUEST, file=file, **kwargs)
        else:
            async_client = AsyncDecisionsClient(api_key="test", httpx_client=httpx.AsyncClient(transport=transport))
            asyncio.run(async_client.decisions.create(request=_REQUEST, file=file, **kwargs))
        (sent,) = requests
        return _parts(sent)["file"]

    return call


@pytest.fixture(params=["sync", "async"])
def create_chunked(request: pytest.FixtureRequest) -> _CreateChunked:
    """Calls create_chunked on the sync or async client, which must behave the same."""

    def call(
        requests: typing.List[httpx.Request], respond: _Respond = _succeeded, **kwargs: typing.Any
    ) -> ChunkedDecisionsResult:
        transport = _transport(requests, respond)
        if request.param == "sync":
            client = DecisionsClient(api_key="test", httpx_client=httpx.Client(transport=transport))
            return client.decisions.create_chunked(request=_REQUEST, **kwargs)
        async_client = AsyncDecisionsClient(api_key="test", httpx_client=httpx.AsyncClient(transport=transport))
        return asyncio.run(async_client.decisions.create_chunked(request=_REQUEST, **kwargs))

    return call


@pytest.fixture(params=["sync", "async"])
def iter_create_chunked(request: pytest.FixtureRequest) -> _IterCreateChunked:
    """
    Iterates iter_create_chunked on the sync or async client, pairing each result with the number of
    requests sent when it was yielded.
    """

    def call(
        requests: typing.List[httpx.Request], respond: _Respond = _succeeded, **kwargs: typing.Any
    ) -> typing.List[typing.Tuple[ChunkResult, int]]:
        transport = _transport(requests, respond)
        if request.param == "sync":
            client = DecisionsClient(api_key="test", httpx_client=httpx.Client(transport=transport))
            return [
                (chunk, len(requests)) for chunk in client.decisions.iter_create_chunked(request=_REQUEST, **kwargs)
            ]
        async_client = AsyncDecisionsClient(api_key="test", httpx_client=httpx.AsyncClient(transport=transport))

        async def collect() -> typing.List[typing.Tuple[ChunkResult, int]]:
            results = async_client.decisions.iter_create_chunked(request=_REQUEST, **kwargs)
            return [(chunk, len(requests)) async for chunk in results]

        return asyncio.run(collect())

    return call


def test_sends_each_chunk_in_order_and_returns_each_response(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []
    audio = _wav(2500)

    result = create_chunked(requests, file=audio, max_chunk_ms=1000)

    expected = list(iter_audio_chunks(audio, max_chunk_ms=1000))
    assert [_parts(request)["file"].get_payload(decode=True) for request in requests] == [c.data for c in expected]
    for request in requests:
        assert json.loads(typing.cast(bytes, _parts(request)["request"].get_payload(decode=True))) == {
            "context": "A test call.",
            "questions": {
                "talks_over_caller": {"type": "noul", "instructions": "Does the agent talk over the caller?"}
            },
        }
    assert [(c.index, c.start_ms, c.end_ms) for c in result.chunks] == [(0, 0, 833), (1, 833, 1667), (2, 1667, 2500)]
    assert [response.run_id for response in result.responses if response is not None] == ["run-1", "run-2", "run-3"]
    assert [c.status for c in result.chunks] == ["succeeded"] * 3
    assert [c.error for c in result.chunks] == [None] * 3
    assert result.complete


@pytest.mark.parametrize("downmix_strategy", ["mix", "first_channel", None])
def test_sends_the_chunks_iter_audio_chunks_gives_for_the_downmix_strategy(
    create_chunked: _CreateChunked, downmix_strategy: typing.Optional[DownmixStrategy]
) -> None:
    requests: typing.List[httpx.Request] = []
    audio = _wav(2500, sample_rate=48000, channels=2)

    create_chunked(requests, file=audio, max_chunk_ms=1000, downmix_strategy=downmix_strategy)

    expected = list(iter_audio_chunks(audio, max_chunk_ms=1000, downmix_strategy=downmix_strategy))
    assert [_parts(request)["file"].get_payload(decode=True) for request in requests] == [c.data for c in expected]


@pytest.mark.parametrize("downmix_strategy", ["mix", "first_channel", None])
def test_create_sends_a_wav_file_mixed_down_as_iter_audio_chunks_mixes_it(
    create: _Create, downmix_strategy: typing.Optional[DownmixStrategy]
) -> None:
    audio = _wav(2500, sample_rate=48000, channels=2)

    sent = create(audio, downmix_strategy=downmix_strategy).get_payload(decode=True)

    (expected,) = iter_audio_chunks(audio, max_chunk_ms=300_000, downmix_strategy=downmix_strategy)
    assert sent == expected.data
    assert (sent == audio) == (downmix_strategy is None)


def test_create_mixes_down_by_default(create: _Create) -> None:
    audio = _wav(2500, sample_rate=48000, channels=2)

    (expected,) = iter_audio_chunks(audio, max_chunk_ms=300_000)
    assert create(audio).get_payload(decode=True) == expected.data


def test_create_mixes_down_a_wav_file_given_as_a_file_object_with_its_filename_and_content_type(
    create: _Create,
) -> None:
    audio = _wav(2500, sample_rate=48000, channels=2)

    part = create(("call.wav", io.BytesIO(audio), "audio/wav"))

    (expected,) = iter_audio_chunks(audio, max_chunk_ms=300_000)
    assert part.get_payload(decode=True) == expected.data
    assert (part.get_filename(), part.get_content_type()) == ("call.wav", "audio/wav")


@pytest.mark.parametrize("name", ["tone_mpeg1_32k.mp3", "tone_mpeg25_8k.mp3"])
def test_create_sends_an_mp3_file_as_it_is(create: _Create, name: str) -> None:
    audio = (_ASSETS / name).read_bytes()

    assert create(audio).get_payload(decode=True) == audio


# FFmpeg sine=frequency=443:sample_rate=16000:duration=3, encoded with -frame_size 320 (20 ms, 150 frames).
def test_create_sends_tagged_flac_unchanged(create: _Create) -> None:
    audio = b"ID3\x04\0\0\0\0\0\0" + (_ASSETS / "tone_16k.flac").read_bytes()
    part = create(("call.flac", io.BytesIO(audio), "audio/flac"), downmix_strategy="first_channel")
    assert part.get_payload(decode=True) == audio


def test_uploads_standalone_flac_chunks(create_chunked: _CreateChunked) -> None:
    audio = b"ID3\x04\0\0\0\0\0\0" + (_ASSETS / "tone_16k.flac").read_bytes()
    requests: typing.List[httpx.Request] = []
    result = create_chunked(requests, file=("call.flac", audio, "audio/flac"), max_chunk_ms=2000)
    assert [(c.start_ms, c.end_ms) for c in result.chunks] == [(0, 1500), (1500, 3000)]
    assert len(requests) == 2
    for request in requests:
        part = _parts(request)["file"]
        assert (part.get_filename(), part.get_content_type()) == ("call.flac", "audio/flac")
        chunk = part.get_payload(decode=True)
        assert isinstance(chunk, bytes) and chunk.startswith(b"fLaC")
        assert int.from_bytes(chunk[21:26], "big") & 0xFFFFFFFFF == 24000
        (again,) = iter_audio_chunks(chunk, max_chunk_ms=1500)
        assert again.data == chunk


def test_flac_rice_codes_cross_byte_boundaries() -> None:
    # Start after three bits. The first code has 13 leading zeros, the second has none.
    bits = _FrameBits(memoryview(bytes([0b11100000, 0, 0b10010000])), pos=3)
    assert bits.skip_rice(count=2, rice=2) == 19
    assert bits.pos == 22


def test_flac_sync_inside_verbatim_samples(create: _Create) -> None:
    # Two 16-sample frames. The first contains a zero-CRC prefix followed by FF F8.
    audio = (_ASSETS / "embedded-sync.flac").read_bytes()
    assert create(audio, downmix_strategy="first_channel").get_payload(decode=True) == audio
    first, second = iter_audio_chunks(audio, max_chunk_ms=1)
    assert [(c.start_ms, c.end_ms) for c in (first, second)] == [(0, 1), (1, 2)]
    assert first.data[42:] == audio[42:84]


def test_async_flac_chunks_are_built_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    loop_thread = threading.get_ident()
    build = FlacAudio.chunk
    built = []

    def check_thread(audio: FlacAudio, first: int, last: int) -> bytes:
        assert threading.get_ident() != loop_thread
        built.append(first)
        return build(audio, first, last)

    monkeypatch.setattr(FlacAudio, "chunk", check_thread)
    client = AsyncDecisionsClient(api_key="test", httpx_client=httpx.AsyncClient(transport=_transport([], _succeeded)))
    audio = (_ASSETS / "tone_16k.flac").read_bytes()
    asyncio.run(client.decisions.create_chunked(request=_REQUEST, file=audio, max_chunk_ms=1500))
    assert built == [0, 75]


@pytest.mark.parametrize("split", ["even", "fixed"])
def test_flac_retry_starts_at_the_same_frame(create_chunked: _CreateChunked, split: str) -> None:
    # At 44.1 kHz, samples 44128 and 44160 both round to 1001 ms. Only 44100 fits and resumes.
    audio = (_ASSETS / "sub-ms.flac").read_bytes()
    requests: typing.List[httpx.Request] = []
    stopped = create_chunked(
        requests,
        lambda n: _failed(402, "payment_required") if n == 2 else _succeeded(n),
        file=audio,
        max_chunk_ms=1001,
        split=split,
    )
    assert stopped.resume_ms == 1000
    resumed = create_chunked(requests, file=audio, max_chunk_ms=1001, split=split, start_ms=stopped.resume_ms)
    assert resumed.complete
    assert _parts(requests[1])["file"].get_payload(decode=True) == _parts(requests[2])["file"].get_payload(decode=True)

    # Starting one frame later leaves no resumable cut with a second of audio on each side.
    requests.clear()
    with pytest.raises(ValueError, match="one second"):
        create_chunked(requests, file=audio, max_chunk_ms=1001, split=split, start_ms=1)
    assert not requests


def test_fixed_flac_upload_moves_only_the_last_cut(create_chunked: _CreateChunked) -> None:
    audio = (_ASSETS / "short-final.flac").read_bytes()
    requests: typing.List[httpx.Request] = []
    result = create_chunked(requests, file=audio, max_chunk_ms=2560, split="fixed")
    assert [(c.start_ms, c.end_ms) for c in result.chunks] == [(0, 2048), (2048, 3267)]
    assert result.complete
    assert [c.end_ms for c in iter_audio_chunks(audio, max_chunk_ms=2560, split="fixed")] == [2560, 3267]


def test_flac_trailers_follow_the_last_complete_frame(create: _Create) -> None:
    audio = (_ASSETS / "short-final.flac").read_bytes()
    tag = b"TAG" + bytes(125)
    expected = list(iter_audio_chunks(audio, max_chunk_ms=2000))
    for tail in (tag, bytes(128)):
        assert list(iter_audio_chunks(audio + tail, max_chunk_ms=2000)) == expected
        assert create(audio + tail, downmix_strategy="first_channel").get_payload(decode=True) == audio + tail
    for damaged in (audio[:-1] + tag, audio + tag[:-1], audio + b"junk"):
        with pytest.raises(ValueError, match="FLAC"):
            iter_audio_chunks(damaged, max_chunk_ms=2000)


def test_first_channel_checks_flac_frames_even_if_header_claims_mono(create: _Create) -> None:
    audio = bytearray((_ASSETS / "stereo_44100.flac").read_bytes())
    audio[20] &= 0xF1
    with pytest.raises(ValueError, match="FLAC frame header"):
        create(bytes(audio), downmix_strategy="first_channel")


def test_flac_uploads_rebalance_short_chunks_before_sending(create_chunked: _CreateChunked) -> None:
    # 12 blocks of 4096 samples and a short final block of 3120, at 16 kHz.
    audio = (_ASSETS / "short-final.flac").read_bytes()
    requests: typing.List[httpx.Request] = []
    result = create_chunked(requests, file=audio, max_chunk_ms=1280)
    assert [(c.start_ms, c.end_ms) for c in result.chunks] == [(0, 1024), (1024, 2048), (2048, 3267)]
    assert len(requests) == 3


def test_flac_uploads_reject_short_chunks_before_sending(create_chunked: _CreateChunked) -> None:
    audio = (_ASSETS / "short-final.flac").read_bytes()
    requests: typing.List[httpx.Request] = []
    for split, limit in [("fixed", 1280), ("even", 1100)]:
        with pytest.raises(ValueError, match="one second"):
            create_chunked(requests, file=audio, max_chunk_ms=limit, split=split)
    assert not requests
    chunks = iter_audio_chunks(audio, max_chunk_ms=1280, split="fixed")
    assert [c.end_ms - c.start_ms for c in chunks] == [1280, 1280, 707]


@pytest.mark.parametrize("minimum,maximum", [(0, 320), (321, 320), (16, 16), (321, 321), (16, 320)])
def test_rejects_invalid_flac_block_sizes(minimum: int, maximum: int, create_chunked: _CreateChunked) -> None:
    audio = (_ASSETS / "tone_16k.flac").read_bytes()
    damaged = audio[:8] + struct.pack(">HH", minimum, maximum) + audio[12:]
    requests: typing.List[httpx.Request] = []
    with pytest.raises(ValueError, match="block size"):
        create_chunked(requests, file=damaged, max_chunk_ms=1500)
    assert not requests


def test_flac_range_and_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    audio = (_ASSETS / "tone_16k.flac").read_bytes()
    chunks = iter_audio_chunks(audio, start_ms=504, end_ms=2766, max_chunk_ms=1260, split="fixed")
    assert [(c.start_ms, c.end_ms) for c in chunks] == [(500, 1760), (1760, 2760)]
    with pytest.raises(ValueError, match="shorter than a FLAC frame"):
        iter_audio_chunks(audio, max_chunk_ms=19)
    limit = len(audio) * 2 // 3
    monkeypatch.setattr(_chunks, "MAX_CHUNK_BYTES", limit)
    limited = list(iter_audio_chunks(audio, max_chunk_ms=3000))
    assert len(limited) == 2 and all(len(c.data) <= limit for c in limited)
    with pytest.raises(ValueError, match="size limit"):
        iter_audio_chunks(audio, max_chunk_ms=3000, split="fixed")


def test_stereo_flac_requires_mix_or_passthrough(create: _Create) -> None:
    audio = (_ASSETS / "stereo_44100.flac").read_bytes()
    assert create(audio).get_payload(decode=True) == audio
    with pytest.raises(ValueError, match="mono FLAC"):
        create(audio, downmix_strategy="first_channel")
    with pytest.raises(ValueError, match="mono FLAC"):
        iter_audio_chunks(audio, max_chunk_ms=2000, downmix_strategy="first_channel")


def test_rejects_damaged_flac_before_upload(create_chunked: _CreateChunked) -> None:
    audio = (_ASSETS / "tone_16k.flac").read_bytes()
    requests: typing.List[httpx.Request] = []
    # Change only STREAMINFO to 8 kHz. Frame headers and their checksums still specify 16 kHz.
    wrong_rate = audio[:18] + b"\x01\xf4" + audio[20:]
    for damaged in (audio[:20], audio[:-1], audio[:25] + b"\x01" + audio[26:], wrong_rate):
        with pytest.raises(ValueError, match="FLAC"):
            create_chunked(requests, file=damaged, max_chunk_ms=1000)
    assert not requests


def test_create_sends_a_file_object_it_could_not_mix_down_as_it_is_even_when_it_cannot_be_read_again(
    create: _Create,
) -> None:
    audio = (_ASSETS / "tone_mpeg1_32k.mp3").read_bytes()
    stream = io.BufferedReader(_Unseekable(audio))

    assert create(stream).get_payload(decode=True) == audio


@pytest.mark.parametrize(
    "field, offset, value",
    [
        # A compressed format tag, which the API may still decode.
        pytest.param("<H", 20, 2, id="compressed"),
        pytest.param("<H", 22, 40000, id="too many channels for the block size"),
        pytest.param("<I", 24, 768_001, id="sample rate above the maximum"),
    ],
)
def test_create_sends_a_wav_file_it_cannot_read_as_it_is(create: _Create, field: str, offset: int, value: int) -> None:
    audio = bytearray(_wav(2500, sample_rate=48000, channels=2))
    struct.pack_into(field, audio, offset, value)

    assert create(bytes(audio)).get_payload(decode=True) == audio


def test_create_rejects_a_downmix_strategy_other_than_mix_first_channel_or_none() -> None:
    requests: typing.List[httpx.Request] = []
    client = DecisionsClient(api_key="test", httpx_client=httpx.Client(transport=_transport(requests, _succeeded)))

    with pytest.raises(ValueError, match="downmix_strategy"):
        client.decisions.create(request=_REQUEST, file=_wav(100), downmix_strategy=typing.cast(typing.Any, "average"))
    assert requests == []


class _Unseekable(io.RawIOBase):
    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: typing.Any) -> int:
        return self._data.readinto(buffer)


def test_sends_only_the_requested_range(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    result = create_chunked(requests, file=_wav(5000), max_chunk_ms=1000, start_ms=1500, end_ms=3000)

    assert len(requests) == 2
    assert [(c.start_ms, c.end_ms) for c in result.chunks] == [(1500, 2250), (2250, 3000)]


def test_sends_chunks_of_max_chunk_ms_when_split_is_fixed(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    result = create_chunked(requests, file=_wav(2500), max_chunk_ms=1000, split="fixed")

    assert len(requests) == 3
    assert [(c.start_ms, c.end_ms) for c in result.chunks] == [(0, 1000), (1000, 2000), (2000, 2500)]


def test_uploads_each_chunk_with_the_filename_content_type_and_headers_given(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    create_chunked(
        requests,
        file=("call.wav", io.BytesIO(_wav(2000)), "audio/wav", {"X-Recording-Id": "rec-1"}),
        max_chunk_ms=1000,
    )

    assert len(requests) == 2
    for request in requests:
        part = _parts(request)["file"]
        assert (part.get_filename(), part.get_content_type(), part["X-Recording-Id"]) == (
            "call.wav",
            "audio/wav",
            "rec-1",
        )


def test_applies_request_options_to_every_request(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    create_chunked(
        requests,
        file=_wav(2000),
        max_chunk_ms=1000,
        request_options={"additional_headers": {"X-Trace": "abc"}},
    )

    assert [request.headers.get("X-Trace") for request in requests] == ["abc", "abc"]


def test_sends_nothing_when_the_recording_cannot_be_split(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    with pytest.raises(ValueError, match="end_ms must not exceed"):
        create_chunked(requests, file=_wav(2000), max_chunk_ms=1000, end_ms=2500)

    assert requests == []


def test_continues_after_a_chunk_whose_audio_cannot_be_decoded(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    result = create_chunked(
        requests,
        lambda number: _failed(400, "audio_decode_failed") if number == 2 else _succeeded(number),
        file=_wav(3000),
        max_chunk_ms=1000,
    )

    assert len(requests) == 3
    assert [c.status for c in result.chunks] == ["succeeded", "failed", "succeeded"]
    assert isinstance(result.chunks[1].error, BadRequestError)
    assert [response.run_id if response else None for response in result.responses] == ["run-1", None, "run-3"]
    assert not result.complete


def test_stops_when_no_chunk_has_decoded_before_a_decode_failure(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    result = create_chunked(
        requests, lambda number: _failed(400, "audio_decode_failed"), file=_wav(3000), max_chunk_ms=1000
    )

    assert len(requests) == 1
    assert [c.status for c in result.chunks] == ["failed", "not_attempted", "not_attempted"]


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(lambda: _failed(402, "payment_required"), id="out of tokens"),
        pytest.param(lambda: _failed(400, "question_invalid"), id="invalid request"),
        pytest.param(lambda: _failed(400, "a_code_added_later"), id="unknown code"),
        pytest.param(
            lambda: httpx.Response(401, json={"message": "Invalid API key", "request_id": "req"}),
            id="API key rejected by the gateway",
        ),
    ],
)
def test_stops_at_any_other_error_and_records_the_rest_as_not_attempted(
    create_chunked: _CreateChunked, failure: typing.Callable[[], httpx.Response]
) -> None:
    requests: typing.List[httpx.Request] = []

    result = create_chunked(
        requests,
        lambda number: failure() if number == 2 else _succeeded(number),
        file=_wav(4000),
        max_chunk_ms=1000,
    )

    assert len(requests) == 2
    assert [c.status for c in result.chunks] == ["succeeded", "failed", "not_attempted", "not_attempted"]
    assert isinstance(result.chunks[1].error, ApiError)
    assert [(c.start_ms, c.end_ms, c.error) for c in result.chunks[2:]] == [(2000, 3000, None), (3000, 4000, None)]
    assert result.responses[0] is not None
    assert not result.complete


def test_copies_no_chunk_after_a_stop(create_chunked: _CreateChunked, monkeypatch: pytest.MonkeyPatch) -> None:
    requests: typing.List[httpx.Request] = []
    copied: typing.List[int] = []

    def wav_chunk(data: memoryview, audio: typing.Any, start: int, end: int) -> bytes:
        copied.append(start)
        return original(data, audio, start, end)

    original = _chunks.wav_chunk
    monkeypatch.setattr(_chunks, "wav_chunk", wav_chunk)

    result = create_chunked(
        requests,
        lambda number: _failed(402, "payment_required") if number == 2 else _succeeded(number),
        file=_wav(4000),
        max_chunk_ms=1000,
    )

    assert [c.status for c in result.chunks] == ["succeeded", "failed", "not_attempted", "not_attempted"]
    assert copied == [0, 8000]


def test_stops_when_the_connection_drops(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    def respond(number: int) -> httpx.Response:
        if number == 2:
            raise httpx.RemoteProtocolError("Server disconnected")
        return _succeeded(number)

    result = create_chunked(requests, respond, file=_wav(3000), max_chunk_ms=1000)

    assert len(requests) == 2
    assert [c.status for c in result.chunks] == ["succeeded", "failed", "not_attempted"]
    assert isinstance(result.chunks[1].error, httpx.RemoteProtocolError)


def test_raises_an_error_that_is_neither_from_the_api_nor_the_connection(create_chunked: _CreateChunked) -> None:
    def respond(number: int) -> httpx.Response:
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):
        create_chunked([], respond, file=_wav(2000), max_chunk_ms=1000)


def test_retries_a_rate_limited_chunk_before_moving_on(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    result = create_chunked(
        requests,
        lambda number: _rate_limited() if number == 2 else _succeeded(number),
        file=_wav(2000),
        max_chunk_ms=1000,
    )

    assert len(requests) == 3
    assert _parts(requests[1])["file"].get_payload(decode=True) == _parts(requests[2])["file"].get_payload(decode=True)
    assert [response.run_id if response else None for response in result.responses] == ["run-1", "run-3"]
    assert result.complete


def test_stops_when_rate_limit_retries_run_out(create_chunked: _CreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    result = create_chunked(
        requests,
        lambda number: _rate_limited() if number >= 2 else _succeeded(number),
        file=_wav(3000),
        max_chunk_ms=1000,
        request_options={"max_retries": 1},
    )

    assert len(requests) == 3
    assert [c.status for c in result.chunks] == ["succeeded", "failed", "not_attempted"]
    assert isinstance(result.chunks[1].error, TooManyRequestsError)


def test_iterator_yields_each_result_before_sending_the_next_chunk(iter_create_chunked: _IterCreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    yielded = iter_create_chunked(
        requests,
        lambda number: _failed(402, "payment_required") if number == 3 else _succeeded(number),
        file=_wav(4000),
        max_chunk_ms=1000,
    )

    assert [(chunk.index, chunk.status, sent) for chunk, sent in yielded] == [
        (0, "succeeded", 1),
        (1, "succeeded", 2),
        (2, "failed", 3),
        (3, "not_attempted", 3),
    ]


def test_iterator_sends_nothing_when_the_recording_cannot_be_split(iter_create_chunked: _IterCreateChunked) -> None:
    requests: typing.List[httpx.Request] = []

    with pytest.raises(ValueError, match="end_ms must not exceed"):
        iter_create_chunked(requests, file=_wav(2000), max_chunk_ms=1000, end_ms=2500)

    assert requests == []


def test_resuming_at_resume_ms_sends_the_chunk_that_stopped_the_job_and_those_after_it(
    create_chunked: _CreateChunked,
) -> None:
    audio = _wav(4000)
    stopped = create_chunked(
        [],
        lambda number: _failed(402, "payment_required") if number == 2 else _succeeded(number),
        file=audio,
        max_chunk_ms=1000,
    )
    requests: typing.List[httpx.Request] = []

    resumed = create_chunked(requests, file=audio, max_chunk_ms=1000, start_ms=stopped.resume_ms)

    assert stopped.resume_ms == 1000
    assert [(c.start_ms, c.end_ms) for c in resumed.chunks] == [(1000, 2000), (2000, 3000), (3000, 4000)]
    assert resumed.complete


def test_resuming_an_mp3_job_at_resume_ms_sends_the_same_chunks_as_the_job_that_stopped(
    create_chunked: _CreateChunked,
) -> None:
    # Each chunk of this file starts with frames repeated from the chunk before it, so resuming where
    # the stopped chunk starts would send those frames again in a chunk of its own.
    audio = (_ASSETS / "tone_mpeg25_8k.mp3").read_bytes()
    stopped = create_chunked(
        [],
        lambda number: _failed(402, "payment_required") if number == 3 else _succeeded(number),
        file=audio,
        max_chunk_ms=1000,
    )

    resumed = create_chunked([], file=audio, max_chunk_ms=1000, start_ms=stopped.resume_ms)

    assert stopped.resume_ms == 1446
    assert [(c.start_ms, c.end_ms) for c in resumed.chunks] == [(c.start_ms, c.end_ms) for c in stopped.chunks[2:]]
    assert resumed.complete


def test_resume_ms_passes_over_a_chunk_that_could_not_be_decoded_before_the_chunk_that_stopped_the_job(
    create_chunked: _CreateChunked,
) -> None:
    def respond(number: int) -> httpx.Response:
        if number == 2:
            return _failed(400, "audio_decode_failed")
        if number == 3:
            return _failed(402, "payment_required")
        return _succeeded(number)

    result = create_chunked([], respond, file=_wav(5000), max_chunk_ms=1000)

    assert [c.status for c in result.chunks] == ["succeeded", "failed", "failed", "not_attempted", "not_attempted"]
    assert result.resume_ms == 2000


@pytest.mark.parametrize(
    "respond",
    [
        pytest.param(_succeeded, id="complete"),
        pytest.param(
            lambda number: _failed(400, "audio_decode_failed") if number == 2 else _succeeded(number),
            id="only a chunk that could not be decoded failed",
        ),
    ],
)
def test_resume_ms_is_none_when_no_chunk_stopped_the_job(create_chunked: _CreateChunked, respond: _Respond) -> None:
    result = create_chunked([], respond, file=_wav(3000), max_chunk_ms=1000)

    assert result.resume_ms is None


@pytest.mark.parametrize("start_ms, resume_ms", [(None, 0), (1500, 1500)])
def test_resume_ms_is_the_job_start_when_an_mp3_job_stops_at_its_first_chunk(
    create_chunked: _CreateChunked, start_ms: typing.Optional[int], resume_ms: int
) -> None:
    # The first chunk starts with frames from before the job's start, and before 0 when the encoder
    # added samples before the recording, so its start_ms is earlier than where the job started.
    audio = (_ASSETS / "tone_mpeg25_8k.mp3").read_bytes()
    stopped = create_chunked(
        [], lambda number: _failed(402, "payment_required"), file=audio, max_chunk_ms=1000, start_ms=start_ms
    )

    resumed = create_chunked([], file=audio, max_chunk_ms=1000, start_ms=stopped.resume_ms)

    assert stopped.chunks[0].start_ms < resume_ms
    assert stopped.resume_ms == resume_ms
    assert [(c.start_ms, c.end_ms) for c in resumed.chunks] == [(c.start_ms, c.end_ms) for c in stopped.chunks]


def test_resume_ms_is_0_for_a_result_built_from_iterator_results_with_no_start_ms_when_the_first_chunk_stopped_the_job(
    iter_create_chunked: _IterCreateChunked,
) -> None:
    start_ms: typing.Optional[int] = None
    yielded = iter_create_chunked(
        [], lambda number: _failed(402, "payment_required"), file=_wav(3000), max_chunk_ms=1000, start_ms=start_ms
    )

    result = ChunkedDecisionsResult((chunk for chunk, _ in yielded), start_ms=start_ms)

    assert result.start_ms == 0
    assert result.resume_ms == 0


class _Index:
    # Stands in for a NumPy integer, which is an integer through __index__ without subclassing int.
    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value


def test_resume_ms_is_an_int_when_start_ms_is_an_integer_that_is_not_an_int(create_chunked: _CreateChunked) -> None:
    result = create_chunked(
        [], lambda number: _failed(402, "payment_required"), file=_wav(3000), max_chunk_ms=1000, start_ms=_Index(1500)
    )

    assert type(result.start_ms) is int
    assert type(result.resume_ms) is int
    assert result.resume_ms == 1500


@pytest.mark.parametrize("strategy", ["mix", "first_channel", None])
def test_pcm_uploads_and_chunks(
    create: _Create, create_chunked: _CreateChunked, strategy: typing.Optional[str]
) -> None:
    channels = 1 if strategy is None else 2
    raw = (struct.pack("<h", 1234) if channels == 1 else struct.pack("<hh", -1, 15000)) * 32000
    options: typing.Dict[str, typing.Any] = {"pcm": {"sample_rate": 16000, "channels": channels}}
    if strategy != "mix":
        options["downmix_strategy"] = strategy
    part = create(raw, **options)
    requests: typing.List[httpx.Request] = []
    assert create_chunked(requests, file=raw, max_chunk_ms=1000, **options).complete
    assert len(requests) == 2
    for sent, frames in [(part, 32000), *[(_parts(r)["file"], 16000) for r in requests]]:
        data = typing.cast(bytes, sent.get_payload(decode=True))
        if strategy == "mix":
            assert sent.get_content_type() == "audio/wav"
            assert struct.unpack_from("<HHI", data, 20) == (3, 1, 16000)
            start = data.index(b"data") + 8
            assert len(data) == start + frames * 4
            assert struct.unpack_from("<f", data, start)[0] == pytest.approx(14999 / (2**0.5 * 32768))
        else:
            assert sent.get_content_type() == "audio/pcm"
            assert sent.get_param("rate") == "16000"
            assert sent.get_param("channels") == "1"
            assert data == (raw[: frames * 2] if strategy is None else b"\xff\xff" * frames)


@pytest.mark.parametrize("rate", [44100, 48000])
def test_pcm_resamples_like_wav(create: _Create, rate: int) -> None:
    data = random.Random(1).randbytes(rate * 4)
    sent = create(data, pcm={"sample_rate": rate, "channels": 2})
    wav = create(wav_file(data=data, sample_rate=rate, channels=2))
    assert sent.get_payload(decode=True) == wav.get_payload(decode=True)


@pytest.mark.parametrize(
    "fmt",
    [
        {},
        {"channels": 1},
        {"sample_rate": 16000},
        {"sample_rate": 16000, "channels": 3},
        {"sample_rate": 123, "channels": 2},
    ],
)
def test_invalid_pcm_is_never_sent(create: _Create, create_chunked: _CreateChunked, fmt: typing.Dict[str, int]) -> None:
    requests: typing.List[httpx.Request] = []
    with pytest.raises(ValueError, match="pcm"):
        create(bytes(8), pcm=fmt)
    with pytest.raises(ValueError, match="pcm"):
        create_chunked(requests, file=bytes(8), max_chunk_ms=1000, pcm=fmt)
    assert not requests


def test_stereo_pcm_without_downmix_is_never_sent(create: _Create, create_chunked: _CreateChunked) -> None:
    raw = bytes(16000 * 4)
    pcm = {"sample_rate": 16000, "channels": 2}
    requests: typing.List[httpx.Request] = []
    with pytest.raises(ValueError, match="mono"):
        create(raw, pcm=pcm, downmix_strategy=None)
    with pytest.raises(ValueError, match="mono"):
        create_chunked(requests, file=raw, max_chunk_ms=1000, pcm=pcm, downmix_strategy=None)
    assert not requests


@pytest.mark.parametrize("data", [b"", b"a", b"abc"])
def test_pcm_needs_complete_frames(create: _Create, data: bytes) -> None:
    with pytest.raises(ValueError, match="frames"):
        create(data, pcm={"sample_rate": 16000, "channels": 1}, downmix_strategy=None)
