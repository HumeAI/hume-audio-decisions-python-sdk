# Maintained by hand and listed in .fernignore, so SDK regeneration leaves it in place.

import dataclasses
import functools
import typing

from ..core.file import File
from ._downmix import DownmixStrategy, check_downmix_strategy, downmix_wav
from ._files import PcmFormat, pcm_upload, prepare_pcm, read_file, with_content
from ._flac import HEADER_BYTES, FlacAudio, flac_offset, parse_flac
from ._integers import ceil_div, check_integer, round_div
from ._mp3 import Mp3Audio, is_mp3, mp3_chunk, parse_mp3
from ._wav import WavAudio, is_wav, parse_wav, wav_chunk

# The Decisions API accepts audio up to 5 minutes long.
MAX_CHUNK_MS = 300_000

# The API accepts a request body of up to this many bytes, its JSON part and multipart headers included.
MAX_REQUEST_BYTES = 25_000_000

# The rest is left for the JSON part and multipart headers, so a chunk this size is accepted with any
# common request.
MAX_CHUNK_BYTES = 24_000_000

ChunkSplit = typing.Literal["even", "fixed"]


@dataclasses.dataclass(frozen=True)
class AudioChunk:
    """
    One chunk of a longer recording, a complete audio file to send to the Decisions API on its own.

    Attributes
    ----------
    index : int
        Position of the chunk in the recording, starting at 0.

    start_ms : int
        Where the chunk starts in the recording, in milliseconds, rounded to the nearest millisecond.
        The first chunk of an MP3 file can start a few tens of milliseconds before 0.

    end_ms : int
        Where the chunk ends in the recording, in milliseconds, rounded to the nearest millisecond.

    data : bytes
        The chunk as a file in the recording's format, after any mixdown `downmix_strategy` asks for.
    """

    index: int
    start_ms: int
    end_ms: int
    data: bytes


@dataclasses.dataclass(frozen=True)
class PlannedChunk:
    """A chunk's place in the recording, with its data left to be copied when it is needed."""

    index: int
    start_ms: int
    end_ms: int
    build: typing.Callable[[], bytes]
    pcm: typing.Optional[WavAudio] = None

    def upload(self, file: File) -> File:
        data = self.build()
        return with_content(file, data) if self.pcm is None else pcm_upload(data, self.pcm)


def iter_audio_chunks(
    file: File,
    *,
    max_chunk_ms: int,
    start_ms: typing.Optional[int] = None,
    end_ms: typing.Optional[int] = None,
    split: ChunkSplit = "even",
    downmix_strategy: typing.Optional[DownmixStrategy] = "mix",
) -> typing.Iterator[AudioChunk]:
    """
    Splits a recording, or part of one, into chunks short enough for the Decisions API.

    `max_chunk_ms` is the longest a chunk can be, and `split` decides how the recording is divided:

    - "even", the default, cuts the fewest chunks that fit, of equal length, so that the last chunk
      is not a short remainder: 10 minutes and 1 second at a `max_chunk_ms` of 300000 is cut into 3
      chunks of about 200 seconds.
    - "fixed" fills each chunk up to `max_chunk_ms` where the format allows. For a WAV file,
      the same example gives two 5-minute chunks and one 1-second chunk.

    No chunk is empty. Cuts fall where the format allows, as Notes describes, so `start_ms` and
    `end_ms` on each chunk give where it actually starts and ends.

    The model hears audio at 16 kHz in one channel: the API resamples and mixes down every file
    before the model hears it. A WAV file is mixed down the same way before it is cut, by default,
    so that the chunks are smaller to upload while the model hears the same audio.
    `downmix_strategy` describes how. MP3 and FLAC files stay compressed.

    The whole recording is read into memory, mixed down and checked before this function returns,
    so that a file that cannot be split is rejected before any chunk is produced. Each chunk's
    `data` is a copy, made as the chunk is produced, so keeping every chunk, as `list()` does, holds
    the recording in memory twice.

    Parameters
    ----------
    file : core.File
        The recording, an MP3, WAV, or FLAC file, in any form `create` accepts. MP3 files of MPEG-1, 2 and
        2.5 layer III are supported, except free format. WAV files of integer PCM (8, 16, 24 or
        32-bit) and floating point (32 or 64-bit) are supported, with either the basic or the
        extensible WAV header. A file object is read in full from its start and left open. A `str`
        is the file's contents, not a path.

    max_chunk_ms : int
        The longest a chunk can be, in milliseconds, from 1 to 300000. A WAV or FLAC chunk must also be at
        most 24,000,000 bytes, which leaves room for the rest of its request within the API's limit
        of 25,000,000 bytes. 5 minutes of WAV fits only at just under 80,000 bytes per second, and
        always fits for mono or stereo under "mix". With "even", a WAV or FLAC file that does not fit is cut
        into shorter chunks that do. With "fixed", it raises, and 16-bit stereo that is not mixed
        down needs a `max_chunk_ms` of at most 136054 at 44.1 kHz and 124999 at 48 kHz.

    start_ms : typing.Optional[int]
        Where in the recording to start, in milliseconds. Defaults to the start of the recording.

    end_ms : typing.Optional[int]
        Where in the recording to stop, in milliseconds, no later than the recording's duration.
        Defaults to the end of the recording.

    split : typing.Literal["even", "fixed"]
        "even" (default) balances chunk lengths. "fixed" fills each chunk up to `max_chunk_ms`
        where the format allows.

    downmix_strategy : typing.Optional[typing.Literal["mix", "first_channel"]]
        How a WAV file is mixed down before it is cut. Audio above 16 kHz is resampled to 16 kHz with
        the filter the API uses, and audio at 16 kHz or below keeps its rate. Resampled audio is
        written as 32-bit floating point, the format the API converts every file to, so loud audio
        cannot clip.

        - "mix", the default, mixes two channels into one the way the API does, adding them at -3 dB
          each, so the model hears the same audio as it would from the original file. A file that
          this would not make smaller, such as 16-bit mono at 16 kHz, is cut as it is, and so is
          audio with more than two channels, because the API weighs those channels by the speaker
          positions its header declares.
        - "first_channel" keeps only the first channel of a file with more than one, so the model
          hears only that channel. The channel is copied exactly in the recording's sample format
          when that is no larger than resampling it, as it is at 16 kHz or below for every sample
          format but 64-bit floating point. Use it when that channel holds the speaker to judge.
          Mono audio is treated as by "mix".
        - None cuts the audio as it is.

    Returns
    -------
    typing.Iterator[AudioChunk]
        The chunks in order. Their times are measured from the start of the recording, not from
        `start_ms`.

    Raises
    ------
    ValueError
        split is not "even" or "fixed", downmix_strategy is not "mix", "first_channel" or None,
        or start_ms and end_ms do not select audio within the recording. Also raised when
        max_chunk_ms is out of range, too long with "fixed" for a WAV or FLAC chunk to fit the
        size limit, too short for a FLAC frame, or too short for an MP3 frame and the frames it
        needs. The recording must be nonempty and in a supported format. With "first_channel",
        FLAC must be mono.

    TypeError
        max_chunk_ms, start_ms or end_ms is not an integer, or is a bool.

    Notes
    -----
    Apart from the WAV mixdown `downmix_strategy` asks for, the audio is copied as it is, never
    decoded or re-encoded, so cuts fall where the format allows:

    - A WAV file is cut between samples, after the mixdown. With "fixed", a cut can fall up to one
      sample before `start_ms` plus a whole multiple of `max_chunk_ms`, so the cuts stay on that
      grid. Each chunk is a new WAV file in the sample format of the mixed-down audio, holding only
      its audio; other chunks in the file, such as metadata, are left out.
    - Native FLAC is cut at frame boundaries, with no overlap or re-encoding.
      Each chunk has its own stream header and omits file tags. "first_channel" requires mono FLAC.
      Standalone FLAC chunks can be shorter than one second. For uploads, `create_chunked`
      and `iter_create_chunked` can choose different cuts to enforce the one-second minimum
      and ensure retries resume at the same frame.
    - An MP3 file is cut between frames, which last 24 to 72 ms depending on the sample rate, so
      chunks can differ in length by a frame, and a "fixed" chunk can be up to one frame shorter
      than `max_chunk_ms`. `start_ms` and `end_ms` move to the nearest frame boundary. A frame can
      store part of its audio data in the frames before it, and its sound continues from the frame
      before, so each chunk also starts with the frames its first new frame needs to decode exactly.
      That is usually a few frames, and up to about 2 seconds at the lowest bitrates. Those frames
      count toward `max_chunk_ms` and repeat the end of the previous chunk, or start before
      `start_ms`. Each chunk holds only the recording's frames; tags, and the header frame that
      states the whole file's length, are left out. When that header frame has a LAME tag, as files
      from LAME and ffmpeg do, it states the silence the encoder added at each end, which players
      skip. Times are then measured from where a player starts the whole file, so the first chunk
      starts before 0, by about 25 ms for a typical 44.1 kHz file, and the last ends where the
      player stops.

    Examples
    --------
    from hume_audio_decisions.audio_helpers import iter_audio_chunks

    with open("call.wav", "rb") as f:
        chunks = iter_audio_chunks(f, max_chunk_ms=60_000)
    for chunk in chunks:
        print(chunk.index, chunk.start_ms, chunk.end_ms, len(chunk.data))
    """
    chunks = plan_audio_chunks(
        file,
        max_chunk_ms=max_chunk_ms,
        start_ms=start_ms,
        end_ms=end_ms,
        split=split,
        downmix_strategy=downmix_strategy,
    )
    return (AudioChunk(chunk.index, chunk.start_ms, chunk.end_ms, chunk.build()) for chunk in chunks)


def plan_audio_chunks(
    file: File,
    *,
    max_chunk_ms: int,
    start_ms: typing.Optional[int],
    end_ms: typing.Optional[int],
    split: ChunkSplit,
    downmix_strategy: typing.Optional[DownmixStrategy],
    pcm: typing.Optional[PcmFormat] = None,
    for_upload: bool = False,
) -> typing.Iterator[PlannedChunk]:
    """Checks and plans the chunks `iter_audio_chunks` gives, without copying any chunk's data."""
    if split not in typing.get_args(ChunkSplit):
        raise ValueError(f'split must be "even" or "fixed", got {split!r}.')
    check_downmix_strategy(downmix_strategy)
    max_chunk_ms = check_integer("max_chunk_ms", max_chunk_ms)
    if not 1 <= max_chunk_ms <= MAX_CHUNK_MS:
        raise ValueError(f"max_chunk_ms must be between 1 and {MAX_CHUNK_MS}, got {max_chunk_ms}.")
    start = 0 if start_ms is None else check_integer("start_ms", start_ms)
    if start < 0:
        raise ValueError(f"start_ms must not be negative, got {start}.")
    if end_ms is not None:
        end_ms = check_integer("end_ms", end_ms)
        if end_ms <= start:
            raise ValueError(f"end_ms must be greater than start_ms, got {end_ms}.")
    if pcm is not None:
        data, audio = prepare_pcm(file, pcm, downmix_strategy)
        return _wav_chunks(data, audio, max_chunk_ms, start, end_ms, split, pcm=True)
    data, given_as_str = read_file(file)
    if is_wav(data):
        data, wav = downmix_wav(data, parse_wav(data), downmix_strategy)
        return _wav_chunks(data, wav, max_chunk_ms, start, end_ms, split)
    offset = flac_offset(data)
    if offset is not None:
        flac = parse_flac(data, offset, first_channel=downmix_strategy == "first_channel")
        return _flac_chunks(flac, max_chunk_ms, start, end_ms, split, for_upload=for_upload)
    if is_mp3(data):
        return _mp3_chunks(data, parse_mp3(data), max_chunk_ms, start, end_ms, split)
    message = "Unsupported audio format. Only MP3, WAV and FLAC files can be split into chunks."
    if given_as_str:
        message += (
            " The file was given as a str, which is read as the file's contents rather than a path."
            " Open the file in binary mode and pass the file object or its bytes."
        )
    raise ValueError(message)


def _check_range(duration_ms: int, start_ms: int, end_ms: typing.Optional[int]) -> None:
    # The longest range allowed ends at the duration that the final chunk reports.
    # A recording shorter than half a millisecond has a duration of 0 ms but still starts at 0.
    if start_ms > 0 and start_ms >= duration_ms:
        raise ValueError(f"start_ms must be less than the recording's duration of {duration_ms} ms, got {start_ms}.")
    if end_ms is not None and end_ms > duration_ms:
        raise ValueError(f"end_ms must not exceed the recording's duration of {duration_ms} ms, got {end_ms}.")


def _wav_chunks(
    data: memoryview,
    wav: WavAudio,
    max_chunk_ms: int,
    start_ms: int,
    end_ms: typing.Optional[int],
    split: ChunkSplit,
    *,
    pcm: bool = False,
) -> typing.Iterator[PlannedChunk]:
    if wav.sample_count == 0:
        raise ValueError("The audio is empty.")
    duration_ms = _to_ms(wav.sample_count, wav.sample_rate)
    _check_range(duration_ms, start_ms, end_ms)
    # The duration is rounded to the millisecond, so it can fall short of the final sample.
    if end_ms is None or end_ms >= duration_ms:
        last = wav.sample_count
    else:
        last = min(_to_sample(end_ms, wav.sample_rate), wav.sample_count)
    first = _to_sample(start_ms, wav.sample_rate)
    if split == "even":
        cuts = _even_wav_cuts(wav, max_chunk_ms, first, last)
    else:
        _check_wav_size(wav, max_chunk_ms, last - first)
        cuts = _fixed_wav_cuts(wav, max_chunk_ms, start_ms, first, last)
    return _plan(
        cuts,
        functools.partial(_to_ms, sample_rate=wav.sample_rate),
        (lambda start, end: bytes(data[start * wav.frame_bytes : end * wav.frame_bytes]))
        if pcm and not wav.is_float
        else functools.partial(wav_chunk, data, wav),
        pcm=wav if pcm else None,
    )


def _wav_samples_that_fit(wav: WavAudio) -> int:
    # An MP3 chunk needs no such limit: at the highest bitrate, 5 minutes of MP3 is about 12 MB.
    # The header holds the RIFF, fmt and data chunk headers, and the data can need a padding byte.
    header_bytes = 28 + len(wav.fmt) + 1
    return (MAX_CHUNK_BYTES - header_bytes) // wav.frame_bytes


def _check_wav_size(wav: WavAudio, max_chunk_ms: int, range_samples: int) -> None:
    fitting = _wav_samples_that_fit(wav)
    if min(ceil_div(max_chunk_ms * wav.sample_rate, 1000), range_samples) <= fitting:
        return
    fitting_ms = fitting * 1000 // wav.sample_rate
    raise ValueError(
        f'max_chunk_ms must be at most {fitting_ms} for this WAV file with split="fixed", so that the request for'
        f' each chunk fits within the API limit of {MAX_REQUEST_BYTES:,} bytes. split="even" cuts shorter chunks'
        ' that fit instead, and mono or stereo audio mixed down with downmix_strategy="mix" fits 5-minute chunks.'
    )


def _flac_chunks(
    audio: FlacAudio,
    max_chunk_ms: int,
    start_ms: int,
    end_ms: typing.Optional[int],
    split: ChunkSplit,
    *,
    for_upload: bool,
) -> typing.Iterator[PlannedChunk]:
    samples = audio.samples

    def ms_at(i: int) -> int:
        return _to_ms(samples[i], audio.sample_rate)

    def nearest(ms: int, start: int = 0) -> int:
        target = ms * audio.sample_rate
        i = start
        while i + 1 < len(samples) and abs(samples[i + 1] * 1000 - target) < abs(samples[i] * 1000 - target):
            i += 1
        return i

    duration = ms_at(-1)
    _check_range(duration, start_ms, end_ms)
    first = 0 if start_ms == 0 else nearest(start_ms)
    last = len(samples) - 1 if end_ms is None or end_ms >= duration else nearest(end_ms)
    if first >= last:
        raise ValueError("The selected range must contain at least one FLAC frame.")

    longest = _to_sample(max_chunk_ms, audio.sample_rate)

    def fits(start: int, end: int) -> bool:
        return audio.offsets[end] - audio.offsets[start] + HEADER_BYTES <= MAX_CHUNK_BYTES

    def can_cut(i: int) -> bool:
        # A retry must select the same frame from its rounded millisecond timestamp.
        return not for_upload or i == last or nearest(ms_at(i), i - 1) == i

    cuts = [first]
    previous_end = first
    for end in range(first + 1, last + 1):
        if not can_cut(end):
            continue
        if samples[end] - samples[previous_end] > longest:
            raise ValueError("max_chunk_ms is shorter than a FLAC frame or the gap between resumable cuts.")
        if not fits(previous_end, end):
            raise ValueError("FLAC frames between cuts exceed the upload size limit.")
        if samples[end] - samples[cuts[-1]] > longest:
            cuts.append(previous_end)
        elif not fits(cuts[-1], end):
            if split == "fixed":
                raise ValueError("FLAC chunk exceeds the upload size limit. Reduce max_chunk_ms.")
            cuts.append(previous_end)
        previous_end = end
    cuts.append(last)

    # Full chunks give the minimum count. Move cuts left toward equal durations
    # only while the chunk to their right still fits both limits.
    if split == "even":
        for i in range(len(cuts) - 2, 0, -1):
            right = cuts[i + 1]
            target = samples[right] - round_div(samples[right] - samples[first], i + 1)
            for prev in range(cuts[i] - 1, cuts[i - 1], -1):
                if not can_cut(prev):
                    continue
                if (
                    abs(samples[prev] - target) >= abs(samples[cuts[i]] - target)
                    or samples[right] - samples[prev] > longest
                    or not fits(prev, right)
                ):
                    break
                cuts[i] = prev
    # Keep earlier fixed cuts intact. Give a short tail just enough whole frames to upload.
    if for_upload and split == "fixed" and len(cuts) > 2 and samples[last] - samples[cuts[-2]] < audio.sample_rate:
        for cut in range(cuts[-2] - 1, cuts[-3], -1):
            if samples[last] - samples[cut] >= audio.sample_rate and can_cut(cut):
                if samples[last] - samples[cut] <= longest and fits(cut, last):
                    cuts[-2] = cut
                break
    # Standalone clips can be shorter than the API's one-second minimum.
    if for_upload and any(samples[b] - samples[a] < audio.sample_rate for a, b in zip(cuts, cuts[1:])):
        if split == "fixed":
            raise ValueError('A fixed FLAC chunk is under one second. Try split="even" or adjust max_chunk_ms.')

        # Frame rounding left a short chunk. For each end, remember the earliest reachable
        # start that fits both caps. A later start can only make the chunk shorter.
        previous = [-1] * (last + 1)
        previous[first] = first
        start = first
        for end in range(first + 1, last + 1):
            if not can_cut(end):
                continue
            while start < end and (
                previous[start] < 0 or samples[end] - samples[start] > longest or not fits(start, end)
            ):
                start += 1
            if samples[end] - samples[start] >= audio.sample_rate:
                previous[end] = start
        if previous[last] < 0:
            raise ValueError(
                "FLAC uploads need at least one second per chunk. Increase max_chunk_ms or extend the range."
            )
        cuts = [last]
        while cuts[-1] != first:
            cuts.append(previous[cuts[-1]])
        cuts.reverse()
    return _plan(zip(cuts, cuts[1:]), ms_at, audio.chunk)


def _mp3_chunks(
    data: memoryview, mp3: Mp3Audio, max_chunk_ms: int, start_ms: int, end_ms: typing.Optional[int], split: ChunkSplit
) -> typing.Iterator[PlannedChunk]:
    if mp3.frame_count == 0:
        raise ValueError("The audio is empty.")
    duration_ms = _mp3_time_ms(mp3, mp3.frame_count)
    _check_range(duration_ms, start_ms, end_ms)
    # Rounding down keeps every chunk within max_chunk_ms, so a max_chunk_ms of 300000 stays within
    # the API's limit.
    frames_per_chunk = max_chunk_ms * mp3.sample_rate // (1000 * mp3.samples_per_frame)
    frame_ms = _frames_ms(mp3, 1)
    if frames_per_chunk == 0:
        raise ValueError(f"max_chunk_ms must be at least {frame_ms} ms, the length of one frame of this MP3 file.")
    # Times given by the caller are often ones a chunk reported, which are rounded to the
    # millisecond, so they move to the nearest frame boundary rather than the one before. The start
    # and end of the recording can fall partway through a frame, so they keep that whole frame.
    first = 0 if start_ms == 0 else _frame_at(mp3, start_ms)
    last = mp3.frame_count if end_ms is None or end_ms >= duration_ms else min(_frame_at(mp3, end_ms), mp3.frame_count)
    if last <= first:
        raise ValueError(
            f"start_ms and end_ms must be at least {frame_ms} ms apart, the length of one frame of this MP3 file."
        )
    # A chunk that could hold only the frames needed before its first new frame would never advance.
    # Filling fails only when this check does, which also rejects a max_chunk_ms that happens to work
    # for this range's cuts but not for every frame in it.
    needed_before = max(mp3.frames_needed_before(frame) for frame in range(first, last))
    filled = _fill_mp3_chunks(mp3, frames_per_chunk, first, last)
    if filled is None or frames_per_chunk <= needed_before:
        raise ValueError(
            f"max_chunk_ms must be at least {_frames_ms(mp3, needed_before + 1)} ms for this MP3 file. Its frames"
            f" need up to {needed_before} frames before them to decode, and a chunk must hold those along with"
            " at least one new frame."
        )
    return _plan(
        _even_mp3_cuts(mp3, filled, frames_per_chunk, first, last) if split == "even" else filled,
        functools.partial(_mp3_time_ms, mp3),
        functools.partial(mp3_chunk, data, mp3),
    )


def _frame_at(mp3: Mp3Audio, ms: int) -> int:
    return round_div(ms * mp3.sample_rate + 1000 * mp3.leading_samples, 1000 * mp3.samples_per_frame)


def _frames_ms(mp3: Mp3Audio, frames: int) -> int:
    return ceil_div(frames * mp3.samples_per_frame * 1000, mp3.sample_rate)


def _mp3_time_ms(mp3: Mp3Audio, frame: int) -> int:
    # Times are measured from where a player starts the recording, after the samples the encoder and
    # decoder add, so the first chunk can start before 0 ms. The player also stops before the
    # samples added at the end.
    return _to_ms(min(frame * mp3.samples_per_frame, mp3.end_sample) - mp3.leading_samples, mp3.sample_rate)


def _even_mp3_cuts(
    mp3: Mp3Audio, filled: typing.List[typing.Tuple[int, int]], frames_per_chunk: int, first: int, last: int
) -> typing.List[typing.Tuple[int, int]]:
    # Filling every chunk gives the fewest chunks but can leave a short last chunk. The shortest
    # chunk length that needs no more chunks than that shares the frames out evenly instead.
    cuts = filled
    low, high = 1, frames_per_chunk
    while low < high:
        middle = (low + high) // 2
        shorter = _fill_mp3_chunks(mp3, middle, first, last)
        if shorter is not None and len(shorter) <= len(cuts):
            cuts, high = shorter, middle
        else:
            low = middle + 1
    return cuts


def _fill_mp3_chunks(
    mp3: Mp3Audio, frames_per_chunk: int, first: int, last: int
) -> typing.Optional[typing.List[typing.Tuple[int, int]]]:
    """Cuts chunks of `frames_per_chunk` frames, or None when a chunk cannot hold a new frame."""
    cuts: typing.List[typing.Tuple[int, int]] = []
    new = first
    while new < last:
        # Without the frames before it, the first new frame decodes wrongly. They repeat the end of
        # the previous chunk.
        start = new - mp3.frames_needed_before(new)
        if start + frames_per_chunk <= new:
            return None
        end = min(start + frames_per_chunk, last)
        cuts.append((start, end))
        new = end
    return cuts


def _even_wav_cuts(wav: WavAudio, max_chunk_ms: int, first: int, last: int) -> typing.Iterator[typing.Tuple[int, int]]:
    # When max_chunk_ms is not a whole number of samples, a chunk can be up to one sample longer.
    most = min(ceil_div(max_chunk_ms * wav.sample_rate, 1000), _wav_samples_that_fit(wav))
    count = ceil_div(last - first, most)
    for index in range(count):
        yield first + (last - first) * index // count, first + (last - first) * (index + 1) // count


def _fixed_wav_cuts(
    wav: WavAudio, max_chunk_ms: int, start_ms: int, first: int, last: int
) -> typing.Iterator[typing.Tuple[int, int]]:
    start = first
    index = 0
    while start < last:
        # Each cut is computed from start_ms rather than from the previous cut, so rounding does not
        # accumulate.
        end = min(_to_sample(start_ms + (index + 1) * max_chunk_ms, wav.sample_rate), last)
        yield start, end
        index += 1
        start = end


def _plan(
    cuts: typing.Iterable[typing.Tuple[int, int]],
    to_ms: typing.Callable[[int], int],
    build: typing.Callable[[int, int], bytes],
    pcm: typing.Optional[WavAudio] = None,
) -> typing.Iterator[PlannedChunk]:
    # Cuts are in samples for WAV and frames for MP3 and FLAC.
    for index, (start, end) in enumerate(cuts):
        yield PlannedChunk(index, to_ms(start), to_ms(end), functools.partial(build, start, end), pcm)


def _to_sample(ms: int, sample_rate: int) -> int:
    return ms * sample_rate // 1000


def _to_ms(sample: int, sample_rate: int) -> int:
    return round_div(sample * 1000, sample_rate)
