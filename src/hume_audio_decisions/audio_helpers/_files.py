# Maintained by hand and listed in .fernignore, so SDK regeneration leaves it in place.

import io
import typing

from ..core.file import File, FileContent
from ._downmix import DownmixStrategy, check_downmix_strategy, downmix_wav
from ._flac import flac_offset, parse_flac
from ._integers import check_integer
from ._wav import WavAudio, is_wav, parse_wav, samples_wav, wav_chunk


class PcmFormat(typing.TypedDict):
    """Headerless signed 16-bit little-endian samples. Interleaved stereo requires downmixing."""

    sample_rate: int
    channels: int


def prepare_pcm(
    file: File, pcm: PcmFormat, strategy: typing.Optional[DownmixStrategy]
) -> typing.Tuple[memoryview, WavAudio]:
    if not isinstance(file, bytes):
        raise TypeError("For PCM, pass file as bytes.")
    if not isinstance(pcm, dict) or set(pcm) != {"sample_rate", "channels"}:
        raise ValueError("pcm requires sample_rate and channels.")
    rate = check_integer("pcm.sample_rate", pcm["sample_rate"])
    channels = check_integer("pcm.channels", pcm["channels"])
    if rate not in (16000, 44100, 48000):
        raise ValueError("pcm.sample_rate must be 16000, 44100 or 48000 Hz.")
    if channels not in (1, 2):
        raise ValueError("pcm.channels must be 1 or 2.")
    if channels == 2 and strategy is None:
        raise ValueError('Raw PCM uploads require mono audio. Use downmix_strategy="mix" or send a stereo WAV.')
    frames, remainder = divmod(len(file), 2 * channels)
    if not frames or remainder:
        raise ValueError("PCM must contain complete, nonempty frames of one 16-bit sample per channel.")
    audio = samples_wav(channels, rate, 2, False, frames)
    return downmix_wav(memoryview(file), audio, strategy, force_mono=True)


def pcm_upload(data: bytes, audio: WavAudio) -> File:
    # A mix can exceed full scale. Keep it in a float WAV, never label it as raw int16.
    if audio.is_float:
        return ("audio.wav", data, "audio/wav")
    return ("audio.pcm", data, f"audio/pcm;rate={audio.sample_rate};channels={audio.channels}")


def read_file(file: File) -> typing.Tuple[memoryview, bool]:
    """The file's contents, and whether they were given as a str."""
    content = _content(file)
    if not isinstance(content, (str, bytes)):
        # Read the way httpx reads a file it uploads, so the chunks cover what `create` would send.
        try:
            content.seek(0)
        except (AttributeError, io.UnsupportedOperation):
            pass
        content = content.read()
    if isinstance(content, str):
        return memoryview(content.encode("utf-8")), True
    return memoryview(content), False


def with_content(file: File, data: bytes) -> File:
    if not isinstance(file, tuple):
        return data
    return (file[0], data, *file[2:])


def downmix_file(
    file: File, downmix_strategy: typing.Optional[DownmixStrategy], pcm: typing.Optional[PcmFormat] = None
) -> File:
    """`file` with a WAV recording mixed down as `downmix_strategy` asks, to send with `create`."""
    check_downmix_strategy(downmix_strategy)
    if pcm is not None:
        samples, audio = prepare_pcm(file, pcm, downmix_strategy)
        data_bytes = wav_chunk(samples, audio, 0, audio.sample_count) if audio.is_float else bytes(samples)
        return pcm_upload(data_bytes, audio)
    if downmix_strategy is None:
        return file
    data, _ = read_file(file)
    if downmix_strategy == "first_channel":
        offset = flac_offset(data)
        if offset is not None:
            # A mono STREAMINFO header alone cannot guarantee every frame is mono.
            parse_flac(data, offset, first_channel=True)
    if is_wav(data):
        try:
            wav = parse_wav(data)
        except ValueError:
            # A WAV file this parser cannot read may still be one the API can decode, so it is left to the API.
            pass
        else:
            samples, converted = downmix_wav(data, wav, downmix_strategy)
            if converted is not wav:
                return with_content(file, wav_chunk(samples, converted, 0, converted.sample_count))
    if isinstance(_content(file), (str, bytes)):
        return file
    # A stream that has been read cannot always be read again, so what was read is sent instead.
    return with_content(file, bytes(data))


def _content(file: File) -> FileContent:
    return file[1] if isinstance(file, tuple) else file
