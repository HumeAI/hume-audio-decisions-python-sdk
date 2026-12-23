# Maintained by hand and listed in .fernignore, so SDK regeneration leaves it in place.

import dataclasses
import typing

from ._mp3 import skip_id3v2

# Native FLAC (RFC 9639 sections 8 and 9). Keep the compressed subframes, replacing
# only the stream metadata, frame/sample numbers and the checksums that cover them.
HEADER_BYTES = 42  # fLaC + the mandatory STREAMINFO block


def flac_offset(data: memoryview) -> typing.Optional[int]:
    offset = skip_id3v2(data)
    return offset if data[offset : offset + 4] == b"fLaC" else None


def _crc_table(bits: int, polynomial: int) -> typing.List[int]:
    table = []
    for byte in range(256):
        value = byte << (bits - 8)
        for _ in range(8):
            value <<= 1
            if value & (1 << bits):
                value ^= polynomial
        table.append(value)
    return table


_HEADER_CRC = _crc_table(8, 0x107)
_FRAME_CRC = _crc_table(16, 0x18005)


def _crc8(data: typing.Sequence[int]) -> int:
    crc = 0
    for byte in data:
        crc = _HEADER_CRC[crc ^ byte]
    return crc


def _crc16(data: memoryview) -> int:
    crc = 0
    for byte in data:
        crc = ((crc & 255) << 8) ^ _FRAME_CRC[(crc >> 8) ^ byte]
    return crc


def _number(value: int) -> bytes:
    # FLAC extends UTF-8's integer coding to 36 bits.
    if value < 128:
        return bytes([value])
    tail = bytearray()
    while value >= 1 << (6 - len(tail)):
        tail.append(0x80 | (value & 63))
        value >>= 6
    return bytes([(256 - (128 >> len(tail))) | value]) + tail[::-1]


@dataclasses.dataclass
class FlacAudio:
    data: memoryview
    sample_rate: int
    variable: bool
    offsets: typing.List[int]
    samples: typing.List[int]
    header_ends: typing.List[int]

    def number(self, index: int, first: int) -> bytes:
        return _number(self.samples[index] - self.samples[first] if self.variable else index - first)

    def chunk(self, first: int, last: int) -> bytes:
        out = bytearray(self.data[:HEADER_BYTES])
        out[4] = 0x80  # STREAMINFO is now the last metadata block.
        out[12:18] = bytes(6)  # Frame byte sizes and the original MD5 no longer apply.
        out[26:42] = bytes(16)
        count = self.samples[last] - self.samples[first]
        out[21:26] = ((out[21] & 0xF0) << 32 | count).to_bytes(5, "big")
        if first == 0:
            # The first chunk keeps the original numbering and checksums.
            out.extend(self.data[self.offsets[0] : self.offsets[last]])
            return bytes(out)
        for i in range(first, last):
            start, end = self.offsets[i : i + 2]
            frame = len(out)
            out.extend(self.data[start : start + 4])
            out.extend(self.number(i, first))
            out.extend(self.data[start + 4 + len(self.number(i, 0)) : self.header_ends[i]])
            out.append(_crc8(out[frame:]))
            out.extend(self.data[self.header_ends[i] + 1 : end - 2])
            crc = _crc16(memoryview(out)[frame:])
            out.extend(crc.to_bytes(2, "big"))
        return bytes(out)


def _block_size(code: int, extra: memoryview) -> int:
    if code == 1:
        return 192
    if code <= 5:
        return 576 << (code - 2)
    if code <= 7:
        return int.from_bytes(extra[: code - 5], "big") + 1
    return 256 << (code - 8)


def parse_flac(source: memoryview, offset: int, *, first_channel: bool) -> FlacAudio:
    data = source[offset:]
    if len(data) < HEADER_BYTES or int.from_bytes(data[4:8], "big") & 0x7FFFFFFF != 34:
        raise ValueError("Invalid FLAC STREAMINFO block.")
    rate = int.from_bytes(data[18:21], "big") >> 4
    channels = 1 + ((data[20] >> 1) & 7)
    total = int.from_bytes(data[21:26], "big") & 0xFFFFFFFFF
    if not rate:
        raise ValueError("Invalid FLAC sample rate.")
    if first_channel and channels != 1:
        raise ValueError('downmix_strategy "first_channel" requires a mono FLAC file.')
    pos = 4
    while True:
        if pos + 4 > len(data) or data[pos] & 127 == 127:
            raise ValueError("Invalid FLAC metadata.")
        final = data[pos] & 128
        pos += 4 + int.from_bytes(data[pos + 1 : pos + 4], "big")
        if final:
            break
    if pos + 8 > len(data) or data[pos : pos + 2] not in (b"\xff\xf8", b"\xff\xf9"):
        raise ValueError("Missing FLAC audio frames.")

    sync = bytes(data[pos : pos + 2])
    audio = FlacAudio(data, rate, sync[1] == 0xF9, [pos], [0], [])
    while pos < len(data):
        number = audio.number(len(audio.header_ends), 0)
        extra = pos + 4 + len(number)
        if extra + 3 > len(data) or data[pos + 4 : extra] != number:
            raise ValueError("Invalid FLAC frame number.")
        block, frequency = divmod(data[pos + 2], 16)
        assignment = data[pos + 3] >> 4
        frame_channels = assignment + 1 if assignment < 8 else 2
        if not block or frequency == 15 or assignment > 10 or data[pos + 3] & 1 or frame_channels != channels:
            raise ValueError("Invalid FLAC frame header.")
        header_end = extra + {6: 1, 7: 2}.get(block, 0) + {12: 1, 13: 2, 14: 2}.get(frequency, 0)
        if header_end + 5 > len(data) or _crc8(data[pos:header_end]) != data[header_end]:
            raise ValueError("Invalid FLAC header checksum.")
        samples = audio.samples[-1] + _block_size(block, data[extra:header_end])
        if samples > 0xFFFFFFFFF:
            raise ValueError("Invalid FLAC sample count.")
        audio.header_ends.append(header_end)
        audio.samples.append(samples)

        # Sync bytes can also occur in compressed audio. A boundary must end a complete frame.
        crc = 0
        for i in range(pos, len(data)):
            if crc == 0 and i >= header_end + 5 and data[i : i + 2] == sync:
                break
            crc = ((crc & 255) << 8) ^ _FRAME_CRC[(crc >> 8) ^ data[i]]
        else:
            if crc:
                raise ValueError("Corrupt or truncated FLAC frame.")
            i = len(data)
        pos = i
        audio.offsets.append(pos)
    if total and total != audio.samples[-1]:
        raise ValueError("FLAC sample count does not match the recording.")
    return audio
