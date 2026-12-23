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


# For each bit offset and byte, count bits through the first 1. Zero means
# the unary code continues in the next byte.
def _unary_lengths() -> typing.List[typing.List[int]]:
    bits = [f"{byte:08b}" for byte in range(256)]
    return [[byte[offset:].find("1") + 1 for byte in bits] for offset in range(8)]


_UNARY_LENGTHS = _unary_lengths()


# Sync bytes and even a valid CRC can occur inside samples. Walk the subframes
# (RFC 9639 section 9.2) without decoding the audio to locate the real footer.
@dataclasses.dataclass
class _FrameBits:
    data: memoryview
    pos: int

    def read(self, width: int) -> int:
        value = 0
        for _ in range(width):
            value = (value << 1) | ((self.data[self.pos // 8] >> (7 - self.pos % 8)) & 1)
            self.pos += 1
        return value

    def skip_rice(self, count: int, rice: int) -> int:
        """Skip a partition of Rice codes and return the number of bits consumed."""
        data, pos = self.data, self.pos
        lengths = _UNARY_LENGTHS
        for _ in range(count):
            length = lengths[pos % 8][data[pos // 8]]
            while not length:
                pos += 8 - pos % 8
                length = lengths[0][data[pos // 8]]
            pos += length + rice
        consumed = pos - self.pos
        self.pos = pos
        return consumed

    def skip_subframe(self, size: int, depth: int) -> None:
        header = self.read(8)
        kind = header >> 1
        if header & 1:
            depth -= self.skip_rice(1, 0)  # Wasted bits use a single unary code.
        if depth <= 0:
            raise ValueError("Invalid FLAC subframe depth.")
        if kind in (0, 1):  # Constant or verbatim.
            self.pos += depth if kind == 0 else size * depth
            return
        if 8 <= kind <= 12:
            order = kind - 8  # Fixed predictor.
        elif 32 <= kind <= 63:
            order = kind - 31  # Linear predictor.
        else:
            raise ValueError("Invalid FLAC subframe type.")
        self.pos += order * depth
        if kind >= 32:
            precision = self.read(4) + 1
            if precision == 16 or self.read(5) >= 16:
                raise ValueError("Invalid FLAC predictor.")
            self.pos += order * precision

        # The first partition omits the predictor's warm-up samples.
        width = 4 + self.read(2)
        partitions = 1 << self.read(4)
        length, remainder = divmod(size, partitions)
        if width > 5 or remainder or length <= order:
            raise ValueError("Invalid FLAC residual coding.")
        for i in range(partitions):
            count = length - order if i == 0 else length
            rice = self.read(width)
            if rice == (1 << width) - 1:  # Uncompressed residuals
                bits = self.read(5)
                self.pos += count * bits
            else:
                self.skip_rice(count, rice)


def _frame_end(data: memoryview, start: int, size: int, depth: int, assignment: int) -> int:
    bits = _FrameBits(data, start * 8)
    channels = assignment + 1 if assignment < 8 else 2
    # The difference channel in stereo needs one extra bit.
    side = {8: 1, 9: 0, 10: 1}.get(assignment)
    try:
        for channel in range(channels):
            bits.skip_subframe(size, depth + (channel == side))
        if bits.read(-bits.pos % 8):
            raise ValueError("Invalid FLAC padding.")
    except IndexError as exc:
        raise ValueError("Truncated FLAC subframe.") from exc
    return bits.pos // 8 + 2  # Include the CRC-16.


def parse_flac(source: memoryview, offset: int, *, first_channel: bool) -> FlacAudio:
    data = source[offset:]
    if len(data) < HEADER_BYTES or int.from_bytes(data[4:8], "big") & 0x7FFFFFFF != 34:
        raise ValueError("Invalid FLAC STREAMINFO block.")
    min_block = int.from_bytes(data[8:10], "big")
    max_block = int.from_bytes(data[10:12], "big")
    rate = int.from_bytes(data[18:21], "big") >> 4
    channels = 1 + ((data[20] >> 1) & 7)
    depth = 1 + ((data[20] & 1) << 4) + (data[21] >> 4)
    total = int.from_bytes(data[21:26], "big") & 0xFFFFFFFFF
    if depth < 4:
        raise ValueError("Invalid FLAC bit depth.")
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
    if not 16 <= min_block <= max_block or audio.variable != (min_block != max_block):
        raise ValueError("Invalid FLAC STREAMINFO block sizes.")
    rates = (rate, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000)
    depths = (depth, 8, 12, 0, 16, 20, 24, 32)
    while pos < len(data):
        if data[pos : pos + 2] != sync:
            raise ValueError("Invalid FLAC frame sync.")
        number = audio.number(len(audio.header_ends), 0)
        extra = pos + 4 + len(number)
        if extra + 3 > len(data) or data[pos + 4 : extra] != number:
            raise ValueError("Invalid FLAC frame number.")
        block, frequency = divmod(data[pos + 2], 16)
        assignment = data[pos + 3] >> 4
        frame_channels = assignment + 1 if assignment < 8 else 2
        if not block or frequency == 15 or assignment > 10 or data[pos + 3] & 1 or frame_channels != channels:
            raise ValueError("Invalid FLAC frame header.")
        rate_start = extra + {6: 1, 7: 2}.get(block, 0)
        header_end = rate_start + {12: 1, 13: 2, 14: 2}.get(frequency, 0)
        if header_end + 5 > len(data) or _crc8(data[pos:header_end]) != data[header_end]:
            raise ValueError("Invalid FLAC header checksum.")
        if frequency < 12:
            frame_rate = rates[frequency]
        else:
            frame_rate = int.from_bytes(data[rate_start:header_end], "big") * {12: 1000, 13: 1, 14: 10}[frequency]
        if frame_rate != rate:
            raise ValueError("FLAC frame sample rate does not match STREAMINFO.")
        if depths[(data[pos + 3] >> 1) & 7] != depth:
            raise ValueError("FLAC frame bit depth does not match STREAMINFO.")
        size = _block_size(block, data[extra:rate_start])
        samples = audio.samples[-1] + size
        if samples > 0xFFFFFFFFF:
            raise ValueError("Invalid FLAC sample count.")
        end = _frame_end(data, header_end + 1, size, depth, assignment)
        if end > len(data) or _crc16(data[pos:end]):
            raise ValueError("Corrupt or truncated FLAC frame.")
        # Recognize padding or an ID3v1 tag only after a complete, checksum-valid frame.
        if end < len(data) and data[end] != 0xFF:
            tail = data[end:]
            if not (len(tail) == 128 and tail[:3] == b"TAG") and any(tail):
                raise ValueError("Unexpected data after a FLAC frame.")
            data = data[:end]
        # Only the final block may be shorter than the declared minimum.
        if size > max_block or (size < min_block and end != len(data)):
            raise ValueError("FLAC block size does not match STREAMINFO.")
        audio.header_ends.append(header_end)
        audio.samples.append(samples)
        pos = end
        audio.offsets.append(pos)
    if total and total != audio.samples[-1]:
        raise ValueError("FLAC sample count does not match the recording.")
    return audio
