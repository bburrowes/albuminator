"""Reading, resampling, joining and writing audio with libsndfile.

Files are decoded a block at a time, so an album is never held in memory whole.
Positions in the album are whole samples at the rate it is written in, and the
chart is worked out from those same samples, so the two cannot drift apart.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import soundfile

from albuminator.songs import AlbumError

Samples = np.ndarray[Any, np.dtype[np.float32]]
Codec = Literal["opus", "vorbis"]

EXTENSIONS: Final[dict[Codec, str]] = {"opus": ".opus", "vorbis": ".ogg"}
OPUS_RATE: Final = 48000
BLOCK: Final = 65536  # Frames decoded, resampled and encoded at a time.
_PART: Final = 600  # Seconds of a long file that are decoded in one go.
LOOK: Final = 8000  # Rate of the simplified audio that is searched and measured.

# The resampler: passes everything up to 97% of the lower Nyquist frequency
# (21.4 kHz from 44.1 kHz), and keeps what it removes 120 dB down.
_CUTOFF: Final = 0.97
_ZEROS: Final = 128  # Zero crossings of the sinc on each side.
_BETA: Final = 12.0  # Kaiser window.
_WORKERS: Final = 4  # Blocks converted at once.


# --- Reading


class _InOrder(soundfile.SoundFile):  # type: ignore[misc]
    """An audio file that is read without seeking after each read.

    soundfile seeks to where it already is after every read of a seekable file.
    That is slow, and it is one more thing that can fail.
    """

    def seekable(self) -> bool:
        return False


@contextmanager
def _opened(path: Path) -> Iterator[soundfile.SoundFile]:
    """An audio file, open for reading. Errors say which file they are about."""
    try:
        with _InOrder(str(path)) as file:
            yield file
    except soundfile.SoundFileError as error:
        raise AlbumError(
            f"{path.parent.name}/{path.name} could not be read. If it plays normally, "
            f"converting it to another file with an audio converter should help. ({error})"
        ) from error


def read(file: soundfile.SoundFile, count: int) -> Samples:
    """The next frames of a file: fewer than ``count`` at its end.

    An error must stop the work. If libsndfile goes on after one, even from a
    new place, the audio after it can be hundreds of samples out of position.
    """
    found: Samples = file.read(count, dtype="float32", always_2d=True)
    return found


def codec_of(path: Path) -> str:
    """An audio file's codec, from its contents: ``opus``, ``vorbis``, ``mp3``..."""
    with _opened(path) as file:
        return str(file.subtype if file.format == "OGG" else file.format).lower()


def sample_rate(path: Path) -> int:
    """A file's sample rate."""
    with _opened(path) as file:
        return int(file.samplerate)


def duration(paths: Iterable[Path]) -> float:
    """Seconds the longest of some files lasts."""
    longest = 0.0
    for path in paths:
        with _opened(path) as file:
            longest = max(longest, file.frames / file.samplerate)
    return longest


def look(paths: Iterable[Path], start: float = 0.0, seconds: float | None = None) -> Samples:
    """A part of a song as simple mono audio, every stem mixed together.

    Sample ``n`` is the average from ``n / LOOK`` to ``(n + 1) / LOOK`` seconds
    after ``start``, whatever rate the file has, so files can be compared.
    """
    mixed = np.zeros(0, np.float32)
    for path in paths:
        with _opened(path) as file:
            rate = file.samplerate
            first = max(int(start * rate), 0)
            if first >= file.frames:
                continue
            stop = file.frames
            if seconds is not None:
                stop = min(stop, first + int(math.ceil(seconds * rate)) + 1)
        # A whole album is decoded in several parts at once, as it takes long.
        size = _PART * rate
        ranges = [(at, min(at + size, stop)) for at in range(first, stop, size)]
        if len(ranges) > 1:
            with ThreadPoolExecutor(6) as pool:
                parts = list(pool.map(lambda part, path=path: _mono(path, *part), ranges))
        else:
            parts = [_mono(path, *part) for part in ranges]
        found = simplify(np.concatenate(parts), rate, LOOK, start * rate - first)
        if len(found) > len(mixed):
            mixed, found = found, mixed
        mixed[: len(found)] += found
    return mixed


def _mono(path: Path, start: int, stop: int) -> Samples:
    """Some frames of a file with its channels averaged. Missing ones are silent."""
    out = np.zeros(stop - start, np.float32)
    at = 0
    with _opened(path) as file:
        file.seek(start)
        while at < len(out):
            block = read(file, min(len(out) - at, BLOCK * 8))
            if not len(block):
                break
            out[at : at + len(block)] = block.mean(axis=1)
            at += len(block)
    return out


def simplify(audio: Samples, rate: float, to: float, skip: float = 0.0) -> Samples:
    """Average audio down to a lower rate, keeping its exact timing."""
    count = int((len(audio) - skip) * to / rate)
    if count <= 0:
        return np.zeros(0, np.float32)
    total = np.concatenate([[0.0], np.cumsum(audio, dtype=np.float64)])
    edges = skip + np.arange(count + 1) * (rate / to)
    whole = np.minimum(edges.astype(np.int64), len(audio) - 1)
    at_edges = total[whole] + (edges - whole) * (total[whole + 1] - total[whole])
    averages: Samples = (np.diff(at_edges) * (to / rate)).astype(np.float32)
    return averages


def level(audio: Samples) -> float:
    """Average loudness in dB, where 0 is full scale and -100 is silence."""
    if not len(audio):
        return -100.0
    return 20 * math.log10(max(float(np.sqrt(np.mean(np.square(audio)))), 1e-5))


def peaks(audio: Samples, step: int = LOOK // 100) -> np.ndarray[Any, np.dtype[np.float64]]:
    """The loudest point of each hundredth of a second, in dB."""
    count = len(audio) // step
    loudest = np.abs(audio[: count * step]).reshape(count, step).max(axis=1)
    return np.asarray(20 * np.log10(np.maximum(loudest, 1e-5)), np.float64)


# --- Resampling


class _Reader:
    """Frames of a file by number, read in order, with zeros past either end."""

    def __init__(self, file: soundfile.SoundFile) -> None:
        self.file = file
        self.start = 0  # Number of the first frame in ``held``.
        self.held: Samples = np.zeros((0, file.channels), np.float32)
        self.ended = False

    @property
    def read(self) -> int:
        """How many frames have been read so far."""
        return self.start + len(self.held)

    def frames(self, low: int, high: int) -> Samples:
        """Frames ``low`` to ``high``, zeros where there are none. Drops those before ``low``."""
        while not self.ended and self.read < high:
            block = read(self.file, BLOCK)
            if not len(block):
                self.ended = True
                break
            self.held = np.concatenate([self.held, block])
        out = np.zeros((high - low, self.file.channels), np.float32)
        a, b = max(low, self.start), min(high, self.read)
        if a < b:
            out[a - low : b - low] = self.held[a - self.start : b - self.start]
        keep = min(max(low - self.start, 0), len(self.held))
        if keep:
            self.held = self.held[keep:]
            self.start += keep
        return out


def _phases(up: int, down: int) -> tuple[Samples, int]:
    """Each phase's filter, and the filter's half-width in input frames."""
    cutoff = min(1.0, up / down) * _CUTOFF  # As a share of the input's Nyquist frequency.
    half = math.ceil(_ZEROS / cutoff)
    k = np.arange(2 * half)
    filters = np.empty((up, 2 * half), np.float64)
    for phase in range(up):
        # Distance from each input frame to the output frame, in input frames.
        u = (half - 1 - k) + phase / up
        window = np.i0(_BETA * np.sqrt(np.clip(1 - (u / half) ** 2, 0.0, None))) / np.i0(_BETA)
        h = cutoff * np.sinc(cutoff * u) * window
        filters[phase] = h / h.sum()  # No change in level.
    return filters.astype(np.float32), half


def resampled(file: soundfile.SoundFile, rate: int) -> Iterator[Samples]:
    """A file's audio at another sample rate, a block at a time.

    Output frame ``n`` is the input at ``n / rate`` seconds exactly, so nothing
    moves in time. The output lasts as long as the input, rounded up to a frame.
    """
    g = math.gcd(file.samplerate, rate)
    up, down = rate // g, file.samplerate // g
    filters, half = _phases(up, down)
    taps = 2 * half
    reader = _Reader(file)
    # A whole number of phase cycles per block, so each block starts at phase 0.
    cycles = max(1, BLOCK // up)
    size = cycles * up
    # For output j of a block: its phase, and its first input frame from the block's.
    j = np.arange(size)
    phase_of, base_of = (j * down) % up, (j * down) // up
    # The outputs of each phase, which are evenly spaced.
    by_phase = [(int(p), np.flatnonzero(phase_of == p)) for p in range(up)]

    def convert(chunk: Samples, count: int) -> Samples:
        out = np.empty((count, chunk.shape[1]), np.float32)
        for channel in range(chunk.shape[1]):
            windows = np.lib.stride_tricks.sliding_window_view(chunk[:, channel], taps)
            for phase, outputs in by_phase:
                outputs = outputs[outputs < count]
                if len(outputs):
                    out[outputs, channel] = windows[base_of[outputs]] @ filters[phase]
        return out

    # Blocks are read in order, converted a few at a time, and given in order.
    pool = ThreadPoolExecutor(_WORKERS)
    waiting: deque[Future[Samples]] = deque()
    start = 0  # Output frame the block starts at.
    try:
        while True:
            first = start * down // up  # Input frame of the block's first output.
            chunk = reader.frames(first - half + 1, first - half + 1 + int(base_of[-1]) + taps)
            total = None if not reader.ended else -(-reader.read * up // down)
            count = size if total is None else min(size, total - start)
            if count > 0:
                waiting.append(pool.submit(convert, chunk, count))
                start += count
            if count < size:
                break
            if len(waiting) > _WORKERS:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
    finally:
        pool.shutdown(cancel_futures=True)


def _stereo(block: Samples) -> Samples:
    if block.shape[1] == 2:
        return block
    if block.shape[1] == 1:
        return np.repeat(block, 2, axis=1)
    mean: Samples = block.mean(axis=1, keepdims=True).astype(np.float32)
    return np.repeat(mean, 2, axis=1)


def blocks(path: Path, rate: int) -> Iterator[Samples]:
    """A whole file in stereo at a sample rate, a block at a time."""
    with _opened(path) as file:
        if file.samplerate == rate:
            while len(block := read(file, BLOCK)):
                yield _stereo(block)
        else:
            for block in resampled(file, rate):
                yield _stereo(block)


# --- Joining and writing


@dataclass(frozen=True)
class Clip:
    """A part of a song's audio and its place in the album, in samples.

    Attributes:
        audio: The song's files by stem.
        at: Where in the album its first sample goes.
        start: First sample used of the song.
        stop: Sample after the last one used.
        fade_in: Samples to fade in over.
        fade_out: Samples to fade out over.
    """

    audio: dict[str, Path]
    at: int
    start: int
    stop: int
    fade_in: int = 0
    fade_out: int = 0

    @property
    def end(self) -> int:
        """Where in the album it ends."""
        return self.at + self.stop - self.start


def _faded(block: Samples, position: int, clip: Clip) -> Samples:
    """Apply a clip's fades to a block that starts ``position`` samples into it."""
    length = clip.stop - clip.start
    n = np.arange(position, position + len(block))
    gain = np.ones(len(block), np.float32)
    if clip.fade_in and position < clip.fade_in:
        gain = np.minimum(gain, (n + 1) / clip.fade_in)
    if clip.fade_out and position + len(block) > length - clip.fade_out:
        gain = np.minimum(gain, np.maximum(length - n, 0) / clip.fade_out)
    faded: Samples = (block * gain[:, None]).astype(np.float32)
    return faded


def _clip_blocks(clip: Clip, stem: str, rate: int) -> Iterator[Samples]:
    """Exactly a clip's samples of one stem, silent where the song has none."""
    length = clip.stop - clip.start
    done = 0
    path = clip.audio.get(stem)
    if path is not None:
        position = 0
        for block in blocks(path, rate):
            low, high = max(clip.start - position, 0), min(clip.stop - position, len(block))
            position += len(block)
            if low < high:
                yield _faded(block[low:high], done, clip)
                done += high - low
            if position >= clip.stop:
                break
    while done < length:
        size = min(length - done, BLOCK)
        yield np.zeros((size, 2), np.float32)
        done += size


def joined(clips: Sequence[Clip], stem: str, rate: int, total: int) -> Iterator[Samples]:
    """One stem of the whole album. Clips that overlap are added together."""
    position = 0
    held: Samples = np.zeros((0, 2), np.float32)  # Mixed audio from ``position`` on.
    for index, clip in enumerate(clips):
        while position + len(held) < clip.at:  # Silence before the clip.
            size = min(clip.at - position - len(held), BLOCK)
            yield held
            position += len(held)
            held = np.zeros((size, 2), np.float32)
        following = clips[index + 1].at if index + 1 < len(clips) else total
        at = clip.at
        for block in _clip_blocks(clip, stem, rate):
            need = at + len(block) - position - len(held)
            if need > 0:
                held = np.concatenate([held, np.zeros((need, 2), np.float32)])
            held[at - position : at - position + len(block)] += block
            at += len(block)
            ready = min(at, following) - position  # Later clips cannot change these.
            if ready > 0:
                yield held[:ready]
                held, position = held[ready:], position + ready
    while position < total:
        if not len(held):
            held = np.zeros((min(total - position, BLOCK), 2), np.float32)
        yield held[: total - position]
        position += len(held)
        held = held[:0]


def compression(codec: Codec, bitrate: int) -> float:
    """libsndfile's compression level for a stereo file of about a bitrate.

    >>> round(compression("opus", 80), 3)
    0.864
    """
    if codec == "opus":
        return min(max(1.0 - (bitrate * 500 - 6000) / 250000, 0.0), 1.0)
    # Vorbis quality 0 to 10 is about 64 to 500 kbps in stereo.
    known = (64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 500)
    return 1.0 - float(np.interp(bitrate, known, range(11))) / 10


def write(
    path: Path,
    audio: Iterable[Samples],
    rate: int,
    codec: Codec,
    bitrate: int,
    wrote: Callable[[int], None] = lambda frames: None,
) -> int:
    """Encode audio to a file, and give the number of frames written."""
    total = 0
    with soundfile.SoundFile(
        str(path),
        "w",
        rate,
        2,
        format="OGG",
        subtype=codec.upper(),
        compression_level=compression(codec, bitrate),
    ) as out:
        for block in audio:
            clipped = np.clip(block, -1.0, 1.0)
            # libsndfile's Vorbis encoder overflows its stack on long writes.
            for at in range(0, len(clipped), 8192):
                out.write(clipped[at : at + 8192])
            total += len(block)
            wrote(total)
    return total


def excerpt(clips: Sequence[Clip], rate: int, start: int, stop: int) -> Samples:
    """A short part of the album with every stem mixed, for listening to.

    Resamples simply, so it is for previews and not for writing albums.
    """
    out = np.zeros((stop - start, 2), np.float32)
    for clip in clips:
        low, high = max(clip.at, start), min(clip.end, stop)
        if low >= high:
            continue
        first, last = low - clip.at + clip.start, high - clip.at + clip.start
        for path in clip.audio.values():
            with _opened(path) as file:
                ratio = file.samplerate / rate
                begin = int(first * ratio)
                if begin >= file.frames:
                    continue
                file.seek(begin)
                part = _stereo(read(file, int((last - first) * ratio) + 2))
            if not len(part):
                continue
            wanted = np.arange(first, last) * ratio - begin
            mixed = np.stack(
                [np.interp(wanted, np.arange(len(part)), part[:, c], right=0.0) for c in (0, 1)],
                axis=1,
            ).astype(np.float32)
            out[low - start : high - start] += _faded(mixed, low - clip.at, clip)
    return out
