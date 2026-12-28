"""Finding where songs are in the audio of a whole album.

Short samples from throughout a song are searched for in the album. The first
search uses audio reduced to its low end, which is quick. Then each position is
refined with fuller audio. One sample can match a repeat of the same riff, so a
song is where most of its samples agree that it is.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from albuminator.audio import LOOK, Samples, level, simplify

_LOW: Final = 500  # Rate of the audio for the first search.
_LONG: Final = 8  # Seconds in a sample.
_EVERY: Final = 12  # Seconds between samples.
_NEARBY: Final = 0.25  # Seconds around the expected place that are searched first.
_FOUND: Final = 0.35  # Likeness, from 0 to 1, of a sample that was found.
_SURE: Final = 0.25  # Share of a song's samples that must be found.
_SAME: Final = 0.012  # Seconds a position can move before it counts as an edit.

_Floats = np.ndarray[Any, np.dtype[np.float64]]


@dataclass(frozen=True)
class Piece:
    """A part of a song found in the album.

    Attributes:
        start: Seconds into the song where it starts.
        stop: Seconds into the song where it stops.
        origin: Album time of the song's own start, if it reached that far back.
        speed: Album seconds for each second of the song.
        likeness: How alike the two are, from 0 to 1.
    """

    start: float
    stop: float
    origin: float
    speed: float
    likeness: float

    def album_time(self, seconds: float) -> float:
        """Album time of a time in the song."""
        return self.origin + seconds * self.speed


@dataclass(frozen=True)
class Found:
    """Where a song is in the album.

    Attributes:
        pieces: Its parts, in order. More than one if its audio was edited.
        share: Share of the samples taken from it that were found.
        missing: Stretches of the song that are not in the album, in seconds.
    """

    pieces: tuple[Piece, ...]
    share: float
    missing: tuple[tuple[float, float], ...] = ()

    @property
    def likeness(self) -> float:
        """How alike its least certain part is, from 0 to 1."""
        return min(piece.likeness for piece in self.pieces)


class AlbumAudio:
    """An album's audio, prepared for searching.

    Args:
        audio: The whole album, from ``audio.look``.
    """

    def __init__(self, audio: Samples) -> None:
        self.audio = audio
        self.low = simplify(audio, LOOK, _LOW)
        size = _LONG * _LOW
        self._n = 1 << int(np.ceil(np.log2(max(len(self.low) + size, 2))))
        self._spectrum = np.fft.rfft(self.low, self._n)
        total = np.concatenate([[0.0], np.cumsum(np.square(self.low, dtype=np.float64))])
        windows = np.maximum(total[size:] - total[:-size], 1e-9) if len(total) > size else total[:0]
        # Near-silence would match anything, so it counts as louder than it is.
        self._energy = np.sqrt(np.maximum(windows, 1e-4 * (windows.max() if len(windows) else 1)))

    @property
    def seconds(self) -> float:
        """How long the album is."""
        return len(self.audio) / LOOK

    def search(self, sample: Samples) -> tuple[float, float] | None:
        """Find a sample anywhere: its album time and likeness."""
        low = simplify(sample, LOOK, _LOW)[: _LONG * _LOW]
        strength = float(np.sqrt(np.sum(np.square(low, dtype=np.float64))))
        if len(low) < _LONG * _LOW or strength < 1e-3 or not len(self._energy):
            return None
        match = np.fft.irfft(self._spectrum * np.conj(np.fft.rfft(low, self._n)), self._n)
        alike = np.abs(match[: len(self._energy)]) / self._energy / strength
        best = int(alike.argmax())
        return self.refine(sample, best / _LOW, 0.02)

    def refine(self, sample: Samples, expected: float, around: float) -> tuple[float, float] | None:
        """Find a sample near an expected album time, to a fraction of a millisecond."""
        size = len(sample)
        start = max(int((expected - around) * LOOK), 0)
        window = self.audio[start : start + size + int(2 * around * LOOK) + 1]
        spare = len(window) - size
        if spare < 0:
            return None
        n = 1 << int(np.ceil(np.log2(len(window) + size)))
        match = np.fft.irfft(np.fft.rfft(window, n) * np.conj(np.fft.rfft(sample, n)), n)
        total = np.concatenate([[0.0], np.cumsum(np.square(window, dtype=np.float64))])
        energy = np.sqrt(np.maximum(total[size:] - total[:-size], 1e-9))
        strength = float(np.sqrt(np.sum(np.square(sample, dtype=np.float64))))
        alike = np.abs(match[: spare + 1]) / energy / max(strength, 1e-6)
        best = int(alike.argmax())
        between = 0.0
        if 0 < best < spare:  # The peak lies between samples: fit a curve through three.
            a, b, c = (float(alike[best + i]) for i in (-1, 0, 1))
            if a - 2 * b + c < 0:
                between = 0.5 * (a - c) / (a - 2 * b + c)
        return (start + best + between) / LOOK, float(alike[best])


def _samples(audio: Samples, skip: float) -> list[float]:
    """Times to take samples of a song from, leaving out quiet parts."""
    last = len(audio) / LOOK - _LONG
    first = float(np.ceil(skip))  # Whole seconds, so that they are whole samples.
    times = np.arange(first, max(last, first) + 0.001, _EVERY)
    return [
        float(t)
        for t in times
        if t <= last and level(audio[int(t * LOOK) : int((t + _LONG) * LOOK)]) > -55
    ]


def locate(album: AlbumAudio, audio: Samples, skip: float = 0.0) -> Found | None:
    """Find a song in the album.

    Args:
        album: The album's audio.
        audio: The whole song, from ``audio.look``.
        skip: Seconds of lead-in, which the album does not have.

    Returns:
        Where it is, or ``None`` if it could not be found with confidence.
    """
    times = _samples(audio, skip)
    if not times:
        return None

    def sample(t: float) -> Samples:
        return audio[int(t * LOOK) : int(t * LOOK) + _LONG * LOOK]

    # A few searches of the whole album, voting on where the song is.
    chosen = sorted({times[int(i)] for i in np.linspace(0, len(times) - 1, 9)})
    votes: list[tuple[float, float, float]] = []
    strongest = (0.0, 0.0, 0.0)

    def support(vote: tuple[float, float, float]) -> float:
        return sum(like for t, o, like in votes if abs(o - vote[1]) < _drift(t - vote[0]))

    for t in chosen[::4] + chosen[2::4] + chosen[1::2]:  # From all over the song first.
        hit = album.search(sample(t))
        if hit is not None and hit[1] > _FOUND:
            votes.append((t, hit[0] - t, hit[1]))
            strongest = max(votes, key=support)
            # Three that agree are enough, if no other sample disagrees.
            if support(strongest) > 2.4 and support(strongest) > 0.99 * sum(v[2] for v in votes):
                break
    if not votes:
        return None

    # Follow the song outwards from there. An edit moves the position, so when
    # a sample is not where the last one suggests, the whole album is searched.
    found: dict[float, tuple[float, float]] = {}

    def follow(path: Sequence[float], offset: float) -> None:
        for t in path:
            hit = album.refine(sample(t), t + offset, _NEARBY)
            if hit is None or hit[1] < _FOUND:
                hit = album.search(sample(t))
                if hit is None or hit[1] < 0.6 or abs(hit[0] - t - offset) > 600:
                    continue
            found[t] = (hit[0] - t, hit[1])
            offset = hit[0] - t

    follow([t for t in times if t >= strongest[0]], strongest[1])
    follow([t for t in reversed(times) if t < strongest[0]], strongest[1])
    share = len(found) / len(times)
    if share < _SURE:
        return None
    return _pieces(album, audio, sorted((t, o, like) for t, (o, like) in found.items()), share)


def _drift(seconds: float) -> float:
    """How far apart two samples may put a song, if its speed is slightly different."""
    return 0.02 + 0.002 * abs(seconds)


def _pieces(
    album: AlbumAudio, audio: Samples, hits: list[tuple[float, float, float]], share: float
) -> Found:
    """Group samples that agree into parts of the song."""
    groups: list[list[tuple[float, float, float]]] = []
    for hit in hits:
        if groups:
            line = _line(groups[-1])
            if abs(line[0] + line[1] * hit[0] - hit[1]) < _SAME:
                groups[-1].append(hit)
                continue
        groups.append([hit])
    # A sample on its own that moves away and back matched a repeat, not an edit.
    kept: list[list[tuple[float, float, float]]] = []
    for group in groups:
        if len(group) == 1 and len(groups) > 1:
            continue
        last = _line(kept[-1]) if kept else None
        if last and abs(last[0] + last[1] * group[0][0] - group[0][1]) < _SAME:
            kept[-1] += group
        else:
            kept.append(group)
    kept = kept or [max(groups, key=len)]
    # The song moves forwards through the album, so a part cannot start before the last one.
    ordered = [kept[0]]
    for group in kept[1:]:
        if group[0][0] + group[0][1] > ordered[-1][-1][0] + ordered[-1][-1][1]:
            ordered.append(group)
        elif len(group) > len(ordered[-1]):
            ordered[-1] = group

    lines = [_line(group) for group in ordered]
    edges = [0.0]
    missing = []
    for i in range(1, len(ordered)):
        left, right = ordered[i - 1][-1][0], ordered[i][0][0] + _LONG
        stop, start = _edit(album, audio, left, right, lines[i - 1], lines[i])
        edges.append((stop + start) / 2)
        if start - stop > 1.0:
            missing.append((stop, start))
    edges.append(len(audio) / LOOK)
    pieces = tuple(
        Piece(
            edges[i],
            edges[i + 1],
            origin,
            1 + slope,
            float(np.median([like for *_, like in ordered[i]])),
        )
        for i, (origin, slope) in enumerate(lines)
    )
    return Found(pieces, share, tuple(missing))


def _line(group: Sequence[tuple[float, float, float]]) -> tuple[float, float]:
    """A part's position at the song's start, and how it changes with time.

    It only changes if the song runs at another speed, which must be clear from
    the samples: otherwise every one of them has the same position.
    """
    offsets = np.array([o for _, o, _ in group])
    middle = float(np.median(offsets))
    if len(group) >= 5:
        times = np.array([t for t, _, _ in group])
        slope, start = np.polyfit(times, offsets, 1)
        moved = abs(slope) * (times[-1] - times[0])
        left = float(np.median(np.abs(offsets - start - slope * times)))
        if moved > 0.002 and left < moved / 10:
            return float(start), float(slope)
    return middle, 0.0


def _edit(
    album: AlbumAudio,
    audio: Samples,
    left: float,
    right: float,
    before: tuple[float, float],
    after: tuple[float, float],
) -> tuple[float, float]:
    """Find an edit between two samples: where the first part stops and the second starts."""
    step, size = 0.25, 1.0
    times = np.arange(left, max(right - size, left) + 0.001, step)

    def alike(t: float, line: tuple[float, float]) -> float:
        part = audio[int(t * LOOK) : int((t + size) * LOOK)]
        at = int((t + line[0] + line[1] * t) * LOOK)
        there = album.audio[max(at, 0) : max(at, 0) + len(part)]
        if len(there) < len(part) or not len(part):
            return 0.0
        scale = float(np.sqrt(np.sum(part**2) * np.sum(there**2)))
        # A few samples either way, as positions are rounded here.
        best = max(
            abs(float(np.dot(part[2:-2], np.roll(there, shift)[2:-2]))) for shift in (-1, 0, 1)
        )
        return best / scale if scale > 1e-6 else 0.0

    first = np.array([alike(float(t), before) for t in times])
    second = np.array([alike(float(t), after) for t in times])
    # The split that explains the most audio.
    gains = np.concatenate([[0.0], np.cumsum(first - second)])
    split = int(gains.argmax())
    good = 0.3
    stop = next((times[i] + size for i in range(split - 1, -1, -1) if first[i] > good), left)
    start = next((times[i] for i in range(split, len(times)) if second[i] > good), right)
    if stop >= start:
        middle = float(stop + start) / 2
        return middle, middle
    return float(stop), float(start)


def locate_all(
    album: AlbumAudio,
    songs: Sequence[tuple[Callable[[], Samples], float]],
    found: Callable[[int], None] = lambda index: None,
) -> list[Found | None]:
    """Find several songs at once. Each is given as a way to read it, and its lead-in."""

    def one(index: int) -> Found | None:
        read, skip = songs[index]
        result = locate(album, read(), skip)
        found(index)
        return result

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, range(len(songs))))
