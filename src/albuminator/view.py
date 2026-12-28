"""What a transition looks like: both songs' waveforms, and the beats over them.

Backbeat draws it, and turns what is dragged into an ``Adjustment``. Every time is
in seconds, and in the album unless it says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from albuminator import audio as sound
from albuminator.audio import LOOK
from albuminator.project import Analysis, barlines, span
from albuminator.seams import Block

_STEP: Final = 4  # Samples of the simplified audio in each point of a waveform.
RATE: Final = LOOK // _STEP  # Points of a waveform in a second.

Points = np.ndarray[Any, np.dtype[np.float32]]


@dataclass(frozen=True)
class Lane:
    """One file's waveform.

    Attributes:
        name: What it is.
        key: The ``Row.key`` of its song, or ``None`` for the album's audio.
        origin: Album time of the file's start.
        length: Seconds the file lasts.
        first: Seconds into the file where it is first heard.
        last: Seconds into the file where it stops being heard.
        fade_in: Seconds it fades in over.
        fade_out: Seconds it fades out over.
        earliest: The least that ``last`` can be, or it would lose notes.
        latest: The most that ``first`` can be, or it would lose notes.
        points: The lowest and highest value of each moment, from ``at`` on.
        at: Seconds into the file of the first point.
        part: Whether it is only a stretch of the album's audio.
    """

    name: str
    key: str | None
    origin: float
    length: float
    first: float
    last: float
    fade_in: float
    fade_out: float
    earliest: float
    latest: float
    points: Points
    at: float
    part: bool = False


@dataclass(frozen=True)
class Handover:
    """A place where a song's tempo map stops or takes over.

    Attributes:
        key: The song's folder name.
        time: Where it is.
        choices: The times where it could be, and the beat of the song's chart at each.
    """

    key: str
    time: float
    choices: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Transition:
    """How one song leads into another.

    Attributes:
        start: The first moment shown.
        stop: The last moment shown.
        before: The song before, or the album's own audio.
        after: The song after. Its own audio, even if the album's is used.
        seam: Where the song after starts.
        last_note: The last note of the song before.
        first_note: The first note of the song after.
        leave: Where the tempo map of the song before stops.
        enter: Where that of the song after takes over.
        beats: Every beat, and whether a measure starts there.
        signatures: Time signatures as people write them, and where they start.
        tempos: Tempos in BPM, and where they start.
        joined: Whether the songs' own audio is joined, so it can be moved and cut.
    """

    start: float
    stop: float
    before: Lane | None
    after: Lane | None
    seam: float
    last_note: float | None = None
    first_note: float | None = None
    leave: Handover | None = None
    enter: Handover | None = None
    beats: tuple[tuple[float, bool], ...] = ()
    signatures: tuple[tuple[float, str], ...] = ()
    tempos: tuple[tuple[float, float], ...] = ()
    joined: bool = True


def _points(files: list[Path], start: float, stop: float) -> Points:
    """The waveform of a part of some files played together."""
    heard = sound.look(files, start, max(stop - start, 0.0))
    count = len(heard) // _STEP
    parts = heard[: count * _STEP].reshape(count, _STEP)
    return np.stack([parts.min(axis=1), parts.max(axis=1)], axis=1).astype(np.float32)


def transition(analysis: Analysis, row: int, around: float = 6.0) -> Transition | None:
    """What the join before a row looks like, or ``None`` if nothing is placed yet.

    Args:
        analysis: The plan. It can have problems.
        row: Index of the row.
        around: Seconds shown before and after the join, as ``preview`` plays.
    """
    if not analysis.placed and not analysis.clips:
        return None
    now = analysis.rows[row]
    start, stop = span(analysis, row, around)
    index = next(
        (i for i, r in enumerate(analysis.row_of) if r == row and analysis.placed[i].begins), None
    )
    earlier = [i for i, r in enumerate(analysis.row_of) if r < row]
    b = analysis.placed[index].block if index is not None else None
    a = analysis.placed[earlier[-1]].block if earlier else None
    a_row = analysis.row_of[earlier[-1]] if earlier else None

    def lane(index: int, block: Block | None) -> Lane:
        clip, shown = analysis.clips[index], analysis.rows[index]
        files = list(clip.audio.values())
        origin = (clip.at - clip.start) / analysis.rate
        length = sound.duration(files)
        low, high = max(start - origin, 0.0), min(stop - origin, length)
        ends = block.time(block.last_played) - origin if block else 0.0
        starts = block.time(block.chart.first_heard) - origin if block else length
        return Lane(
            shown.name,
            shown.key,
            origin,
            length,
            clip.start / analysis.rate,
            clip.stop / analysis.rate,
            clip.fade_in / analysis.rate,
            clip.fade_out / analysis.rate,
            max(ends, 0.0),
            min(max(starts, 0.0), length),
            _points(files, low, high),
            low,
        )

    before = after = None
    whole = analysis.settings.album_audio
    if whole is None:
        after = lane(row, b)
        if row:
            before = lane(row - 1, a if a_row == row - 1 else None)
    else:
        length = analysis.seconds
        before = Lane(
            whole.name, None, 0.0, length, 0.0, length, 0.0, 0.0, length, 0.0,
            _points([whole], start, stop), start,
        )  # fmt: skip
        if index is not None and b is not None and b.speed == 1:
            song = analysis.placed[index].song
            files = list(song.audio.values())
            origin = b.origin - song.delay
            length = sound.duration(files)
            low, high = max(start - origin, 0.0), min(stop - origin, length)
            after = Lane(
                song.name, song.key, origin, length, now.start - origin, length, 0.0, 0.0,
                length, 0.0, _points(files, low, high), low,
            )  # fmt: skip
        elif all(song.key != now.key for song in analysis.album.songs):
            later = analysis.rows[row + 1].start if row + 1 < len(analysis.rows) else length
            after = Lane(
                now.name, now.key, now.start, later - now.start, 0.0, later - now.start, 0.0,
                0.0, later - now.start, 0.0, _points([whole], now.start, min(stop, later)), 0.0,
                True,
            )  # fmt: skip

    leave = enter = None
    if a is not None and b is not None and index is not None:
        join = analysis.placed[index].join
        if join.ticks:
            res = b.chart.resolution
            begin, end = a.time(join.leave), b.time(join.enter)
            first = b.time(b.first_played)  # Lyrics before it can be placed by time.
            low_tick = -(-a.last // res)
            ticks = {join.leave, a.last}
            tick = low_tick * res
            while a.time(tick) < min(end, stop):
                ticks.add(tick)
                tick += res
            leave = Handover(
                analysis.placed[index - 1].song.key,
                begin,
                tuple((a.time(t), t / res) for t in sorted(ticks) if a.time(t) < end),
            )
            ticks = {join.enter, b.first, b.first_played}
            tick = b.first_played // res * res
            while tick >= 0 and b.time(tick) > max(begin, start):
                ticks.add(tick)
                tick -= res
            enter = Handover(
                analysis.placed[index].song.key,
                end,
                tuple((b.time(t), t / res) for t in sorted(ticks) if begin < b.time(t) <= first),
            )
    beats: list[tuple[float, bool]] = []
    signatures: list[tuple[float, str]] = []
    tempos: list[tuple[float, float]] = []
    if analysis.merged is not None:
        chart = analysis.merged.chart
        seconds = chart.tempo_map.tick_to_seconds
        first_tick = int(chart.tempo_map.seconds_to_tick(start))
        last_tick = int(chart.tempo_map.seconds_to_tick(stop))
        bars = barlines(chart, first_tick, last_tick)
        # Beats are counted from their measure, which need not start on a beat of the album.
        known = sorted({*bars, max(t for t, _ in chart.signatures if t <= first_tick)})
        for bar, following in zip(known, [*known[1:], last_tick + 1], strict=True):
            for tick in range(bar, following, chart.resolution):
                if first_tick <= tick <= last_tick:
                    beats.append((seconds(tick), tick in bars))
        for tick, value in chart.signatures:
            if tick <= last_tick:
                top, *power = value.split()
                text = f"{top}/{2 ** int(power[0]) if power else 4}"
                if tick <= first_tick:
                    signatures = [(start, text)]
                else:
                    signatures.append((seconds(tick), text))
        for tick, bpm in chart.tempos:
            if tick <= last_tick:
                if tick <= first_tick:
                    tempos = [(start, bpm / 1000)]
                else:
                    tempos.append((seconds(tick), bpm / 1000))
    return Transition(
        start,
        stop,
        before,
        after,
        now.start,
        a.time(a.last_played) if a else None,
        b.time(b.first) if b else None,
        leave,
        enter,
        tuple(beats),
        tuple(signatures),
        tuple(tempos),
        whole is None,
    )
