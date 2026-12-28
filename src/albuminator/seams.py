"""Choosing how one song's tempo map hands over to the next.

Between song A's last event and song B's first event nothing is played, so that
stretch is free to change. The rest of both tempo maps is fixed, and so is where
both songs sit in the audio. A join fills the stretch with one steady tempo and
a whole number of beats, moving B by a little silence if that is allowed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from itertools import product
from typing import Any, Final, Literal

import numpy as np

from albuminator.songs import Chart, event_length, section_name

SMALL: Final = 0.03  # Tempo changes up to this are hardly noticed.
LARGE: Final = 0.08  # A person should look at joins that need more than this.
STEEP: Final = 0.25  # A tempo jump inside a bar that a person should look at.
_STEP: Final = 0.005  # Seconds between the amounts of silence tried.
_EXACT: Final = 2e-6  # Seconds a join may be off before its last beat is adjusted.
_SILENCE_COST: Final = 0.5  # For each second more than needed, where any amount is fine.
_ODD_BAR_COST: Final = 0.8  # For a stretch that is not whole bars of B's time signature.
_LONE_BEAT_COST: Final = 1.5  # For a bar of a single beat.
_SHORTEST: Final = 0.02  # Seconds. A shorter stretch cannot be given a tempo.

_FAR_COST: Final = 10.0  # For a tempo twice that of the song whose tempo map is preferred.
_LATE_COST: Final = 1.0  # For each second that the other song's tempo map is used instead.

Floats = np.ndarray[Any, np.dtype[np.float64]]
Side = Literal["before", "after"]  # The song before a transition, or the one after it.


def ticks_per_bar(signature: str, resolution: int) -> Fraction:
    """Ticks in one bar of a time signature, as written in a chart.

    >>> ticks_per_bar("4", 192), ticks_per_bar("7 3", 192)
    (Fraction(768, 1), Fraction(672, 1))
    """
    parts = signature.split()
    exponent = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 2
    return Fraction(int(parts[0]) * 4 * resolution, 2**exponent)


@dataclass(frozen=True)
class Block:
    """A stretch of one chart that sits at one place in the album.

    Nearly always a whole song. A song whose audio was edited has several.

    Attributes:
        chart: The song's chart.
        origin: Album time of the chart's tick 0, in seconds.
        end: Album time where the song's audio ends.
        entry: Seconds into the chart where its audio is first heard.
        first: First tick with an event.
        last: Last tick where an event starts.
        speed: Album seconds for each second of the song.
    """

    chart: Chart
    origin: float
    end: float
    entry: float
    first: int
    last: int
    speed: float = 1.0

    def time(self, tick: float) -> float:
        """Album time of one of the chart's ticks."""
        return self.origin + self.chart.tempo_map.tick_to_seconds(tick) * self.speed

    @cached_property
    def hold(self) -> int:
        """Tick where its last note or phrase ends."""
        return max(
            (
                e.tick + event_length(e)
                for e in self.chart.played
                if self.first <= e.tick <= self.last
            ),
            default=self.last,
        )

    @cached_property
    def last_played(self) -> int:
        """Last tick with a note, phrase or section, leaving out lyrics after them."""
        return max(
            (
                e.tick
                for e in self.chart.played
                if self.first <= e.tick <= self.last and (e.kind != "E" or section_name(e))
            ),
            default=self.last,
        )

    @cached_property
    def first_played(self) -> int:
        """First tick with a note, phrase or section, leaving out lyrics before them."""
        return next(
            (
                e.tick
                for e in self.chart.played
                if self.first <= e.tick <= self.last and (e.kind != "E" or section_name(e))
            ),
            self.first,
        )

    def tempo_at(self, tick: int) -> float:
        """BPM at a tick, as heard in the album."""
        return self.chart.tempo_at(tick) / 1000 / self.speed

    def bar_from(self, tick: int) -> int:
        """The first barline at or after a tick."""
        res = self.chart.resolution
        signatures = self.chart.signatures
        for i, (start, value) in enumerate(signatures):
            stop = signatures[i + 1][0] if i + 1 < len(signatures) else None
            if stop is not None and stop < tick:
                continue
            if start >= tick:
                return start
            bar = ticks_per_bar(value, res)
            found = start + int(-(-(tick - start) // bar) * bar)
            return found if stop is None else min(found, stop)
        return tick

    def beats_into_bar(self, tick: int) -> Fraction:
        """How far into its bar a tick is, in beats. 0 on a barline."""
        start, value = [item for item in self.chart.signatures if item[0] <= tick][-1]
        into = (tick - start) % ticks_per_bar(value, self.chart.resolution)
        return into / self.chart.resolution

    def signature_at(self, tick: int) -> str:
        """The time signature at a tick, as written."""
        return [value for start, value in self.chart.signatures if start <= tick][-1]

    def opening_signature(self, bar: int) -> str:
        """The time signature that a stretch before one of its barlines is best filled with.

        That is the one the song starts with there. One that lasts a single bar, as a
        pickup does, is passed over for the one after it.
        """
        res = self.chart.resolution
        ahead = [(bar, self.signature_at(bar))]
        ahead += [item for item in self.chart.signatures if item[0] > bar]
        for i, (start, value) in enumerate(ahead[:3]):
            length = ticks_per_bar(value, res)
            lasts = i + 1 == len(ahead) or ahead[i + 1][0] - start >= 2 * length
            if lasts and length >= 2 * res:
                return value
        return ahead[0][1] if ticks_per_bar(ahead[0][1], res) >= 2 * res else "4"


@dataclass(frozen=True)
class Join:
    """How song A hands over to song B.

    Attributes:
        leave: A's tick where its tempo map stops being used.
        enter: B's tick where its tempo map takes over.
        ticks: Ticks between the two.
        silence: Seconds B is moved by: more or less silence before it.
        bpm: Tempo of the stretch between. 0 if there is none.
        change: How far that is outside A's and B's tempos: 0.05 is 5%.
        offbeat: Beats that B's bars are off the beats of A's: 0, 0.25, 0.5 or 0.75.
        cost: How far from ideal it is.
        jump: The largest tempo change that is not at the start of a bar: 0.05 is 5%.
    """

    leave: int
    enter: int
    ticks: int
    silence: float
    bpm: float
    change: float
    offbeat: float
    cost: float
    jump: float = 0.0

    @property
    def review(self) -> bool:
        """Whether a person should check it."""
        return self.change > LARGE or self.jump > STEEP


@dataclass(frozen=True)
class Freedom:
    """How much silence may be added or removed before song B, in seconds.

    Attributes:
        less: Most that may be removed. Negative if at least some must be added.
        more: Most that may be added.
        easy: Whether any amount is fine, so that the tempo map decides. Otherwise the
            audio is best left as it is.
    """

    less: float = 0.0
    more: float = 0.0
    easy: bool = False


def _starts(a: Block, before: float) -> list[tuple[int, float]]:
    """Ticks where A's tempo map could stop, each with what that costs."""
    res = a.chart.resolution
    found: dict[int, float] = {}

    def add(tick: int, cost: float) -> None:
        if a.last <= tick and a.time(tick) <= before:
            found[tick] = min(cost, found.get(tick, 99.0))

    def beat(tick: int) -> int:
        return -(-tick // res) * res

    held = a.hold if a.time(a.hold) <= a.end + 0.001 else a.last
    later = [tick for tick, _ in a.chart.tempos if tick > a.last and a.time(tick) < a.end]
    ends = [(a.last, 1.5), (beat(a.last), 0.5), (held, 1.0), (beat(held), 0.0)]
    # Barlines, where the tempo can change by any amount.
    ends += [(a.bar_from(a.last), 0.2), (a.bar_from(held), 0.0)]
    for tick, cost in ends:
        add(tick, cost + (1.0 if tick < held else 0.0))
    for tick in later:
        add(tick, 0.0)
    # Leaving before A's later markers drops them, though its audio still follows them.
    for tick in found:
        found[tick] += min(sum(marker > tick for marker in later) * 0.3, 1.5)
    if not found:
        found[a.last] = 2.0
    return sorted(found.items())


def _entries(b: Block, prefer: Side | None = None, limit: int = 24) -> list[tuple[int, float]]:
    """Ticks where B's tempo map could take over, each with what that costs."""
    res = b.chart.resolution
    seconds = b.chart.tempo_map.tick_to_seconds
    guess = b.chart.tempo_map.seconds_to_tick(max(b.entry, 0.0))
    tick = max((guess // res) * res, 0)
    while seconds(tick) < b.entry - 0.001:
        tick += res
    found = {b.first: 0.0}
    for i in range(limit):
        if tick + i * res < b.first:
            found[tick + i * res] = 0.03 * i
    if len(found) > 1:
        found[b.first] = 0.03 * min(max((b.first - tick) / res, 0), limit)
    # The bar that its first event is in, though it may start before the audio does.
    barline = b.first - b.beats_into_bar(b.first) * res
    if barline.denominator == 1 and barline >= 0:
        found.setdefault(int(barline), 0.1)
    if prefer == "before":  # As late as possible.
        beats = range(b.first // res * res, max(tick, b.first - limit * res) - 1, -res)
        found = {t: _LATE_COST * (seconds(b.first) - seconds(t)) for t in {*found, *beats}}
    elif prefer == "after":
        found = {t: _LATE_COST * max(seconds(t) - b.entry, 0.0) for t in found}
    return sorted(found.items())


def _jump(bpm: Floats, tempo: float) -> Floats:
    """How large a tempo change is, up or down: 1.0 is double or half."""
    return np.maximum(bpm / tempo, tempo / bpm) - 1


def _bar_cost(ticks: Fraction, resolution: int) -> float | None:
    """What it costs to start a bar some ticks into another, or ``None`` if it cannot be."""
    if ticks == 0:
        return 0.0
    if ticks % resolution:
        return None
    return _LONE_BEAT_COST if ticks == resolution else 0.6  # Cut to a plain, shorter bar.


def _fill_cost(ticks: Floats, bar: int, resolution: int) -> Floats:
    """What it costs to fill a stretch between barlines that may not be whole bars."""
    lone = np.where(ticks == resolution, _LONE_BEAT_COST, _ODD_BAR_COST)
    return np.where(ticks % bar == 0, 0.0, lone)


def _grids(
    into: Fraction, ahead: int, until: int, resolution: int
) -> list[tuple[int, float, float, bool]]:
    """Ways for B's barlines to follow A's, so that every bar is complete.

    Args:
        into: Ticks from the start of A's bar to where A is left.
        ahead: Ticks from there to A's next barline.
        until: Ticks from where B takes over to its first barline.
        resolution: Ticks per beat.

    Returns:
        For each: what the ticks between must be, as a remainder of a beat; how many
        beats that is off A's; what it costs; and whether it needs A's bar to be complete.
    """
    found = []
    after, within = (ahead - until) % resolution, int((-into - until) % resolution)
    found.append((after, 0.0, 0.0, after != within))
    if after != within:  # A's last bar has half a beat, as 7/8 does: cut it to whole ones.
        found.append((within, 0.0, 2.5, False))
    for offbeat, cost in ((0.5, 6.0), (0.25, 8.0), (0.75, 8.0)):
        if (offbeat * resolution).is_integer():
            part = (after + int(offbeat * resolution)) % resolution
            if part != within:
                found.append((part, offbeat, cost, False))
    return found


def _jump_cost(jump: Floats, bar_cost: float | None) -> Floats:
    """What a tempo change costs, given where in a bar it is. Small ones can be anywhere."""
    inside = 1.5 + 6 * np.minimum(jump, 1.0) if bar_cost is None else bar_cost
    return np.where(jump > SMALL, inside, 0.0)


def solve(
    a: Block | None,
    b: Block,
    freedom: Freedom = Freedom(),  # noqa: B008 - it cannot change.
    *,
    silence: float | None = None,
    beats: float | None = None,
    leave: int | None = None,
    enter: int | None = None,
    prefer: Side | None = None,
) -> Join | None:
    """Find the cleanest join between two songs.

    Args:
        a: The song before, or ``None`` if B is the first, which starts from
            the beginning of the album.
        b: The song after, placed where its audio is with no silence added.
        freedom: How much silence may be added or removed.
        silence: Silence set by hand, in place of ``freedom``.
        beats: Beats in the stretch, set by hand.
        leave: A's tick where its tempo map stops, set by hand.
        enter: B's tick where its tempo map takes over, set by hand.
        prefer: Whose tempo map to follow where either could be. The other one's lyrics
            in that stretch are then placed by time. By default, the cleanest join wins.

    Returns:
        The best join, or ``None`` if the songs' events overlap in time.
    """
    fixed = (leave if a is not None else None, enter if a is not None else None)
    if a is None:
        prefer = None
    elif prefer == "before" or enter is not None and enter > b.first:
        b = replace(b, first=b.first_played)
    best = _solve(a, b, freedom, silence, beats, *fixed, prefer)
    poor = best is None or best.review or prefer == "after"
    if a is not None and poor and a.last_played < a.last:
        # Lyrics often end right where the audio does. They can be placed by
        # time, so the stretch may start before them if that is much cleaner.
        early = replace(a, last=a.last_played)
        other = _solve(early, b, freedom, silence, beats, *fixed, prefer)
        if other is not None and (best is None or other.cost < best.cost):
            return other
    return best


def _solve(
    a: Block | None,
    b: Block,
    freedom: Freedom,
    silence: float | None,
    beats: float | None,
    leave_at: int | None = None,
    enter_at: int | None = None,
    prefer: Side | None = None,
) -> Join | None:
    res = b.chart.resolution
    if silence is not None:
        shifts = np.array([silence])
    elif freedom.easy:
        count = max(int((freedom.less + freedom.more) / _STEP), 0) + 1
        shifts = -freedom.less + np.arange(count) * _STEP
    else:
        # Exactly no change must be among them.
        steps = np.arange(-int(freedom.less / _STEP), int(freedom.more / _STEP) + 1)
        shifts = steps * _STEP
    latest = b.time(b.first) + float(shifts.max())
    starts = _starts(a, latest) if a else [(0, 0.0)]
    if a and leave_at is not None:
        starts = [(max(leave_at, a.last), 0.0)]
    entries = _entries(b, prefer) if enter_at is None else [(min(max(enter_at, 0), b.first), 0.0)]
    best: Join | None = None
    for leave, leave_cost in starts:
        begin = a.time(leave) if a else 0.0
        tempo_a = a.tempo_at(leave) if a else b.tempo_at(b.first)
        heard = a.tempo_at(max(leave - 1, 0)) if a else tempo_a  # Up to there.
        # Ticks from the start of A's bar, and to its next barline.
        into = a.beats_into_bar(leave) * res if a else Fraction(0)
        ahead = a.bar_from(leave) - leave if a else 0
        for enter, enter_cost in entries:
            tempo_b = b.tempo_at(enter)
            until = b.bar_from(enter) - enter  # Ticks to B's barline.
            length = ticks_per_bar(b.opening_signature(enter + until), res)
            bar = int(length) if length % res == 0 else 4 * res
            low, high = min(tempo_a, tempo_b), max(tempo_a, tempo_b)
            gaps = b.time(enter) + shifts - begin
            allowed = gaps >= _SHORTEST
            if a is None and enter == 0 and abs(gaps[0]) < 1e-9:
                return Join(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)  # The album starts as B does.
            if not allowed.any():
                continue
            safe = np.where(allowed, gaps, 1.0)
            guesses = {tempo_a, tempo_b, (low + high) / 2, low * 0.96, high * 1.04}
            for part, offbeat, offbeat_cost, complete in _grids(into, ahead, until, res):
                leave_bar = _bar_cost(into, res)
                if leave_bar and not offbeat and (part + until) % res:
                    leave_bar = None  # A bar from here would not end on a beat.
                enter_bar = _bar_cost(Fraction(until), res)
                # To the nearest beat, or to whole bars from A's next barline or from here.
                grids = [(res, part)]
                if beats is None and not offbeat:
                    grids += [(bar, x - until) for x in {ahead, 0} if (x - until - part) % res == 0]
                # The nearest number of them, or those on either side if one song has priority.
                roundings: tuple[Any, ...] = (np.round,) if prefer is None else (np.floor, np.ceil)
                for guess, (step, rest), rounded in product(guesses, grids, roundings):
                    if beats is not None:
                        wanted = np.full(len(shifts), beats * res)
                    else:
                        wanted = safe * guess / 60 * res
                    ticks = (rounded((wanted - rest) / step) * step + rest).astype(np.int64)
                    good = allowed & (ticks > 0)
                    if complete:
                        good &= ticks + until >= ahead
                    if not good.any():
                        continue
                    bpm = 60 * np.maximum(ticks, 1) / res / safe
                    change = np.maximum(np.maximum(low / bpm - 1, bpm / high - 1), 0.0)
                    near = np.minimum(np.abs(bpm / tempo_a - 1), np.abs(bpm / tempo_b - 1))
                    cost = np.where(change <= SMALL, change / SMALL, 2 + change * 40)
                    if prefer is not None:
                        near = np.abs(bpm / (tempo_a if prefer == "before" else tempo_b) - 1)
                    weight = 2 if prefer is None else _FAR_COST
                    cost = cost + near * weight + np.abs(bpm / tempo_a - 1) * 0.02
                    beat = 60 / tempo_a
                    if freedom.easy:
                        cost += _SILENCE_COST * (shifts - shifts[0])
                    else:
                        cost += np.where(
                            shifts > 0,
                            1 + 2 * shifts / beat,
                            np.where(shifts < 0, 1 - 0.3 * shifts, 0),
                        )
                    cost += leave_cost + enter_cost + offbeat_cost
                    if beats is not None:  # As close to it as whole bars allow.
                        cost += 20 * np.abs(ticks / res - beats)
                    jump_a, jump_b = (_jump(bpm, tempo) for tempo in (heard, tempo_b))
                    if a is None:
                        jump_a = np.zeros_like(jump_a)
                    cost += _jump_cost(jump_a, leave_bar) + _jump_cost(jump_b, enter_bar)
                    # A's last bar stays whole, unless the tempo changes inside it.
                    cut = (jump_a > SMALL) & (leave_bar is not None)
                    between = ticks + until - np.where(cut, 0, ahead)
                    cost += _fill_cost(between, bar, res)
                    cost = np.where(good, cost, np.inf)
                    i = int(cost.argmin())
                    if np.isfinite(cost[i]) and (best is None or cost[i] < best.cost):
                        best = Join(
                            leave,
                            enter,
                            int(ticks[i]),
                            float(shifts[i]),
                            float(bpm[i]),
                            float(change[i]),
                            offbeat,
                            float(cost[i]),
                            max(
                                float(jump_a[i]) if leave_bar is None else 0.0,
                                float(jump_b[i]) if enter_bar is None else 0.0,
                            ),
                        )
    return best


def fill(
    start: int, begin: float, ticks: int, end: float, resolution: int
) -> list[tuple[int, int]]:
    """Tempo markers that take ``ticks`` ticks from one exact time to another.

    Markers hold thousandths of a BPM, so one over a long stretch can miss by
    part of a millisecond. The last beat then gets its own, to land exactly.

    Returns:
        Each marker's tick and thousandths of a BPM.
    """
    if ticks <= 0:
        return []
    whole = 60_000 * ticks / resolution
    tempo = max(round(whole / (end - begin)), 1)
    if ticks < 2 * resolution or abs(whole / tempo - (end - begin)) <= _EXACT:
        return [(start, tempo)]
    last_begin = begin + 60_000 * (ticks - resolution) / resolution / tempo
    return [
        (start, tempo),
        (start + ticks - resolution, max(round(60_000 / (end - last_begin)), 1)),
    ]


def plain_signature(ticks: Fraction, resolution: int) -> str | None:
    """The simplest time signature for a bar of some ticks, or ``None`` if there is none.

    >>> plain_signature(Fraction(384), 192), plain_signature(Fraction(480), 192)
    ('2', '5 3')
    >>> plain_signature(Fraction(100), 192) is None
    True
    """
    for exponent in range(2, 7):
        beats = ticks * 2**exponent / (4 * resolution)
        if beats.denominator == 1 and beats > 0:
            return str(beats) if exponent == 2 else f"{beats} {exponent}"
    return None


def fill_bars(
    start: int, end: int, signature: str, before: str, resolution: int, played: int = 0
) -> list[tuple[int, str]]:
    """Complete bars from one barline to another, most of them of one time signature.

    Beats left over go first, so that the rest runs on into what follows: as a bar or two
    of the signature before, or as one plain bar. A single beat is never a bar of its own
    if there is another to join.

    Args:
        start: The first barline.
        end: The last barline.
        signature: The time signature wanted.
        before: The time signature before ``start``.
        resolution: Ticks per beat.
        played: Ticks from ``start`` that have notes, so no barline is put there if
            that can be avoided.

    Returns:
        Each time signature and its tick. The last lasts until ``end``.

    >>> fill_bars(0, 1920, "4", "4", 192)  # Two beats and two bars.
    [(0, '2'), (384, '4')]
    >>> fill_bars(0, 1728, "4", "4", 192)  # One beat joins the bar after.
    [(0, '5'), (960, '4')]
    >>> fill_bars(0, 1344, "4", "3", 192), fill_bars(0, 1152, "4", "3", 192)
    ([(0, '3'), (576, '4')], [(0, '3')])
    >>> fill_bars(0, 1536, "4", "1", 192), fill_bars(0, 960, "7 3", "4", 192)
    ([(0, '4')], [(0, '5')])
    """
    total = end - start
    if total <= 0:
        return []
    bar, old = ticks_per_bar(signature, resolution), ticks_per_bar(before, resolution)
    if total % bar == 0:
        return [(start, signature)]
    if bar % resolution:  # Such as 7/8, which only suits whole bars of it.
        return fill_bars(start, end, "4", before, resolution, played)
    if len(before.split()) == 1 and old >= 2 * resolution:
        for count in (1, 2):
            if old * count <= total and (total - old * count) % bar == 0:
                found = [(start, before), (start + int(old) * count, signature)]
                return found if old * count < total else found[:1]
    whole, left = divmod(total, bar)
    if left < 2 * resolution and whole:
        whole, left = whole - 1, left + bar
    if left > 5 * resolution and bar != 4 * resolution:  # Too long for one bar.
        found = fill_bars(start, start + int(left), "4", before, resolution)
    else:
        # One without a signature is found by ``incomplete_bars``.
        plain = plain_signature(left, resolution) or str(max(round(left / resolution), 1))
        found = [(start, plain)]
        if whole and left < played:
            return [(start, signature), (start + int(whole * bar), plain)]
    return [*found, (start + int(left), signature)] if whole else found


def incomplete_bars(signatures: Sequence[tuple[int, str]], resolution: int) -> list[int]:
    """Ticks of time signatures that start before the bar before them is complete.

    Editors such as Moonscraper refuse to save these.

    >>> incomplete_bars([(0, "4"), (768, "3"), (960, "4")], 192)
    [960]
    """
    return [
        end
        for (start, value), (end, _) in zip(signatures, signatures[1:], strict=False)
        if (end - start) % ticks_per_bar(value, resolution)
    ]
