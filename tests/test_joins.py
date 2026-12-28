"""Joins between many made-up songs: every measure complete, every note in time."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from chartography.edit import ChartEvent
from chartography.model import Metadata

from albuminator.merge import Merged, Placed, merge
from albuminator.seams import Block, Freedom, fill_bars, incomplete_bars, solve, ticks_per_bar
from albuminator.songs import Chart, Song

RES = 192
SIGNATURES = ("4", "4", "4", "3", "5", "6", "2", "6 3", "7 3", "5 3", "9 3", "7 4", "12 3")


def random_song(rng: random.Random) -> Chart:
    """A chart whose own measures are complete, with notes anywhere in them."""
    tick = 0
    sync = [ChartEvent("SyncTrack", 0, "B", str(rng.randint(70, 260) * 1000))]
    for _ in range(rng.randint(1, 4)):
        value = rng.choice(SIGNATURES)
        sync.append(ChartEvent("SyncTrack", tick, "TS", value))
        length = ticks_per_bar(value, RES)
        if rng.random() < 0.5:
            sync.append(ChartEvent("SyncTrack", tick, "B", str(rng.randint(70, 260) * 1000)))
        tick += int(length * rng.randint(1, 5))
    step = rng.choice((192, 96, 48, 64))
    first = rng.choice((0, 768, rng.randrange(0, 1000, step)))
    ticks = sorted(
        {first, *(rng.randrange(first, max(tick, first + 1000), step) for _ in range(20))}
    )
    notes = tuple(ChartEvent("ExpertSingle", at, "N", "0 0") for at in ticks)
    return Chart(
        RES, {"SyncTrack": tuple(sorted(sync, key=lambda e: e.tick)), "ExpertSingle": notes}
    )


@pytest.mark.parametrize("seed", range(20))
def test_every_measure_is_complete(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(20):
        placed: list[Placed] = []
        now = rng.choice((0.0, 0.0, 3.21))
        for number in range(4):
            chart = random_song(rng)
            assert not incomplete_bars(chart.signatures, RES)
            first, last = chart.played[0].tick, chart.played[-1].tick
            seconds = chart.tempo_map.tick_to_seconds
            entry = rng.uniform(0, seconds(first)) if number else 0.0
            origin = now - entry
            end = origin + seconds(last) + rng.uniform(0.1, 3)
            block = Block(chart, origin, end, entry, first, last)
            free = Freedom(0.0, 0.5) if rng.random() < 0.5 else Freedom()
            beats = rng.choice((None, None, None, 4.0, 2.5))
            before = placed[-1].block if placed else None
            prefer = rng.choice((None, "before", "after"))
            join = solve(before, block, free, beats=beats if number else None, prefer=prefer)
            if join is None:  # No room at all.
                join = solve(before, block, Freedom(0.0, 3.0))
            assert join is not None
            block = Block(chart, origin + join.silence, end + join.silence, entry, first, last)
            song = Song(Path(f"{number}"), f"{number}", number, Metadata(), chart, {})
            placed.append(Placed(song, block, join))
            now = end + join.silence
        merged = merge(placed, RES)
        assert merged.incomplete == []
        assert not incomplete_bars(merged.chart.signatures, RES)
        assert max(map(abs, merged.errors)) < 0.0001
        # Each song's own barlines are still barlines, from its first one on.
        for item, shift in zip(placed, merged.shifts, strict=True):
            bar = item.block.bar_from(item.join.enter)
            before_bar = [s for s in merged.chart.signatures if s[0] <= bar + shift]
            start, value = before_bar[-1]
            assert (bar + shift - start) % ticks_per_bar(value, RES) == 0


# --- Time signatures between songs


def steady(bpm: int, signatures: dict[int, str], first: int, last: int) -> Chart:
    """A chart at one tempo, with a note on every beat from one to another."""
    sync = [ChartEvent("SyncTrack", 0, "B", str(bpm * 1000))]
    sync += [ChartEvent("SyncTrack", beat * RES, "TS", ts) for beat, ts in signatures.items()]
    notes = [ChartEvent("ExpertSingle", at * RES, "N", "0 0") for at in range(first, last + 1)]
    return Chart(RES, {"SyncTrack": tuple(sync), "ExpertSingle": tuple(notes)})


def joined(a: Chart, b: Chart, gap: float) -> tuple[Merged, list[str]]:
    """Two songs some seconds apart, and every measure from the first's last note on.

    They end where the second song's first note is, which is on a barline.
    """
    placed: list[Placed] = []
    for number, chart in enumerate((a, b)):
        first, last = chart.played[0].tick, chart.played[-1].tick
        seconds = chart.tempo_map.tick_to_seconds
        before = placed[0].block if placed else None
        entry = seconds(first) if before else 0.0
        origin = before.time(before.last) + gap - entry if before else 0.0
        block = Block(chart, origin, origin + seconds(last) + 0.3, entry, first, last)
        join = solve(before, block, silence=0.0)
        assert join is not None
        placed.append(
            Placed(Song(Path(f"{number}"), "", number, Metadata(), chart, {}), block, join)
        )
    merged = merge(placed, RES)
    signatures = merged.chart.signatures
    stop = b.played[0].tick + merged.shifts[1]
    bars = []
    ends = [*(tick for tick, _ in signatures[1:]), stop]
    for (start, value), end in zip(signatures, ends, strict=True):
        length = int(ticks_per_bar(value, RES))
        bars += [
            value for at in range(start, min(end, stop), length) if at + length > a.played[-1].tick
        ]
    assert merged.incomplete == [] and max(map(abs, merged.errors)) < 0.0001
    return merged, bars


@pytest.mark.parametrize("last", [16, 17, 18, 19])  # On each beat of a measure.
@pytest.mark.parametrize("tempos", [(120, 120), (184, 128), (100, 210)])
@pytest.mark.parametrize("ending", ["4", "3", "1"])  # The first song's last signature.
@pytest.mark.parametrize("opening", ["4", "3", "6"])
def test_silence_of_any_length_has_the_next_songs_signature(
    last: int, tempos: tuple[int, int], ending: str, opening: str
) -> None:
    a = steady(tempos[0], {0: "4", 16: ending}, 0, last)
    b = steady(tempos[1], {0: opening}, 12, 40)
    for tenths in range(20, 80, 3):
        _, bars = joined(a, b, tenths / 10)
        own = int(ending == "1") * 4  # It has these itself, up to its last note.
        assert bars.count("1") <= 1 + own
        others = [value for value in bars if value != opening]
        assert len(others) <= 3
        if tenths >= 40:  # Room for whole measures, without a large tempo change.
            assert all(" " not in value for value in bars)
        if opening in bars and ending != opening:  # Once it is reached, nothing else comes.
            assert set(bars[bars.index(opening) :]) == {opening}
        else:  # Not enough room for one.
            assert opening in bars or len(bars) <= 3


def test_a_pickup_is_not_repeated() -> None:
    a, b = steady(120, {0: "4"}, 0, 16), steady(120, {0: "1", 1: "4"}, 0, 40)
    _, bars = joined(a, b, 9.5)
    assert set(bars[-3:]) == {"4"}


@pytest.mark.parametrize("signature", ["2", "3", "4", "5", "6", "7", "6 3", "12 3", "7 3"])
@pytest.mark.parametrize("before", ["", "1", "3", "4", "5", "7 3"])
def test_beats_left_over_make_no_measure_of_one_beat(signature: str, before: str) -> None:
    for beats in range(2, 60):
        found = fill_bars(0, beats * RES, signature, before or signature, RES)
        assert found[0][0] == 0 and not incomplete_bars([*found, (beats * RES, "4")], RES)
        assert all(ticks_per_bar(value, RES) >= 2 * RES for _, value in found)
        assert len(found) <= 3


def test_a_preferred_tempo_map_runs_up_to_the_first_note() -> None:
    """The next song has lyrics at 76 BPM, then its notes start at 236."""
    a = steady(116, {0: "4"}, 0, 14)
    sync = [ChartEvent("SyncTrack", at, "B", bpm) for at, bpm in ((0, "76000"), (768, "236000"))]
    lyrics = (ChartEvent("Events", 498, "E", '"lyric The"'),)
    b = Chart(
        RES, {**steady(236, {0: "4"}, 4, 30).sections, "SyncTrack": (*sync,), "Events": lyrics}
    )
    first = Block(a, 0.0, 9.44, 0.0, 0, 14 * RES)
    heard = b.tempo_map.tick_to_seconds(498)
    second = Block(b, 9.488 - heard, 30.0, heard - 0.045, 498, 30 * RES)
    before = solve(first, second, silence=0.0, prefer="before")
    after = solve(first, second, silence=0.0, prefer="after")
    assert before is not None and after is not None
    assert (before.enter, before.ticks) == (768, 5 * RES)  # Not a lone beat at 76 first.
    assert abs(before.bpm / 116 - 1) < 0.15
    assert after.enter == 498 and abs(after.bpm / 76 - 1) < 0.15
