"""Joins between many made-up songs: every measure complete, every note in time."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from chartography.edit import ChartEvent
from chartography.model import Metadata

from albuminator.merge import Placed, merge
from albuminator.seams import Block, Freedom, incomplete_bars, solve, ticks_per_bar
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
            join = solve(before, block, free, beats=beats if number else None)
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
