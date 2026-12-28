"""Building the album's ``notes.chart`` and ``song.ini`` from its songs and their joins."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Final

from chartography.edit import ChartEvent
from chartography.model import TempoChange, TempoMap

from albuminator.seams import (
    SMALL,
    Block,
    Join,
    fill,
    fill_bars,
    incomplete_bars,
    plain_signature,
    ticks_per_bar,
)
from albuminator.songs import AlbumError, Chart, Song, event_length, phrase_marker, section_name

_CLIP_REPORTED: Final = 0.02  # Seconds. Clipping less than this cannot be noticed.
_SYNC_ORDER: Final = {"TS": 0, "A": 1, "B": 2}
_SCALED_BEATS: Final = 64  # A song at another speed gets a marker at least this often.


@dataclass(frozen=True)
class Placed:
    """A block with its final place in the album.

    Attributes:
        song: The song it is from.
        block: Its place in time, with any silence before it included.
        join: How the block before hands over to it.
        begins: Whether it is the start of its song.
    """

    song: Song
    block: Block
    join: Join
    begins: bool = True


@dataclass
class Merged:
    """The finished chart.

    Attributes:
        chart: Every event of the album.
        shifts: Ticks that each block's events were moved by.
        errors: Seconds that each block's first event is away from its audio.
        clipped: For each block, how many notes and phrases were cut short, and
            the most seconds cut from one.
        incomplete: Album times of time signatures that start too early, and whether
            the song itself has them so.
    """

    chart: Chart
    shifts: list[int]
    errors: list[float]
    clipped: list[tuple[int, float]] = field(default_factory=list)
    incomplete: list[tuple[float, bool]] = field(default_factory=list)


def _tempo_map(markers: dict[int, int], resolution: int) -> TempoMap:
    return TempoMap(
        resolution, tuple(TempoChange(tick, bpm / 1000) for tick, bpm in sorted(markers.items()))
    )


def merge(
    placed: Sequence[Placed], resolution: int, labels: Sequence[tuple[float, str]] = ()
) -> Merged:
    """Put every song's events into one chart.

    Args:
        placed: Every block in order.
        resolution: Ticks per beat, which every chart already has.
        labels: Album times and names of stretches with no chart.
    """
    markers: dict[int, int] = {}
    signatures: dict[int, str] = {}
    anchors: list[int] = []
    shifts: list[int] = []

    for i, item in enumerate(placed):
        block, join = item.block, item.join
        before = placed[i - 1] if i else None
        leave = shifts[-1] + join.leave if before else 0
        begin = _tempo_map(markers, resolution).tick_to_seconds(leave) if markers else 0.0
        shift = leave + join.ticks - join.enter
        shifts.append(shift)
        markers.update(fill(leave, begin, join.ticks, block.time(join.enter), resolution))

        stop = placed[i + 1].join.leave if i + 1 < len(placed) else None
        markers.update(_own_tempos(block, join.enter, stop, shift, markers, resolution))
        anchors += [
            event.tick + shift
            for event in block.chart.sections.get("SyncTrack", ())
            if event.kind == "A"
            and join.enter <= event.tick
            and (stop is None or event.tick < stop)
        ]

        _bars_between(
            signatures, before.block if before else None, block, join, leave, shift, resolution
        )
        bar = block.bar_from(join.enter)
        for tick, value in block.chart.signatures:
            if tick > bar and (stop is None or tick <= stop):
                signatures[tick + shift] = value

    tempo_map = _tempo_map(markers, resolution)
    sections: dict[str, list[ChartEvent]] = {"SyncTrack": [], "Events": []}
    clipped = []
    for i, item in enumerate(placed):
        following = placed[i + 1] if i + 1 < len(placed) else None
        clipped.append(_add_events(sections, item, shifts[i], following, tempo_map))
    for seconds, name in labels:
        tick = round(tempo_map.seconds_to_tick(seconds) / resolution) * resolution
        sections["Events"].append(ChartEvent("Events", tick, "E", f'"section <b>{name}</b>"'))

    sync = [ChartEvent("SyncTrack", tick, "B", str(bpm)) for tick, bpm in markers.items()]
    sync += [ChartEvent("SyncTrack", tick, "TS", value) for tick, value in signatures.items()]
    sync += [
        ChartEvent("SyncTrack", tick, "A", str(round(tempo_map.tick_to_seconds(tick) * 1e6)))
        for tick in anchors
        if tick in markers
    ]
    sections["SyncTrack"] = sorted(sync, key=lambda e: (e.tick, _SYNC_ORDER[e.kind]))
    chart = Chart(
        resolution,
        {name: tuple(sorted(found, key=lambda e: e.tick)) for name, found in sections.items()},
    )
    errors = [
        tempo_map.tick_to_seconds(max(item.block.first, item.join.enter) + shift)
        - item.block.time(max(item.block.first, item.join.enter))
        for item, shift in zip(placed, shifts, strict=True)
    ]
    own = {
        tick + shift
        for item, shift in zip(placed, shifts, strict=True)
        for tick in incomplete_bars(item.block.chart.signatures, resolution)
    }
    incomplete = [
        (tempo_map.tick_to_seconds(tick), tick in own)
        for tick in incomplete_bars(chart.signatures, resolution)
    ]
    return Merged(chart, shifts, errors, clipped, incomplete)


def _bars_between(
    signatures: dict[int, str],
    before: Block | None,
    block: Block,
    join: Join,
    leave: int,
    shift: int,
    resolution: int,
) -> None:
    """Fill the stretch between two songs with complete bars, up to B's first barline.

    They have the time signature that B starts with, as far as they fit. A bar also starts
    wherever the tempo changes noticeably, if whole beats allow it.
    """
    bar = block.bar_from(join.enter)
    signature, target = block.signature_at(bar), bar + shift
    fitting = block.opening_signature(bar)
    changes = [(join.enter + shift, join.bpm or 1, block.tempo_at(join.enter))]
    start = barline = following = length = 0
    now = ""
    if before is not None:
        start = max(tick for tick in signatures if tick <= leave)
        now = signatures[start]
        length = int(ticks_per_bar(now, resolution))
        barline = leave - (leave - start) % length
        following = leave if barline == leave else barline + length
        changes.append((leave, before.tempo_at(max(join.leave - 1, 0)), join.bpm))
    wanted = {
        tick
        for tick, old, new in changes
        if barline < tick < target
        and max(old / new, new / old) - 1 > SMALL
        and (tick - barline) % resolution == 0
        and ((target - tick) % resolution == 0 or join.offbeat)
    }
    # A's last bar stays as it is, unless a bar has to start inside it.
    complete = target >= following and not any(tick < following for tick in wanted)
    if complete and ((target - following) % resolution == 0 or join.offbeat):
        barline = following
    for tick in [tick for tick in signatures if tick > leave]:
        del signatures[tick]
    edges = [barline, *sorted(tick for tick in wanted if tick > barline), target]
    if before is not None and edges[1] - barline == resolution and barline < leave:
        # A's last bar is cut to one beat, which joins the bar before if nothing starts here.
        moved = leave - join.leave
        first, here = before.bar_from(before.first) + moved, barline - moved
        old, new = before.tempo_at(max(here - 1, 0)), before.tempo_at(here)
        room = barline - length >= max(start, first) and length <= 4 * resolution
        if room and length % resolution == 0 and max(old / new, new / old) - 1 <= SMALL:
            edges[0] = barline - length
    for first, end in zip(edges, edges[1:], strict=False):
        cut = end <= leave  # What is left of A's last bar.
        plain = plain_signature(Fraction(end - first), resolution) if cut else None
        for tick, value in (
            [(first, plain)]
            if plain
            else fill_bars(first, end, fitting, now or fitting, resolution, leave - first)
        ):
            if value != now:
                signatures[tick] = value
            now = value
    if now != signature:
        signatures[target] = signature


def _own_tempos(
    block: Block,
    enter: int,
    stop: int | None,
    shift: int,
    markers: dict[int, int],
    resolution: int,
) -> dict[int, int]:
    """A block's own tempo markers, from where it takes over to where it hands over."""
    own = {enter: block.chart.tempo_at(enter)}
    own |= {
        tick: bpm for tick, bpm in block.chart.tempos if tick > enter and (not stop or tick < stop)
    }
    if block.speed == 1.0:
        return {tick + shift: bpm for tick, bpm in own.items()}
    # At another speed every tempo is rounded again, so each marker aims for an
    # exact time, and long stretches get more of them.
    last = stop if stop is not None else block.last
    ticks = sorted({*own, *range(enter, max(last, enter) + 1, _SCALED_BEATS * resolution), last})
    ticks = [tick for tick in ticks if enter <= tick]
    known = {**markers, enter + shift: 120_000}
    now = _tempo_map(known, resolution).tick_to_seconds(enter + shift)
    found: dict[int, int] = {}
    for tick, following in zip(ticks, ticks[1:], strict=False):
        beats = (following - tick) / resolution
        bpm = max(round(60_000 * beats / (block.time(following) - now)), 1)
        found[tick + shift] = bpm
        now += 60_000 * beats / bpm
    if ticks[-1] + shift not in found:
        found[ticks[-1] + shift] = max(round(block.tempo_at(ticks[-1]) * 1000), 1)
    return found


def _early(block: Block) -> list[ChartEvent]:
    """What is marked before a song is first heard: its last section, and an open phrase."""
    before = [e for e in block.chart.sections.get("Events", ()) if e.tick < block.first]
    sections = [e for e in before if section_name(e) is not None][-1:]
    phrases = [e for e in before if phrase_marker(e)][-1:]
    return sections + [e for e in phrases if phrase_marker(e) == "start"]


def _add_events(
    sections: dict[str, list[ChartEvent]],
    item: Placed,
    shift: int,
    following: Placed | None,
    tempo_map: TempoMap,
) -> tuple[int, float]:
    """Add a block's events, cutting short those that outlast its audio."""
    block = item.block
    leave = following.join.leave if following else None
    early = _early(block) if item.begins else []
    # They are moved to where the song is first heard.
    first = tempo_map.seconds_to_tick(block.time(block.first))
    if block.first >= item.join.enter:
        first = block.first + shift
    heard = tempo_map.seconds_to_tick(max(block.time(0) + block.entry * block.speed, 0.0))
    opening = min(heard, first)
    names = [
        e
        for e in block.chart.sections.get("Events", ())
        if section_name(e) is not None and (e.tick >= block.first or e in early)
    ]
    first_name = names[0] if names and item.begins else None
    if item.begins and first_name is None:
        sections["Events"].append(
            ChartEvent("Events", first, "E", f'"section <b>{item.song.name}</b>"')
        )
    count, most = 0, 0.0
    for section, events in block.chart.sections.items():
        if section == "SyncTrack":
            continue
        out = sections.setdefault(section, [])
        for event in events:
            moves = section == "Events" and event in early
            if not moves and not block.first <= event.tick <= block.last:
                continue
            tick = opening if moves else event.tick + shift
            if not moves and event.tick < item.join.enter:
                # So is a lyric before its song's tempo map takes over.
                tick = tempo_map.seconds_to_tick(block.time(event.tick))
            if leave is not None and following and event.tick > leave:
                # A lyric in the stretch between two songs is placed by time.
                limit = following.block.time(following.block.first)
                tick = tempo_map.seconds_to_tick(min(block.time(event.tick), limit))
            moved = replace(event, tick=tick)
            length = event_length(event)
            if event is first_name:
                moved = moved.with_text(f"section <b>{item.song.name}</b> - {section_name(event)}")
            elif leave is not None and following and event.tick + length > leave:
                # The tempo changes while it is held, so it ends by time instead.
                ends = block.time(event.tick + length)
                limit = min(block.end, following.block.time(following.block.first))
                cut = ends - limit
                end = tempo_map.seconds_to_tick(min(ends, limit))
                kept = min(max(end - moved.tick, 0), max(length, end - moved.tick))
                moved = replace(moved, value=f"{event.value.split()[0]} {kept}")
                if cut > _CLIP_REPORTED:
                    count, most = count + 1, max(most, cut)
            out.append(moved)
    return count, most


# --- Writing


def _common(values: Sequence[str]) -> str:
    """The value most songs have, or an empty text."""
    counted = Counter(value.strip() for value in values if value.strip())
    return counted.most_common(1)[0][0] if counted else ""


_TAG: Final = re.compile(r"<(/?)([^<>\s=/]+)[^<>]*(?:>|$)")


def split_names(text: str) -> list[str]:
    """Names in a list with commas, each with its own HTML tags.

    A tag around several names is given to each, so that they can be told apart.

    >>> split_names("<b>One</b>, Two")
    ['<b>One</b>', 'Two']
    >>> split_names("<color=#f00>One, <b>Two</b></color>")
    ['<color=#f00>One</color>', '<color=#f00><b>Two</b></color>']
    """
    names: list[str] = []
    opened: list[tuple[str, str]] = []  # Tags open now: as written, and their names.
    now = ""

    def end() -> None:
        nonlocal now
        name = now.strip() + "".join(f"</{tag}>" for _, tag in reversed(opened))
        while (tidy := re.sub(r"<([^<>\s=/]+)[^<>]*></\1>", "", name)) != name:  # Empty tags.
            name = tidy
        if _TAG.sub("", name).strip():
            names.append(name.strip())
        now = "".join(tag for tag, _ in opened)

    at = 0
    while at < len(text):
        match = _TAG.match(text, at)
        if match is None:
            if text[at] == ",":
                end()
            elif text[at] != " " or _TAG.sub("", now).strip():
                now += text[at]
            at += 1
            continue
        at = match.end()
        if not match[0].endswith(">"):  # Cut off in the song's own details.
            break
        now += match[0]
        if not match[1]:
            opened.append((match[0], match[2]))
        else:
            for i in range(len(opened) - 1, -1, -1):
                if opened[i][1].lower() == match[2].lower():
                    del opened[i]
                    break
    end()
    return names


def charters(songs: Sequence[Song]) -> str:
    """Everyone who charted a song, in order, each once, with the HTML tags of their name.

    One name written with and without tags is one person, and the tags are kept.
    """
    found: dict[str, str] = {}
    for song in songs:
        for name in split_names(song.metadata.charter):
            plain = _TAG.sub("", name).strip().casefold()
            if plain not in found or ("<" in name and "<" not in found[plain]):
                found[plain] = name
    return ", ".join(found.values())


def details(
    songs: Sequence[Song], seconds: float, number: int, first_origin: float
) -> dict[str, str]:
    """The values of the album's ``song.ini``."""
    metadata = [song.metadata for song in songs if song.chart]

    def shared(key: str) -> str:
        return _common([m.raw.get(key, "") for m in metadata])

    album = _common([m.album for m in metadata])
    values = {
        "name": f"{album or 'Album'} (Full Album)",
        "artist": _common([m.artist for m in metadata]),
        "album": album,
        "genre": _common([m.genre for m in metadata]),
        "year": _common([m.year for m in metadata]),
        "charter": charters(songs),
        "song_length": str(round(seconds * 1000)),
    }
    ratings: dict[str, int] = {}
    for m in metadata:
        for key, text in m.raw.items():
            if key.startswith("diff_") and text.strip().lstrip("-").isdigit():
                ratings[key] = max(ratings.get(key, -1), int(text))
    values |= {key: str(rating) for key, rating in sorted(ratings.items()) if rating >= 0}
    preview = metadata[0].preview_start_ms
    if preview is not None:
        values["preview_start_time"] = str(max(round(preview + first_origin * 1000), 0))
    values["icon"] = shared("icon")
    values["album_track"] = values["playlist_track"] = str(number)
    explicit = [m.raw.get("explicit_lyrics", "").lower() for m in metadata]
    if any(explicit):
        values["explicit_lyrics"] = str(any(e in ("true", "1") for e in explicit))
    for key in ("hopo_frequency", "eighthnote_hopo", "pro_drums", "five_lane_drums"):
        values[key] = shared(key)
    return {key: value for key, value in values.items() if value}


def ini_text(values: dict[str, str]) -> str:
    """A ``song.ini`` file."""
    return "[song]\r\n" + "".join(f"{key} = {value}\r\n" for key, value in values.items())


def ini_values(text: str) -> dict[str, str]:
    """The values in the text of a ``song.ini``, as a person may have edited it.

    >>> ini_values("[song]\\nname = One = Two\\nIcon=")
    {'name': 'One = Two', 'icon': ''}

    Raises:
        AlbumError: If a line would be lost or misread.
    """
    values: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.lower() == "[song]":
            continue
        key, equals, value = line.partition("=")
        key = key.strip().lower()
        if not equals or not key or key[0] in ";#[":
            raise AlbumError(f"Line {number} is not written as: key = value")
        if key in values:
            raise AlbumError(f"Line {number} sets {key} a second time.")
        values[key] = value.strip()
    return values


def ini_changes(defaults: dict[str, str], values: dict[str, str]) -> dict[str, str | None]:
    """What was changed or added in a ``song.ini``, with ``None`` for what was removed.

    >>> ini_changes({"name": "A", "icon": "b", "year": "1"}, {"name": "C", "year": "1"})
    {'name': 'C', 'icon': None}
    """
    changes: dict[str, str | None] = {
        key: value for key, value in values.items() if defaults.get(key) != value
    }
    return changes | {key: None for key in defaults if key not in values}


def with_changes(defaults: dict[str, str], changes: dict[str, str | None]) -> dict[str, str]:
    """The values of a ``song.ini`` after the changes that ``ini_changes`` gives."""
    merged = {**defaults, **changes}
    return {key: value for key, value in merged.items() if value is not None}


def chart_text(chart: Chart, values: dict[str, str], audio: str) -> str:
    """A ``notes.chart`` file."""

    def quoted(key: str) -> str:
        return '"' + values.get(key, "").replace('"', "'") + '"'

    lines = [
        "[Song]",
        "{",
        f"  Name = {quoted('name')}",
        f"  Artist = {quoted('artist')}",
        f"  Charter = {quoted('charter')}",
        f"  Album = {quoted('album')}",
        f'  Year = ", {values.get("year", "")}"',
        "  Offset = 0",
        f"  Resolution = {chart.resolution}",
        "  Player2 = bass",
        "  Difficulty = 0",
        "  PreviewStart = 0",
        "  PreviewEnd = 0",
        f"  Genre = {quoted('genre')}",
        '  MediaType = "cd"',
        f'  MusicStream = "{audio}"',
        "}",
    ]
    for name, events in chart.sections.items():
        lines += [f"[{name}]", "{"]
        lines += [f"  {e.tick} = {e.kind} {e.value}".rstrip() for e in events]
        lines.append("}")
    return "\r\n".join(lines) + "\r\n"
