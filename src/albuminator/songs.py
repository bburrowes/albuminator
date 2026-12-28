"""Finding an album's songs, and reading their charts, details and audio files."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Final

from chartography import ChartError
from chartography.edit import ChartEvent, edit_chart
from chartography.io import choose_chart, load_metadata, read_ini
from chartography.model import Metadata, TempoChange, TempoMap

# Audio files that Clone Hero plays during a song. Others, such as lead.wav, are ignored.
STEMS: Final = (
    "song",
    "guitar",
    "bass",
    "rhythm",
    "keys",
    "vocals",
    "vocals_1",
    "vocals_2",
    "drums",
    "drums_1",
    "drums_2",
    "drums_3",
    "drums_4",
    "crowd",
)
# If one stem has several files, the first of these wins.
AUDIO_TYPES: Final = (".opus", ".ogg", ".mp3", ".flac", ".wav")

# In an album's folder: choices made by hand, and the name of the full album chart made here,
# to tell it from one made by hand.
ADJUSTMENTS_FILE: Final = "albuminator.json"
MADE: Final = "made"

_FULL_ALBUM: Final = re.compile(
    r"[(\[]\s*(?:full[\s_-]*(?:album|ep|lp)\b[^)\]]*|FA|FEP)\s*[)\]]", re.IGNORECASE
)
_SECTION: Final = re.compile(r'"?\[?(?:section|prc)[ _](.*?)\]?"?\s*')
# Events about a whole song. In the middle of an album, "end" could stop the game there.
_WHOLE_SONG: Final = re.compile(r'"?\[?(?:end|music_start|music_end)\]?"?\s*')
_LYRIC: Final = re.compile(r'"?\[?lyric\b.*')
_PHRASE: Final = re.compile(r'"?\[?phrase_(start|end)\]?"?\s*')
_NUMBER: Final = re.compile(r"\s*(\d+)")


class AlbumError(Exception):
    """The album cannot be built, with a reason meant for people."""


def section_name(event: ChartEvent) -> str | None:
    """The name in a practice section event, or ``None`` for other events."""
    if event.kind != "E":
        return None
    match = _SECTION.fullmatch(event.value)
    return match[1].strip() if match else None


def phrase_marker(event: ChartEvent) -> str | None:
    """``start`` or ``end`` for an event that starts or ends a phrase of lyrics."""
    match = _PHRASE.fullmatch(event.value) if event.kind == "E" else None
    return match[1] if match else None


def is_silent(event: ChartEvent) -> bool:
    """Whether an event marks nothing that is heard: a section or a phrase, not a lyric."""
    return event.section == "Events" and event.kind == "E" and not _LYRIC.match(event.value)


@dataclass(frozen=True)
class Chart:
    """A chart's events as written, grouped by section and in tick order.

    Attributes:
        resolution: Ticks per beat.
        sections: Every event outside ``[Song]``.
    """

    resolution: int
    sections: dict[str, tuple[ChartEvent, ...]]

    def scaled(self, resolution: int) -> Chart:
        """The same chart at a multiple of its resolution."""
        if resolution == self.resolution:
            return self
        factor, left = divmod(resolution, self.resolution)
        if left:
            raise ValueError(f"{resolution} is not a multiple of {self.resolution}")

        def scale(event: ChartEvent) -> ChartEvent:
            value = event.value
            if event.kind in ("N", "S"):
                parts = value.split()
                if len(parts) == 2 and parts[1].isdigit():
                    value = f"{parts[0]} {int(parts[1]) * factor}"
            return replace(event, tick=event.tick * factor, value=value)

        return Chart(
            resolution, {name: tuple(map(scale, events)) for name, events in self.sections.items()}
        )

    @cached_property
    def tempos(self) -> tuple[tuple[int, int], ...]:
        """Tempo markers as tick and thousandths of a BPM. The first is at tick 0."""
        found = {0: 120_000}
        for event in self.sections.get("SyncTrack", ()):
            first = event.value.split()[:1]
            if event.kind == "B" and first and first[0].isdigit() and int(first[0]) > 0:
                found[event.tick] = int(first[0])
        return tuple(sorted(found.items()))

    @cached_property
    def signatures(self) -> tuple[tuple[int, str], ...]:
        """Time signatures as tick and value as written. The first is at tick 0."""
        found = {0: "4"}
        for event in self.sections.get("SyncTrack", ()):
            if event.kind == "TS" and event.value.split()[:1] not in ([], ["0"]):
                found[event.tick] = event.value
        return tuple(sorted(found.items()))

    @cached_property
    def tempo_map(self) -> TempoMap:
        """The tempo map, for turning ticks into seconds."""
        return TempoMap(self.resolution, tuple(TempoChange(t, b / 1000) for t, b in self.tempos))

    def tempo_at(self, tick: int) -> int:
        """Thousandths of a BPM at a tick."""
        index = bisect_right(self.tempos, (tick, 1 << 60)) - 1
        return self.tempos[max(index, 0)][1]

    @cached_property
    def played(self) -> tuple[ChartEvent, ...]:
        """Every event with a place in the music: all but tempo and time signatures."""
        events = (
            event
            for name, section in self.sections.items()
            if name != "SyncTrack"
            for event in section
        )
        return tuple(sorted(events, key=lambda event: event.tick))

    @cached_property
    def first_heard(self) -> int:
        """Tick of the first note or lyric, before which the audio can be cut."""
        ticks = (event.tick for event in self.played if not is_silent(event))
        return next(ticks, self.played[-1].tick)


def event_length(event: ChartEvent) -> int:
    """Ticks a note or phrase lasts, or 0."""
    if event.kind not in ("N", "S"):
        return 0
    parts = event.value.split()
    return int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0


@dataclass(frozen=True)
class Song:
    """One song folder.

    Attributes:
        folder: Where it is.
        name: Title, without surrounding spaces.
        number: Track number, if known.
        metadata: Details from ``song.ini`` and the chart.
        chart: Its chart, or ``None`` if it only has audio.
        audio: Its audio files by stem.
        file: The one file it is, if it has no folder of its own.
        optional: Whether it is left out unless a person includes it.
    """

    folder: Path
    name: str
    number: int | None
    metadata: Metadata
    chart: Chart | None
    audio: dict[str, Path]
    file: Path | None = None
    optional: bool = False

    @property
    def key(self) -> str:
        """What identifies it in an album's saved adjustments."""
        return self.folder.name if self.file is None else self.file.name

    @property
    def delay(self) -> float:
        """Seconds that the chart starts after the audio."""
        return self.metadata.delay_ms / 1000


@dataclass
class Album:
    """An album's songs in order.

    Attributes:
        folder: The folder holding the song folders.
        songs: In playing order.
        resolution: Ticks per beat that every chart was converted to.
        numbers: Track numbers that finished full album charts use, and the songs'.
        warnings: What a person should know about the songs.
        made: Number and folder name of a full album chart that Albuminator made before.
    """

    folder: Path
    songs: list[Song]
    resolution: int
    numbers: set[int] = field(default_factory=set)
    warnings: list[str] = field(default_factory=list)
    made: tuple[int, str] | None = None


def is_full_album(name: str) -> bool:
    """Whether a folder name is that of a finished full album chart.

    >>> is_full_album("14. Focus (Full Album)"), is_full_album("Reboot [Full Album Chart]")
    (True, True)
    >>> is_full_album("02. Full of Life")
    False
    """
    return _FULL_ALBUM.search(name) is not None


def read_chart_events(path: Path, resolution: int) -> Chart:
    """Read the events of a ``.chart`` file as written, but for those that mark its end."""
    sections: dict[str, list[ChartEvent]] = {}

    def collect(event: ChartEvent) -> ChartEvent:
        if event.kind != "E" or not _WHOLE_SONG.fullmatch(event.value):
            sections.setdefault(event.section, []).append(event)
        return event

    edit_chart(path, collect)  # Plans no change, so nothing can be saved.
    return Chart(
        resolution,
        {name: tuple(sorted(events, key=lambda e: e.tick)) for name, events in sections.items()},
    )


def _resolution(path: Path, metadata: Metadata) -> int:
    try:
        value = int(float(metadata.raw.get("Resolution", "")))
    except ValueError:
        value = 0
    if value <= 0:
        raise AlbumError(f"{path.parent.name}: the chart has no usable resolution.")
    return value


def find_audio(folder: Path) -> tuple[dict[str, Path], list[str]]:
    """A song folder's audio by stem, and the names of duplicates that were passed over."""
    found: dict[str, Path] = {}
    passed = []
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_TYPES]
    for path in sorted(files, key=lambda p: (AUDIO_TYPES.index(p.suffix.lower()), p.name.lower())):
        stem = path.stem.lower()
        if stem not in STEMS:
            continue
        if stem in found:
            passed.append(path.name)
        else:
            found[stem] = path
    return dict(sorted(found.items(), key=lambda item: STEMS.index(item[0]))), passed


def read_song(folder: Path) -> tuple[Song, list[str]] | None:
    """Read a song folder, or give ``None`` if it holds neither a chart nor audio.

    Raises:
        AlbumError: If its chart cannot be used.
    """
    names = [p.name for p in folder.iterdir() if p.is_file()]
    chosen = choose_chart(names)
    audio, passed = find_audio(folder)
    if chosen is None and not audio:
        return None
    chart = None
    if chosen is not None:
        path = folder / chosen
        if path.suffix.lower() == ".mid":
            raise AlbumError(f"{folder.name}: .mid charts are not supported yet, only .chart.")
        if not audio:
            raise AlbumError(f"{folder.name}: no audio file with a name Clone Hero uses.")
        try:
            metadata = load_metadata(folder)
            chart = read_chart_events(path, _resolution(path, metadata))
        except (ChartError, ValueError, OSError) as error:
            raise AlbumError(f"{folder.name}: {error}") from error
        if not chart.played:
            chart = None
    else:
        ini = next((folder / name for name in names if name.lower() == "song.ini"), None)
        metadata = read_ini(ini.read_bytes()) if ini else Metadata()
    warnings = [f"{folder.name}: {name} was ignored, as another file has the same part."
                for name in passed]  # fmt: skip
    number = None
    for text in (
        metadata.raw.get("album_track", ""),
        metadata.raw.get("track", ""),
        metadata.raw.get("playlist_track", ""),
        folder.name,
    ):
        match = _NUMBER.match(text)
        if match and 0 < int(match[1]) < 1000:
            number = int(match[1])
            break
    name = metadata.name.strip() or re.sub(r"^\s*\d+\s*[.\-)]*\s*", "", folder.name)
    return Song(folder, name, number, metadata, chart, audio), warnings


def in_order(songs: Iterable[Song]) -> tuple[list[Song], bool]:
    """Songs by track number, or by folder name if the numbers cannot be trusted."""
    listed = sorted(songs, key=lambda song: _natural(song.folder.name))
    numbers = [song.number for song in listed]
    if None in numbers or len(set(numbers)) < len(numbers):
        return listed, False
    return sorted(listed, key=lambda song: song.number or 0), True


def _natural(name: str) -> list[tuple[int, int, str]]:
    return [
        (0, int(part), "") if part.isdigit() else (1, 0, part.lower())
        for part in re.split(r"(\d+)", name)
        if part
    ]


def common_resolution(resolutions: Sequence[int]) -> int:
    """The smallest resolution that every chart can be converted to exactly."""
    from math import lcm

    return lcm(*resolutions) if resolutions else 192


def _made_here(folder: Path) -> bool:
    """Whether Albuminator made a full album chart."""
    try:
        path = folder.parent / ADJUSTMENTS_FILE
        if path.is_file():
            if json.loads(path.read_text(encoding="utf-8-sig")).get(MADE) == folder.name:
                return True
        # Earlier versions left a mark in the song.ini instead.
        found = read_ini((folder / "song.ini").read_bytes())
    except (OSError, ValueError, AttributeError):
        return False
    return found.raw.get("made_with", "").strip().lower() == "albuminator"


def read_album(folder: Path, made_before: str | None = None) -> Album:
    """Read every song in an album folder. Finished full album charts are skipped.

    Args:
        folder: The album's folder.
        made_before: Folder name of a full album chart known to be made by Albuminator.

    Raises:
        AlbumError: If there are no charts, or one cannot be used.
    """
    if not folder.is_dir():
        raise AlbumError(f"There is no folder {folder}.")
    songs, warnings, problems = [], [], []
    numbers = set()
    made = None
    for path in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if is_full_album(path.name):
            match = _NUMBER.match(path.name)
            if match:
                numbers.add(int(match[1]))
                if path.name == made_before or _made_here(path):
                    made = int(match[1]), path.name
            continue
        try:
            found = read_song(path)
        except AlbumError as error:
            problems.append(str(error))
            continue
        if found is None:
            warnings.append(f"{path.name}: skipped, as it has no chart or audio.")
            continue
        songs.append(found[0])
        warnings += found[1]
    if problems:
        raise AlbumError("\n".join(problems))
    if not any(song.chart for song in songs):
        raise AlbumError(f"There are no song folders with a .chart in {folder}.")
    songs, trusted = in_order(songs)
    if not trusted:
        warnings.append(
            "Track numbers are missing or repeated, so songs are in order of folder name. "
            "Check the order."
        )
    resolution = common_resolution([song.chart.resolution for song in songs if song.chart])
    songs = [
        replace(song, chart=song.chart.scaled(resolution)) if song.chart else song for song in songs
    ]
    numbers |= {song.number for song in songs if song.number is not None}
    return Album(folder, songs, resolution, numbers, warnings, made)
