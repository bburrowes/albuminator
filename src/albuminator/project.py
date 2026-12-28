"""The two steps of making a full album chart: ``analyze`` plans it, ``build`` writes it.

Nothing here prints, asks questions or uses Qt, so the command line and Backbeat
share it. ``analyze`` changes nothing on disk.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Final

import numpy as np

from albuminator import audio as sound
from albuminator.audio import LOOK, Clip, Codec, Samples
from albuminator.leadin import LeadIn, find_lead_in, trailing_silence
from albuminator.locate import AlbumAudio, Found, locate, locate_all
from albuminator.merge import (
    Merged,
    Placed,
    chart_text,
    details,
    ini_text,
    merge,
    with_changes,
)
from albuminator.seams import Block, Freedom, Join, Side, solve
from albuminator.songs import (
    ADJUSTMENTS_FILE,
    MADE,
    Album,
    AlbumError,
    Chart,
    Song,
    phrase_marker,
    read_album,
)
from albuminator.tracks import match_songs, with_files

GAP: Final = 1.0  # Least seconds of silence between songs that do not run into each other.
_GAP_ROOM: Final = 2.5  # Most seconds more than that, to keep the tempo map clean.
_QUIET_EDGE: Final = -50.0  # dB. Silence beside an edge quieter than this is not noticed.
_HARD_STOP: Final = 12.0  # dB that a song must start louder than the last ended.
_TAIL: Final = 20.0  # Seconds read from the end of a song.
_UNCHARTED: Final = 10.0  # Seconds. A shorter gap is not a track of its own,
_MISSING: Final = 3.0  # unless a track number is missing there: then this is enough.
_OVERLAP: Final = 1.0  # Seconds of shared audio needed to overlap two songs.

Progress = Callable[[float, str], None]


class Cancelled(Exception):
    """The person stopped the work."""


@dataclass(frozen=True)
class Settings:
    """How to make an album.

    Attributes:
        album_audio: The whole album's audio, or ``None`` to join the songs' own.
        keep_lead_ins: Keep every song's clicks or silence, not just the first's.
        codec: Format of the album's audio.
        bitrate: About how many kbps it has.
        song_audio: A folder of audio files to use in place of the songs' own, when
            they are joined. Files are matched by name or track number.
    """

    album_audio: Path | None = None
    keep_lead_ins: bool = False
    codec: Codec = "opus"
    bitrate: int = 80
    song_audio: Path | None = None


@dataclass(frozen=True)
class Adjustment:
    """Choices made by hand for one song. ``None`` leaves each to Albuminator.

    Attributes:
        skip: Leave the song out, or ``False`` to include one that is not by default.
        name: Name for its section.
        order: Place in the album, from 1.
        cut: Seconds into its audio where it is cut from.
        start: Album time where its audio starts, when the album's audio is given.
        silence: Seconds of silence added before it, or removed if negative.
        beats: Beats between the song before and this one.
        audio: File to use in place of the song's own audio, when songs are joined. It
            can be relative to the album's folder.
        offset: Seconds into that file where the song's own audio would start.
            Negative if the file starts later than the song's own does.
        end: Seconds into its audio where it stops.
        overlap: Seconds it plays together with the end of the song before, crossfaded.
        fade_in: Seconds it fades in over.
        fade_out: Seconds it fades out over.
        leave: Beat of its chart where its tempo map hands over to the next song's.
        enter: Beat of its chart where its tempo map takes over from the song before.
        tempo: Whose tempo map to follow where either could be in the transition into it:
            that of the song ``before``, or this one's, the one ``after``.
        approved: Whether a person has checked the transition into it.
    """

    skip: bool | None = None
    name: str | None = None
    order: float | None = None
    cut: float | None = None
    start: float | None = None
    silence: float | None = None
    beats: float | None = None
    audio: str | None = None
    offset: float | None = None
    end: float | None = None
    overlap: float | None = None
    fade_in: float | None = None
    fade_out: float | None = None
    leave: float | None = None
    enter: float | None = None
    tempo: Side | None = None
    approved: bool = False


# The numbers in an ``Adjustment``.
_NUMBERS: Final = (
    "order", "cut", "start", "silence", "beats", "offset",
    "end", "overlap", "fade_in", "fade_out", "leave", "enter",
)  # fmt: skip


@dataclass(frozen=True)
class Adjustments:
    """Every choice made by hand for an album.

    Attributes:
        songs: By song folder name, or by ``Row.key`` for what has no folder.
        tracks: Names of tracks without a folder, by track number. A name in ``songs``
            is used first.
        ini: Values for the album's ``song.ini`` in place of those worked out, by key.
            ``None`` leaves a key out.
    """

    songs: dict[str, Adjustment] = field(default_factory=dict)
    tracks: dict[int, str] = field(default_factory=dict)
    ini: dict[str, str | None] = field(default_factory=dict)

    def of(self, song: Song) -> Adjustment:
        """A song's adjustments."""
        return self.songs.get(song.key, Adjustment())


@dataclass(frozen=True)
class Row:
    """One line of an analysis: a song, or a stretch of the album without a chart.

    Attributes:
        name: The song's name.
        key: What identifies it in ``Adjustments.songs``: its folder's name, its file's if
            it has no folder, or a name such as ``Track 1`` for a stretch of the album.
        track: The track number of a stretch of the album, if one is missing there.
        start: Album time where it starts.
        lead_in: How its own audio starts.
        cut: Seconds of its audio that were cut from the start.
        silence: Seconds of silence added before it, or removed if negative.
        join: How the song before hands over to it.
        tempos: BPM of the song before, between the two, and of this song.
        likeness: How well it matched the album's audio, from 0 to 1.
        error: Seconds its first event is away from its audio.
        notes: Everything worth knowing about it.
        review: Whether a person should check it.
        missing: Whether it was not found in the audio given for it.
        audio: The file used in place of its own audio.
        offset: Seconds into that file where its own audio would start.
        approved: Whether a person has checked it, so it needs no review.
        charted: Whether it has a chart.
        optional: Whether it is left out unless a person includes it.
    """

    name: str
    key: str
    start: float
    track: int | None = None
    lead_in: LeadIn | None = None
    cut: float = 0.0
    silence: float = 0.0
    join: Join | None = None
    tempos: tuple[float, float, float] | None = None
    likeness: float | None = None
    error: float = 0.0
    notes: tuple[str, ...] = ()
    review: bool = False
    missing: bool = False
    audio: Path | None = None
    offset: float | None = None
    approved: bool = False
    charted: bool = True
    optional: bool = False

    @property
    def transition(self) -> str:
        """How the song before hands over to it, in a few words."""
        if self.tempos is None or self.join is None or not self.join.ticks:
            return "-"
        before, between, after = self.tempos
        return f"{before:.0f} > {between:.0f} > {after:.0f} BPM"


@dataclass(frozen=True)
class Analysis:
    """A planned album.

    Attributes:
        album: The songs.
        settings: The settings it was made with.
        rows: What will be made, in order.
        problems: Why it cannot be built. Empty if it can.
        warnings: What a person should know.
        merged: The chart, if it can be built.
        clips: The songs' audio, when it is joined. Empty if the album's is given.
        rate: Sample rate that ``clips`` are in.
        total: Samples in the album.
        values: The values of its ``song.ini``, with those chosen by hand.
        defaults: The values that were worked out for it.
        left_out: Songs, files and stretches of the album that could be included.
        output: The folder suggested for it.
        placed: Each stretch of a chart, with its place in the album.
        row_of: The index of each one's row.
    """

    album: Album
    settings: Settings
    rows: tuple[Row, ...]
    problems: tuple[str, ...]
    warnings: tuple[str, ...]
    merged: Merged | None
    clips: tuple[Clip, ...]
    rate: int
    total: int
    values: dict[str, str]
    output: Path
    placed: tuple[Placed, ...] = ()
    row_of: tuple[int, ...] = ()
    defaults: dict[str, str] = field(default_factory=dict)
    left_out: tuple[Row, ...] = ()

    @property
    def seconds(self) -> float:
        """How long the album is."""
        return self.total / self.rate if self.rate else 0.0


# --- Adjustments


def load_adjustments(folder: Path) -> Adjustments:
    """Read an album's saved adjustments. There are none if it has no file of them.

    Raises:
        AlbumError: If the file cannot be understood.
    """
    path = folder / ADJUSTMENTS_FILE
    if not path.is_file():
        return Adjustments()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        songs = {str(key): Adjustment(**value) for key, value in data.get("songs", {}).items()}
        tracks = {int(key): str(value) for key, value in data.get("tracks", {}).items()}
        ini = dict(data.get("ini", {}))
    except (OSError, ValueError, TypeError, AttributeError) as error:
        raise AlbumError(f"{path} could not be read: {error}") from error
    for key, value in songs.items():
        if value.audio is not None and not isinstance(value.audio, str):
            raise AlbumError(f"{path}: audio of {key} must be the path of a file.")
        if value.tempo not in (None, "before", "after"):
            raise AlbumError(f'{path}: tempo of {key} must be "before" or "after".')
        for name in _NUMBERS:
            number = getattr(value, name)
            if number is not None and (
                isinstance(number, bool) or not isinstance(number, (int, float))
            ):
                raise AlbumError(f"{path}: {name} of {key} must be a number.")
    for key, value in ini.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            ini[key] = str(value)
        elif value is not None and (not isinstance(value, str) or len(value.splitlines()) > 1):
            raise AlbumError(f"{path}: {key} of ini must be one line of text, or null.")
    return Adjustments(songs, tracks, {key.strip().lower(): value for key, value in ini.items()})


def save_adjustments(folder: Path, adjustments: Adjustments) -> None:
    """Save an album's adjustments beside its songs, or remove the file if there are none."""
    path = folder / ADJUSTMENTS_FILE
    empty = Adjustment()
    songs: dict[str, dict[str, Any]] = {
        key: {
            name: v
            for name, v in asdict(value).items()
            if v is not None and (name != "approved" or v)
        }
        for key, value in adjustments.songs.items()
        if value != empty
    }
    made = _saved_name(path)
    if not songs and not adjustments.tracks and not adjustments.ini and made is None:
        path.unlink(missing_ok=True)
        return
    data: dict[str, Any] = {} if made is None else {MADE: made}
    data |= {"songs": songs, "tracks": {str(k): v for k, v in sorted(adjustments.tracks.items())}}
    if adjustments.ini:
        data["ini"] = adjustments.ini
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _saved_name(path: Path) -> str | None:
    """The folder name of the full album chart made here before, if it is known."""
    try:
        name = json.loads(path.read_text(encoding="utf-8-sig")).get(MADE)
    except (OSError, ValueError, AttributeError):
        return None
    return name if isinstance(name, str) else None


def _save_name(folder: Path, name: str) -> None:
    """Remember the full album chart made in an album's folder, so it can be made again."""
    path = folder / ADJUSTMENTS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}
        if data.get(MADE) != name:
            text = json.dumps({**data, MADE: name}, indent=2, ensure_ascii=False)
            path.write_text(text + "\n", encoding="utf-8")
    except (OSError, ValueError, AttributeError):
        pass  # The next album gets a new number, and nothing else is lost.


def _adjusted(album: Album, adjustments: Adjustments) -> tuple[Album, list[Row]]:
    """Apply names, order and songs left out. Gives those left out too."""
    found: list[Song] = []
    moved: list[tuple[float, Song]] = []
    left_out = []
    for song in album.songs:
        wanted = adjustments.of(song)
        skip = song.optional if wanted.skip is None else wanted.skip
        if skip:
            notes = () if song.file is None else (f"from {song.file.name}",)
            left_out.append(
                Row(
                    wanted.name or song.name,
                    song.key,
                    0.0,
                    notes=notes if song.chart else (*notes, "no chart"),
                    charted=song.chart is not None,
                    optional=song.optional,
                )
            )
            continue
        song = replace(song, name=wanted.name or song.name)
        if wanted.order is None:
            found.append(song)
        else:
            moved.append((wanted.order, song))
    # Each song moved is put where it ends up at the place chosen for it.
    for order, song in sorted(moved, key=lambda item: item[0]):
        found.insert(max(math.ceil(order) - 1, 0), song)
    if not any(song.chart for song in found):
        raise AlbumError("Every charted song is left out.")
    return replace(album, songs=found), left_out


# --- Analyzing


@dataclass(frozen=True)
class _Heard:
    """What was measured in one song's own audio."""

    seconds: float
    lead_in: LeadIn
    silence: float  # At the end.
    tail: float  # Loudness of the end, before that silence is counted.
    head: float  # Loudness where the music starts.
    ending: Samples
    opening: Samples


_Pieces = Sequence[tuple[float, float, float, float]]


@dataclass(frozen=True)
class _Take:
    """The audio used for a song, and where the song's own audio is in it.

    Attributes:
        song: The song, with the audio that is used.
        pieces: Stretches of the song's own audio: their start and stop, and where its
            start would be in the audio used, and at what speed. One, unless the audio
            used was edited.
        own_cut: Where the music starts in the song's own audio.
        file: The file used in place of the song's own audio.
        found: How the two were lined up, if they were.
        failed: Whether they could not be.
    """

    song: Song
    pieces: _Pieces = ((0.0, float("inf"), 0.0, 1.0),)
    own_cut: float = 0.0
    file: Path | None = None
    found: Found | None = None
    failed: bool = False

    def time(self, chart_seconds: float) -> float:
        """Where a time in the chart is, in the audio used."""
        own = chart_seconds + self.song.delay
        inside = [piece for piece in self.pieces if piece[0] <= own]
        _, _, origin, speed = inside[-1] if inside else self.pieces[0]
        return origin + own * speed


def _take(song: Song, file: Path | None, offset: float | None) -> _Take:
    """Line a song up with the file given for it, by their sound."""
    if file is None:
        return _Take(song)
    used = replace(song, audio={"song": file})
    if song.chart is None:
        return _Take(used, file=file)
    lead_in = _listen(_Take(song)).lead_in.cut
    if offset is not None:
        return _Take(used, ((0.0, float("inf"), offset, 1.0),), lead_in, file)
    found = locate(AlbumAudio(sound.look([file])), sound.look(list(song.audio.values())), lead_in)
    if found is None:
        return _Take(used, own_cut=lead_in, file=file, failed=True)
    pieces = [(p.start, p.stop, p.origin, p.speed) for p in found.pieces]
    # The file may go on for longer than the song's own audio.
    pieces[-1] = (pieces[-1][0], float("inf"), *pieces[-1][2:])
    return _Take(used, pieces, lead_in, file, found)


def _stamp(*paths: Path) -> tuple[tuple[str, int, int], ...]:
    """What tells whether files have changed."""
    found = [(path, path.stat()) for path in paths]
    return tuple((str(path), stat.st_mtime_ns, stat.st_size) for path, stat in found)


Memory = dict[object, Any]


def _hear(job: tuple[Song, Path | None, float | None], memory: Memory) -> tuple[_Take, _Heard]:
    song, file, offset = job
    files = [song.file] if song.file else [p for p in song.folder.iterdir() if p.is_file()]
    resolution = song.chart.resolution if song.chart else 0
    key = ("heard", _stamp(*sorted(files), *([file] if file else [])), offset, resolution)
    if key not in memory:
        take = _take(*job)
        memory[key] = take, _listen(take)
    take, heard = memory[key]
    return replace(take, song=replace(take.song, name=song.name)), heard


def _replacements(
    album: Album, settings: Settings, adjustments: Adjustments
) -> tuple[dict[str, Path], list[str]]:
    """The files to use in place of songs' own audio, by song, and warnings.

    Files that no song has are added to the album, as songs without a chart.
    """
    if settings.album_audio is not None:
        if settings.song_audio is not None:
            raise AlbumError("Give the whole album's audio or a folder of songs' audio, not both.")
        return {}, []
    left: list[Path] = []
    found: dict[str, Path] = {}
    warnings = []
    folder = settings.song_audio
    if folder is not None:
        if not folder.is_dir():
            raise AlbumError(f"There is no folder {folder}.")
        found, left = match_songs(album.songs, folder)
        if not found:
            raise AlbumError(f"No audio file in {folder} has a song's name or track number.")
    own = [song for song in album.songs if not adjustments.of(song).skip]
    chosen_files = [adjustments.of(song).audio for song in own]
    taken = {(album.folder / chosen).resolve() for chosen in chosen_files if chosen}
    album.songs = with_files(album.songs, [path for path in left if path.resolve() not in taken])
    added = [song for song in album.songs if song.file is not None]
    album.numbers |= {song.number for song in added if song.number is not None}
    for song in album.songs:
        wanted = adjustments.of(song)
        chosen = wanted.audio
        if chosen and not (song.optional if wanted.skip is None else wanted.skip):
            path = album.folder / chosen  # Stays as it is if it is a whole path.
            if not path.is_file():
                raise AlbumError(f"{song.name}: there is no file {path}.")
            found[song.key] = path
    if folder is not None:
        without = [song.name for song in own if song.key not in found]
        if without:
            warnings.append(f"No file was given for {', '.join(without)}, so their own is used.")
        doubtful = [
            song.key for song in added if song.optional and adjustments.of(song).skip is None
        ]
        if doubtful:
            warnings.append(
                f"Left out unless you include them, as they seem to be other versions of the "
                f"songs, or the whole album: {', '.join(doubtful)}."
            )
        numbers = [song.number for song in own]
        placed = None not in numbers and len(set(numbers)) == len(numbers)
        for song in added:
            wanted = adjustments.of(song)
            known = placed and song.number is not None or wanted.order is not None
            if not known and not wanted.skip and song.key not in doubtful:
                warnings.append(
                    f"{song.key} has no chart, and its place in the album is not known, "
                    "so it comes last. Check the order."
                )
    return found, warnings


def _half_beats(chart: Chart, until: int) -> list[float]:
    half = max(chart.resolution // 2, 1)
    stop = min(until, chart.resolution * 256)
    return [chart.tempo_map.tick_to_seconds(tick) for tick in range(0, stop + 1, half)]


def _listen(take: _Take) -> _Heard:
    song = take.song
    files = list(song.audio.values())
    seconds = sound.duration(files)
    first = heard = None
    beats: list[float] = []
    if song.chart:
        # A phrase of lyrics can be marked long before it is sung, even during a count-in.
        played = song.chart.played
        tick = next((e.tick for e in played if not phrase_marker(e)), song.chart.first_heard)
        first, heard = (
            max(take.time(song.chart.tempo_map.tick_to_seconds(t)), 0.0)
            for t in (tick, song.chart.first_heard)
        )
        beats = [take.time(t) for t in _half_beats(song.chart, tick)]
    opening = sound.look(files, 0.0, min(max(heard or 0.0, 8.0), 60.0) + 4.0)
    lead_in = find_lead_in(opening, first, beats, heard)
    if take.file is not None and take.own_cut > 0 and take.time(-song.delay + take.own_cut) < 0.1:
        lead_in = LeadIn("music", 0.0)  # Given without the count-in that its own has.
    from_ = max(seconds - _TAIL, 0.0)
    ending = sound.look(files, from_)
    at = int(lead_in.cut * LOOK)
    return _Heard(
        seconds,
        lead_in,
        trailing_silence(ending),
        sound.level(ending[-LOOK // 10 :]),
        sound.level(opening[at : at + LOOK // 10]),
        ending,
        opening[at:],
    )


def analyze(
    folder: Path,
    settings: Settings = Settings(),  # noqa: B008 - it cannot change.
    adjustments: Adjustments | None = None,
    *,
    progress: Progress = lambda share, text: None,
    cancelled: Callable[[], bool] = lambda: False,
    memory: Memory | None = None,
    made_before: str | None = None,
) -> Analysis:
    """Plan a full album chart, changing nothing on disk.

    Args:
        folder: The folder with the album's song folders.
        settings: How to make it.
        adjustments: Choices made by hand. Read from the folder by default.
        progress: Called with the share done, from 0 to 1, and what is happening.
        cancelled: Checked often. When it gives ``True``, the work stops.
        memory: Keeps what was heard in the audio. Give the same one again to plan the
            same album with other choices quickly.
        made_before: Folder name of the full album chart made here before, to suggest it
            again. Read from the folder's adjustments if they have it.

    Raises:
        AlbumError: If the folder or the audio cannot be used at all.
        Cancelled: If it was cancelled.
    """

    def step(share: float, text: str) -> None:
        if cancelled():
            raise Cancelled
        progress(share, text)

    memory = {} if memory is None else memory
    step(0.0, "Reading charts")
    if adjustments is None:
        adjustments = load_adjustments(folder)
    album = read_album(folder, made_before)
    if settings.album_audio is not None and not settings.album_audio.is_file():
        raise AlbumError(f"There is no file {settings.album_audio}.")

    files, notices = _replacements(album, settings, adjustments)
    album, left_out = _adjusted(album, adjustments)
    jobs = [(song, files.get(song.key), adjustments.of(song).offset) for song in album.songs]
    takes: list[_Take] = []
    heard: list[_Heard] = []
    with ThreadPoolExecutor(4) as pool:
        try:
            for i, (take, result) in enumerate(pool.map(partial(_hear, memory=memory), jobs)):
                takes.append(take)
                heard.append(result)
                step(0.05 + 0.25 * (i + 1) / len(album.songs), "Listening to songs")
        except (RuntimeError, OSError) as error:  # libsndfile reports bad files as these.
            pool.shutdown(cancel_futures=True)
            raise AlbumError(f"A song's audio could not be read: {error}") from error
        except Cancelled:
            pool.shutdown(cancel_futures=True)
            raise

    if settings.album_audio is None:
        plan = _join_songs(album, takes, heard, settings, adjustments, step)
        plan.warnings = notices + plan.warnings
    else:
        plan = _use_album_audio(album, heard, settings, adjustments, step, memory)
    plan.left_out = left_out + plan.left_out
    step(0.9, "Building the chart")
    return _finish(album, settings, plan, adjustments)


@dataclass
class _Plan:
    """What ``analyze`` worked out, before the chart is built."""

    placed: list[Placed] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)
    row_of: list[int] = field(default_factory=list)  # Each placed block's row.
    labels: list[tuple[float, str]] = field(default_factory=list)
    clips: list[Clip] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rate: int = sound.OPUS_RATE
    total: int = 0
    origin: float = 0.0  # Album time of the first charted song's audio.
    left_out: list[Row] = field(default_factory=list)


def _song_blocks(
    song: Song, chart: Chart, pieces: _Pieces, base: float, end: float, entry: float
) -> list[Block]:
    """A song's blocks: one, or more if its audio was edited.

    Args:
        song: The song.
        chart: Its chart.
        pieces: Where the song's own audio is in the audio used.
        base: Album time where the audio used starts.
        end: Album time where it ends.
        entry: Seconds into the song's own audio where it is first heard.
    """
    found = []
    # Sections and phrases marked before the audio is first heard do not hold it back.
    start_tick = chart.first_heard
    for event in chart.played:
        if chart.tempo_map.tick_to_seconds(event.tick) + song.delay >= entry - 1e-6:
            start_tick = min(start_tick, event.tick)
            break
    ticks = sorted({event.tick for event in chart.played if event.tick >= start_tick})
    times = [chart.tempo_map.tick_to_seconds(tick) + song.delay for tick in ticks]
    for k, (start, stop, origin, speed) in enumerate(pieces):
        inside = [
            tick
            for tick, time in zip(ticks, times, strict=True)
            if (k == 0 or time >= start) and (k == len(pieces) - 1 or time < stop)
        ]
        if inside:
            found.append(
                Block(
                    chart,
                    base + origin + song.delay * speed,
                    min(base + origin + stop * speed, end),
                    max((entry if k == 0 else start) - song.delay, 0.0),
                    inside[0],
                    inside[-1],
                    speed,
                )
            )
    return found


def _tempos(before: Block | None, block: Block, join: Join) -> tuple[float, float, float]:
    after = block.tempo_at(join.enter)
    first = before.tempo_at(join.leave) if before else after
    return first, join.bpm or first, after


def _join_notes(join: Join) -> list[str]:
    notes = []
    if join.offbeat:
        notes.append(
            f"starts {join.offbeat:g} beats off the beat, after a measure of an odd length"
        )
    if join.jump > 0.1:
        notes.append(f"tempo jumps by {join.jump:.0%} inside a measure")
    if join.change > 0.03:
        notes.append(f"tempo changes by {join.change:.0%}")
    return notes


def _shared_audio(ending: Samples, opening: Samples) -> float:
    """Seconds at the end of one song that the start of the next repeats, or 0."""
    size = int(_OVERLAP * LOOK)
    if len(opening) < size or len(ending) <= size or sound.level(opening[:size]) < _QUIET_EDGE:
        return 0.0
    n = 1 << int(np.ceil(np.log2(len(ending) + size)))
    first = opening[:size]
    match = np.fft.irfft(np.fft.rfft(ending, n) * np.conj(np.fft.rfft(first, n)), n)
    total = np.concatenate([[0.0], np.cumsum(np.square(ending, dtype=np.float64))])
    energy = np.sqrt(np.maximum(total[size:] - total[:-size], 1e-4))
    alike = match[: len(energy)] / energy / float(np.sqrt(np.sum(first**2)))
    at = int(alike.argmax())
    overlap = len(ending) - at
    if alike[at] < 0.9 or overlap > len(opening):
        return 0.0
    # All of it must match, second by second: a riff that returns only matches in part.
    for start in range(0, overlap - size + 1, size):
        a, b = ending[at + start : at + start + size], opening[start : start + size]
        scale = float(np.sqrt(np.sum(a**2) * np.sum(b**2)))
        if scale > 1e-3 and float(np.dot(a, b)) / scale < 0.85:
            return 0.0
    return overlap / LOOK


def _join_songs(
    album: Album,
    takes: Sequence[_Take],
    heard: Sequence[_Heard],
    settings: Settings,
    adjustments: Adjustments,
    step: Progress,
) -> _Plan:
    """Lay the songs' own audio, or files given in place of it, end to end."""
    plan = _Plan()
    rates = {sound.sample_rate(path) for take in takes for path in take.song.audio.values()}
    plan.rate = sound.OPUS_RATE if settings.codec == "opus" or len(rates) > 1 else next(iter(rates))
    rate = plan.rate
    end = 0  # Sample where the album's audio ends so far.
    tail = -100.0
    before: _Heard | None = None
    still = 0.0  # Seconds of silence, or close to it, at the end so far.
    previous = Adjustment()

    for i, (take, now) in enumerate(zip(takes, heard, strict=True)):
        song = take.song
        step(0.3 + 0.6 * i / len(album.songs), f"Joining {song.name}")
        wanted = adjustments.of(song)
        lead_in = now.lead_in
        if wanted.cut is not None:
            lead_in = LeadIn("set by hand", max(wanted.cut, 0.0))
            if song.chart:
                first = take.time(song.chart.tempo_map.tick_to_seconds(song.chart.first_heard))
                if lead_in.cut > first:
                    plan.problems.append(f"{song.name}: the cut is after its first note or lyric.")
                    lead_in = LeadIn("set by hand", max(first, 0.0))
        elif i == 0 or settings.keep_lead_ins:
            lead_in = LeadIn(lead_in.kind, 0.0)
        cut = round(lead_in.cut * rate)
        head = now.head if lead_in.cut else -100.0 if lead_in.kind == "silence" else now.head
        notes: list[str] = []
        review = False
        if now.lead_in.kind == "unclear" and i and wanted.cut is None:
            notes.append("starts with something that may be a count-in, so it was not cut")
            review = not settings.keep_lead_ins

        # Where this song's audio stops: long silences are shortened.
        length = round(now.seconds * rate)
        used = length - round(max(now.silence - GAP, 0.0) * rate)
        chart = song.chart
        origin_in_file, speed = take.pieces[0][2:]
        entry = (cut / rate - origin_in_file) / speed  # In the song's own audio.
        if chart:
            _check_take(plan, take, now)
            held = _song_blocks(song, chart, take.pieces, 0.0, now.seconds, 0.0)[-1]
            needed = max(min(held.time(held.hold), now.seconds), 0.0)
            used = min(max(used, round(needed * rate)), length)
        if wanted.end is not None:
            used = min(max(round(wanted.end * rate), cut + 1), length)
            if chart and used / rate < held.time(held.last_played):
                plan.problems.append(f"{song.name}: it is cut off before its last note.")
                used = min(max(round(held.time(held.last_played) * rate) + 1, used), length)
        trimmed = (length - used) / rate

        run_on = tail > _QUIET_EDGE and head > _QUIET_EDGE and head - tail <= _HARD_STOP
        overlap = 0
        if wanted.overlap is not None:
            longest = plan.clips[-1].stop - plan.clips[-1].start if plan.clips else 0
            overlap = min(max(round(wanted.overlap * rate), 0), longest, used - cut)
        elif (
            before is not None
            and wanted.silence is None
            and previous.end is None
            and tail > _QUIET_EDGE
        ):
            shared = _shared_audio(before.ending, now.opening)
            overlap = round(shared * rate)

        last = plan.placed[-1].block if plan.placed else None
        # Songs that do not run into each other get at least some silence between them.
        front = lead_in.cut if now.lead_in.kind == "silence" and not cut else 0.0
        least = 0.0 if not i or run_on or overlap else max(GAP - still - front, 0.0)
        silence = least
        join = None
        leave = enter = None
        if chart:
            res = album.resolution
            if last is not None:
                chosen = adjustments.of(plan.placed[-1].song).leave
                leave = None if chosen is None else round(chosen * res)
                enter = None if wanted.enter is None else round(wanted.enter * res)
            absent = -(origin_in_file + song.delay * speed)
            if i == 0 and take.file and absent > 0 and wanted.silence is None:
                # The file has no lead-in, so the chart's own is put back as silence.
                join = Join(0, 0, 0, absent, 0, 0, 0, 0)
            laps = (overlap, 0) if overlap and wanted.overlap is None else (overlap,)
            for lap in laps:
                if join is not None and i == 0:
                    break
                at = end - lap
                block = _song_blocks(
                    song, chart, take.pieces, (at - cut) / rate, (at - cut + used) / rate, entry
                )[0]
                beat = 60 / last.tempo_at(last.last) if last else 0.5
                freedom = Freedom()
                if i and not run_on and not lap:
                    freedom = Freedom(-least, least + min(max(4 * beat, 1.0), _GAP_ROOM), True)
                choose = partial(
                    solve,
                    last,
                    block,
                    beats=wanted.beats,
                    leave=leave,
                    enter=enter,
                    prefer=wanted.tempo,
                )
                join = choose(freedom, silence=wanted.silence)
                poor = join is None or join.review
                if poor and wanted.silence is None and last is not None:
                    # Events reach the end of the audio, so silence makes room for them.
                    short = last.time(last.last) - block.time(block.first)
                    room = max(short, 0.0) + 2 * beat
                    # Songs that cannot run on are put as far apart as any others.
                    low = least if freedom.easy else max(GAP - still - front, 0.0)
                    more = Freedom(-low, low + room, True)
                    other = choose(more)
                    if other and (join is None or other.cost < join.cost):
                        join = other
                overlap = lap if join is not None or wanted.overlap is not None else 0
                if join is not None and not join.review:
                    break
            if join is None:
                plan.problems.append(
                    f"{song.name}: its first notes come before the last ones of the song before it."
                )
                join = Join(
                    last.last if last else 0, block.first, album.resolution, 0, 120, 1, 0, 0
                )
            silence = join.silence
        elif wanted.silence is not None:
            silence = wanted.silence

        at = end - overlap + round(silence * rate)
        if at < end and not overlap and plan.clips:  # Silence is taken from the end before.
            cut_back = min(end - at, plan.clips[-1].stop - plan.clips[-1].start)
            plan.clips[-1] = replace(plan.clips[-1], stop=plan.clips[-1].stop - cut_back)
        at = max(at, 0)
        if plan.clips and (silence > 0 and tail > _QUIET_EDGE or overlap):
            fade = overlap or round(0.01 * rate)
            if previous.fade_out is None:
                plan.clips[-1] = replace(plan.clips[-1], fade_out=fade)
            if not overlap and previous.fade_out is None and previous.end is None:
                notes.append("the song before ends suddenly, so it fades out over 0.01 s")
        fade_in = overlap or (round(0.005 * rate) if cut and now.lead_in.kind != "silence" else 0)
        if wanted.fade_in is not None:
            fade_in = max(round(wanted.fade_in * rate), 0)
        fade_out = 0 if wanted.end is None else round(0.01 * rate)  # No click where it is cut.
        if wanted.fade_out is not None:
            fade_out = max(round(wanted.fade_out * rate), 0)
        plan.clips.append(Clip(song.audio, at, cut, used, fade_in, fade_out))
        between = max(still + front + silence, 0.0)
        if i and not run_on and not overlap and between >= 0.05:
            notes.insert(0, f"{between:.1f} s of silence before it")
        origin = (at - cut) / rate
        if chart and not plan.placed:
            plan.origin = origin + origin_in_file

        tempos = None
        if chart and join:
            block, *rest = _song_blocks(
                song, chart, take.pieces, origin, (at - cut + used) / rate, entry
            )
            tempos = _tempos(last, block, join)
            notes = _join_notes(join) + notes
            for name, asked, given in (("leave", leave, join.leave), ("enter", enter, join.enter)):
                if asked is not None and asked != given:
                    verb = "stop" if name == "leave" else "start"
                    notes.append(f"the tempo could not {verb} where you chose")
            plan.placed.append(Placed(song, block, join))
            plan.row_of.append(len(plan.rows))
            review = _join_parts(plan, song, rest) or review
        else:
            plan.labels.append((at / rate, song.name))
            notes.append("no chart")
        if song.file is not None and take.file is None:
            notes.append(f"from {song.file.name}")
        if take.file is not None:
            notes.append(f"uses {take.file.name}")
            if take.found and len(take.found.pieces) > 1:
                notes.append(f"it was edited, so it is placed in {len(take.found.pieces)} parts")
            if speed != 1:
                notes.append(f"it runs at {speed:.4%} of the song's own speed")
        if overlap:
            same = "" if wanted.overlap is not None else " of the same audio"
            notes.append(f"overlaps the song before by {overlap / rate:.1f} s{same}")
        if wanted.end is not None:
            notes.append(f"ends {trimmed:.1f} s before its audio does")
        elif trimmed >= 0.05:
            notes.append(f"{trimmed:.1f} s of silence removed from its end")
        plan.rows.append(
            Row(
                song.name,
                song.key,
                at / rate,
                lead_in=now.lead_in if wanted.cut is None else lead_in,
                cut=lead_in.cut,
                silence=silence,
                join=join,
                tempos=tempos,
                notes=tuple(notes),
                review=review
                or bool(join and join.review)
                or bool(take.found and take.found.likeness < 0.5),
                likeness=take.found.likeness if take.found else None,
                missing=take.failed,
                audio=take.file,
                offset=origin_in_file if take.file and not take.failed else None,
                charted=chart is not None,
                optional=song.optional,
            )
        )
        end = at + used - cut
        still = max(now.silence - trimmed, 0.0)
        tail = now.tail if still < 0.05 else -100.0
        if wanted.end is not None and still < 0.05:
            stop = len(now.ending) - int(trimmed * LOOK)
            tail = sound.level(now.ending[max(stop - LOOK // 10, 0) : stop]) if stop > 0 else 0.0
        before, previous = now, wanted
    plan.total = end
    missing = _missing_tracks(album)
    if missing:
        numbers = ", ".join(map(str, missing))
        plan.warnings.append(
            f"No folder for track {numbers}, so the album goes without. "
            "Give the album's audio, or a file for it, to include it."
        )
    return plan


def _check_take(plan: _Plan, take: _Take, now: _Heard) -> None:
    """Report a file given for a song that does not have the audio of all its notes."""
    song, chart, file = take.song, take.song.chart, take.file
    if file is None or chart is None:
        return
    if take.failed:
        plan.problems.append(
            f"{song.name}: {file.name} does not sound like the song's own audio, so the chart "
            "could not be lined up with it. Choose another file, or set where the song starts."
        )
        return
    if take.found:
        _check_missing(plan, song, chart, take.found, file.name)
    times = [
        take.time(chart.tempo_map.tick_to_seconds(event.tick))
        for event in chart.played
        if event.kind == "N"
    ]
    early = sum(time < -0.0005 for time in times)
    late = sum(time > now.seconds + 0.05 for time in times)
    if early:
        plan.problems.append(f"{song.name}: {file.name} starts after its first {early} notes.")
    if late:
        plan.problems.append(f"{song.name}: {file.name} ends before its last {late} notes.")


def _join_parts(plan: _Plan, song: Song, blocks: Sequence[Block]) -> bool:
    """Join the later parts of a song whose audio was edited. Gives whether to review them."""
    review = False
    for block in blocks:
        last = plan.placed[-1].block
        last = replace(last, end=min(last.end, block.time(block.first)))
        plan.placed[-1] = replace(plan.placed[-1], block=last)
        join = solve(last, block, silence=0.0)
        if join is None:
            plan.problems.append(f"{song.name}: its notes overlap where its audio was edited.")
            break
        plan.placed.append(Placed(song, block, join, False))
        plan.row_of.append(len(plan.rows))
        review = review or join.review
    return review


def _missing_tracks(album: Album) -> list[int]:
    """Track numbers up to the last song's that no song has."""
    numbers = [song.number for song in album.songs if song.file is None]
    known = {number for number in numbers if number is not None}
    if None in numbers or len(known) < len(numbers) or not known:
        return []
    known |= {song.number for song in album.songs if song.number is not None}
    return [n for n in range(1, max(known) + 1) if n not in known]


def _use_album_audio(
    album: Album,
    heard: Sequence[_Heard],
    settings: Settings,
    adjustments: Adjustments,
    step: Progress,
    memory: Memory,
) -> _Plan:
    """Find the songs in the album's own audio, and join their charts to match it."""
    assert settings.album_audio is not None
    path = settings.album_audio
    plan = _Plan()
    try:
        plan.rate = sound.sample_rate(path)
        plan.total = round(sound.duration([path]) * plan.rate)
        step(0.32, "Reading the album's audio")
        key = ("album", _stamp(path))
        if key not in memory:  # Only one is kept, as it is large.
            for old in [k for k in memory if isinstance(k, tuple) and k[0] in ("album", "found")]:
                del memory[old]
            memory[key] = AlbumAudio(sound.look([path]))
        whole: AlbumAudio = memory[key]
    except (RuntimeError, OSError) as error:
        raise AlbumError(f"{path.name} could not be read: {error}") from error
    seconds = plan.total / plan.rate

    count = 0

    def one(index: int) -> None:
        nonlocal count
        count += 1

    songs = [
        (partial(sound.look, list(song.audio.values())), now.lead_in.cut)
        for song, now in zip(album.songs, heard, strict=True)
    ]
    keys = [
        ("found", _stamp(*song.audio.values()), now.lead_in.cut)
        for song, now in zip(album.songs, heard, strict=True)
    ]
    new = [i for i, key in enumerate(keys) if key not in memory]
    for at in range(0, len(new), 4):  # In small groups, so cancelling is quick.
        step(0.4 + 0.5 * at / len(new), "Finding songs in the album")
        group = new[at : at + 4]
        for i, place in zip(group, locate_all(whole, [songs[i] for i in group], one), strict=True):
            memory[keys[i]] = place
    found: list[Found | None] = [memory[key] for key in keys]

    # Where each song is heard in the album, to find what is between them.
    spans: list[tuple[int, float, float]] = []
    blocks: list[tuple[int, Block, bool]] = []
    for i, (song, now, place) in enumerate(zip(album.songs, heard, found, strict=True)):
        wanted = adjustments.of(song)
        sounding = now.seconds - now.silence
        cut = wanted.cut if wanted.cut is not None else now.lead_in.cut
        pieces: list[tuple[float, float, float, float]]  # Start, stop, origin, speed.
        if wanted.start is not None:
            pieces = [(0.0, now.seconds, wanted.start, 1.0)]
        elif place is None:
            plan.problems.append(
                f"{song.name} was not found in {path.name}. Set where it starts, or leave it out."
            )
            continue
        else:
            pieces = [(p.start, p.stop, p.origin, p.speed) for p in place.pieces]
            if song.chart:
                _check_missing(plan, song, song.chart, place)
        first, last = pieces[0], pieces[-1]
        begins = max(first[2] + cut * first[3], 0.0)
        ends = min(last[2] + sounding * last[3], seconds)
        spans.append((i, begins, ends))
        if song.chart:
            blocks += _blocks(plan, i, song, song.chart, pieces, cut, seconds)

    for (i, _, ends), (j, begins, _) in zip(spans, spans[1:], strict=False):
        if begins < ends - 5 and begins < spans[0][1] + seconds:
            a, b = album.songs[i].name, album.songs[j].name
            plan.problems.append(
                f"{b} was found before {a} ends. Check the order of the songs, "
                "or set where they start."
            )
    if plan.problems:
        starts = {i: begins for i, begins, _ in spans}
        plan.rows = [
            Row(
                song.name,
                song.key,
                starts.get(i, 0.0),
                missing=i not in starts,
                charted=song.chart is not None,
            )
            for i, song in enumerate(album.songs)
        ]
        return plan

    last_block: Block | None = None
    origins = {}
    for i, block, begins_song in blocks:
        song = album.songs[i]
        wanted = adjustments.of(song)
        if last_block is not None:  # A song's sustains end where the next one starts.
            last_block = replace(last_block, end=min(last_block.end, block.time(block.first)))
            plan.placed[-1] = replace(plan.placed[-1], block=last_block)
        leave = enter = None
        if last_block is not None and begins_song:
            chosen = adjustments.of(plan.placed[-1].song).leave
            leave = None if chosen is None else round(chosen * album.resolution)
            enter = None if wanted.enter is None else round(wanted.enter * album.resolution)
        join = solve(
            last_block,
            block,
            silence=0.0,
            beats=wanted.beats if begins_song else None,
            leave=leave,
            enter=enter,
            prefer=wanted.tempo if begins_song else None,
        )
        if join is None:
            plan.problems.append(
                f"{song.name}: its first notes come before the last ones of the song before it."
            )
            continue
        notes = _join_notes(join)
        place = found[i]
        if begins_song:
            if place and len(place.pieces) > 1 and wanted.start is None:
                notes.append(f"its audio was edited, so it is placed in {len(place.pieces)} parts")
            if place and block.speed != 1:
                notes.append(f"runs at {block.speed:.4%} of its own speed in the album")
            likeness = place.likeness if place and wanted.start is None else None
            plan.rows.append(
                Row(
                    song.name,
                    song.key,
                    next(b for k, b, _ in spans if k == i),
                    lead_in=heard[i].lead_in,
                    join=join,
                    tempos=_tempos(last_block, block, join),
                    likeness=likeness,
                    notes=tuple(notes),
                    review=join.review or bool(likeness is not None and likeness < 0.5),
                )
            )
            origins[i] = block.origin
        elif join.review:
            plan.rows[-1] = replace(
                plan.rows[-1],
                review=True,
                notes=(*plan.rows[-1].notes, "the join at the edit needs a large tempo change"),
            )
        plan.placed.append(Placed(song, block, join, begins_song))
        plan.row_of.append(len(plan.rows) - 1)
        last_block = block
    for i, begins, _ in spans:
        if album.songs[i].chart is None:
            plan.rows.append(
                Row(
                    album.songs[i].name,
                    album.songs[i].key,
                    begins,
                    notes=("no chart",),
                    charted=False,
                )
            )
            plan.labels.append((begins, album.songs[i].name))
    if origins:
        plan.origin = next(iter(origins.values()))
    _name_gaps(plan, album, spans, seconds, adjustments, whole)
    order = sorted(range(len(plan.rows)), key=lambda k: plan.rows[k].start)
    plan.rows = [plan.rows[k] for k in order]
    plan.row_of = [order.index(k) for k in plan.row_of]
    return plan


def _check_missing(
    plan: _Plan, song: Song, chart: Chart, place: Found, where: str = "the album"
) -> None:
    """Report notes whose audio is not in the audio given."""
    for start, stop in place.missing:
        lost = sum(
            event.kind == "N"
            and start < chart.tempo_map.tick_to_seconds(event.tick) + song.delay < stop
            for event in chart.played
        )
        if lost:
            plan.problems.append(
                f"{song.name}: {lost} notes from {clock(start)} to {clock(stop)} have no "
                f"matching audio in {where}."
            )


def _blocks(
    plan: _Plan,
    index: int,
    song: Song,
    chart: Chart,
    pieces: Sequence[tuple[float, float, float, float]],
    cut: float,
    seconds: float,
) -> list[tuple[int, Block, bool]]:
    """A song's blocks: one, or more if its audio was edited."""
    found: list[tuple[int, Block, bool]] = []
    for block in _song_blocks(song, chart, pieces, 0.0, seconds, cut):
        if block.time(block.first) < -0.0005 or block.time(block.last) > seconds + 0.05:
            plan.problems.append(f"{song.name}: some of its notes are outside the album's audio.")
        found.append((index, block, not found))
    return found


def _name_gaps(
    plan: _Plan,
    album: Album,
    spans: Sequence[tuple[int, float, float]],
    seconds: float,
    adjustments: Adjustments,
    whole: AlbumAudio,
) -> None:
    """Give stretches of the album without a chart their own rows, and tracks a section.

    A stretch where a track number is missing is that track. Any other may only be the
    long end of a song, so it is left out until a person includes it.
    """
    missing = _missing_tracks(album)
    edges = [(None, 0.0, 0.0), *spans, (None, seconds, seconds)]
    for k, ((a, since, ends), (b, begins, _)) in enumerate(zip(edges, edges[1:], strict=False)):
        low = (album.songs[a].number or 0) if a is not None else 0
        high = (album.songs[b].number or 0) if b is not None else 0
        between = [n for n in missing if low < n < high]
        if begins - ends < (_MISSING if between else _UNCHARTED):
            if between:
                plan.warnings.append(
                    f"Track {between[0]} is missing, but no audio was found for it."
                )
            continue
        # It starts where the album is first heard after a pause soon after the last song.
        part = whole.audio[int(ends * LOOK) : int(min(ends + 6, begins) * LOOK)]
        sounding = np.flatnonzero(sound.peaks(part) > -60)
        sounding = sounding[sounding >= 10]  # Before that, the song may still die away.
        start = ends + (float(sounding[0]) / 100 if len(sounding) and sounding[0] > 10 else 0.0)
        if between:
            starts = _split(whole, start, begins, len(between))
            tracks: list[tuple[str, int | None, float]] = [
                (f"Track {n}", n, at) for n, at in zip(between, starts, strict=True)
            ]
        else:
            tracks = [(f"After {album.songs[a].key}" if a is not None else "Start", None, start)]
        for key, track, found in tracks:
            wanted = adjustments.songs.get(key, Adjustment())
            old = adjustments.tracks.get(track) if track is not None else None
            name = wanted.name or old or (key if track is not None else "Untitled")
            notes = ["no chart"]
            review = False
            if wanted.start is not None:
                # Set by hand, but not past the songs beside it.
                found = min(max(wanted.start, since if k else 0.0), max(begins - 0.01, 0.0))
            elif len(tracks) > 1 and track != between[0]:
                notes.append("where it starts is a guess")
                review = True
            row = Row(
                name,
                key,
                found,
                track=track,
                notes=tuple(notes),
                review=review,
                charted=False,
                optional=track is None,
            )
            if row.optional if wanted.skip is None else wanted.skip:
                long = f"{begins - found:.0f} s from {clock(found)}"
                plan.left_out.append(replace(row, notes=(long, "no chart"), review=False))
                if wanted.skip is None:
                    where = f"before {album.songs[b].name}" if b is not None else "at the end"
                    plan.warnings.append(
                        f"{begins - ends:.0f} s of the album {where}, from {clock(ends)}, has "
                        "no chart. If it is a track of its own, include it."
                    )
                continue
            plan.labels.append((found, name))
            plan.rows.append(row)
            if track is not None and name == key:
                plan.warnings.append(
                    f"{name} has no folder, so it was named by its number. You can name it."
                )


def _split(whole: AlbumAudio, start: float, stop: float, count: int) -> list[float]:
    """Where each of some tracks in a row starts: after the longest pauses between them."""
    if count == 1:
        return [start]
    quiet = sound.peaks(whole.audio[int(start * LOOK) : int(stop * LOOK)]) < -50
    edges = np.flatnonzero(np.diff(np.concatenate([[False], quiet, [False]]).astype(np.int8)))
    pauses = [(end - begin, end / 100) for begin, end in edges.reshape(-1, 2).tolist()]
    chosen: list[float] = []
    for length, at in sorted(pauses, reverse=True):
        near = [0.0, stop - start, *chosen]
        if len(chosen) < count - 1 and length >= 20 and all(abs(at - t) > 2 for t in near):
            chosen.append(at)
    if len(chosen) < count - 1:  # They run into each other, so any place is as good.
        return [start + (stop - start) * i / count for i in range(count)]
    return [start, *(start + at for at in sorted(chosen))]


def clock(seconds: float) -> str:
    """A time as minutes and seconds.

    >>> clock(206.125)
    '3:26.1'
    """
    tenths = round(seconds * 10)
    return f"{tenths // 600}:{tenths % 600 // 10:02}.{tenths % 10}"


def _missing_difficulties(songs: Sequence[Song]) -> list[str]:
    """Tracks that some songs have and others lack."""
    charted = [song for song in songs if song.chart]
    found: dict[str, list[str]] = {}
    for song in charted:
        assert song.chart is not None
        for name, events in song.chart.sections.items():
            if name not in ("SyncTrack", "Events") and any(e.kind == "N" for e in events):
                found.setdefault(name, []).append(song.key)
    lacking: dict[tuple[str, ...], list[str]] = {}
    for name, having in found.items():
        without = tuple(song.name for song in charted if song.key not in having)
        if without:
            lacking.setdefault(without, []).append(name)
    warnings = []
    for without, tracks in lacking.items():
        who = ", ".join(without) if len(without) <= 3 else f"{len(without)} songs"
        warnings.append(f"No notes for {', '.join(map(_track_name, tracks))} in: {who}.")
    return warnings


_INSTRUMENTS: Final = {
    "Single": "Guitar",
    "DoubleGuitar": "Co-op Guitar",
    "DoubleBass": "Bass",
    "DoubleRhythm": "Rhythm",
    "Keyboard": "Keys",
}


def _track_name(section: str) -> str:
    """A chart section's name for people.

    >>> _track_name("HardDoubleBass")
    'Hard Bass'
    """
    match = re.fullmatch(r"(Easy|Medium|Hard|Expert)(.+)", section)
    if not match:
        return section
    return f"{match[1]} {_INSTRUMENTS.get(match[2], match[2])}"


def _finish(album: Album, settings: Settings, plan: _Plan, adjustments: Adjustments) -> Analysis:
    """Build the chart, and gather everything a person should know."""
    plan.rows = [
        replace(row, review=False, approved=True)
        if adjustments.songs.get(row.key, Adjustment()).approved
        else row
        for row in plan.rows
    ]
    warnings = album.warnings + plan.warnings + _missing_difficulties(album.songs)
    charted = [song for song in album.songs if song.chart]
    for key in ("hopo_frequency", "eighthnote_hopo", "five_lane_drums"):
        values = {song.metadata.raw.get(key, "") for song in charted}
        if len(values) > 1:
            warnings.append(f"Songs differ in {key}, but an album can only have one value.")
    merged = None
    if not plan.problems:
        merged = merge(plan.placed, album.resolution, plan.labels)
        for owned, found in ((True, warnings), (False, plan.problems)):
            times = [clock(time) for time, own in merged.incomplete if own == owned]
            if times:
                found.append(
                    f"The measures before {', '.join(times)} are shorter than their time "
                    "signature, so Moonscraper cannot save the chart. "
                    + ("The song's own chart has this." if owned else "Change the beats there.")
                )
        for i, (count, most) in enumerate(merged.clipped):
            row = plan.row_of[i]
            notes = plan.rows[row].notes
            if count:
                notes = (*notes, f"{count} long notes cut short by up to {most:.2f} s at its end")
            plan.rows[row] = replace(
                plan.rows[row],
                notes=notes,
                error=max(plan.rows[row].error, merged.errors[i], key=abs),
            )
    # An album made before is offered for replacing. One made by hand never is.
    number = album.made[0] if album.made else max([*album.numbers, len(album.songs)]) + 1
    seconds = plan.total / plan.rate
    defaults = details(album.songs, seconds, number, plan.origin)
    values_ = with_changes(defaults, adjustments.ini)
    if values_.get("delay", "0").strip("-+0.") != "":
        warnings.append(
            "The song.ini has a delay, which moves the whole chart away from its audio."
        )
    # Named by the defaults, as that is how it is told from the album's songs next time.
    name = album.made[1] if album.made else safe_name(f"{number:02}. {defaults['name']}")
    return Analysis(
        album,
        settings,
        tuple(plan.rows),
        tuple(plan.problems),
        tuple(warnings),
        merged,
        tuple(plan.clips),
        plan.rate,
        plan.total,
        values_,
        album.folder / name,
        tuple(plan.placed),
        tuple(plan.row_of),
        defaults,
        tuple(plan.left_out),
    )


def safe_name(name: str) -> str:
    """A name that Windows allows for a folder.

    >>> safe_name('What? "Now"/Then.')
    'What Now_Then'
    """
    name = re.sub(r'[?"<>*]', "", name)
    return re.sub(r"[\\/:|\x00-\x1f]", "_", name).strip().rstrip(". ") or "Album"


# --- Building


def build(
    analysis: Analysis,
    output: Path | None = None,
    *,
    replace_existing: bool = False,
    remember: bool = True,
    progress: Progress = lambda share, text: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Path:
    """Write a planned album.

    Everything is made in a temporary folder beside the output, and moved into
    place once it is complete, so stopping early leaves nothing behind.

    Args:
        analysis: The plan.
        output: Folder to make. The plan's suggestion by default.
        replace_existing: Replace the output's chart, details, images and audio if
            it exists. Ask the person first.
        remember: Keep the output's name in the album's folder, so it is suggested again.
        progress: Called with the share done and what is happening.
        cancelled: Checked often. When it gives ``True``, the work stops.

    Returns:
        The folder made.

    Raises:
        AlbumError: If the plan has problems, or the output cannot be written.
        FileExistsError: If the output exists and may not be replaced.
        Cancelled: If it was cancelled.
    """
    if analysis.merged is None:
        raise AlbumError("The album cannot be built:\n" + "\n".join(analysis.problems))
    output = output or analysis.output
    if any(output == song.folder for song in analysis.album.songs):
        raise AlbumError("The output is one of the album's own songs.")
    if output == analysis.album.folder:
        raise AlbumError("The output cannot be the album's own folder.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())) and not replace_existing:
        raise FileExistsError(f"{output} already exists.")
    source = analysis.settings.album_audio
    sources = [] if source is None else [source]
    sources += [path for clip in analysis.clips for path in clip.audio.values()]
    if any(path.resolve().is_relative_to(output.resolve()) for path in sources):
        raise AlbumError("Audio it is made from is inside the output folder and would be replaced.")

    def check() -> None:
        if cancelled():
            raise Cancelled

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=".albuminator-", dir=output.parent))
    except OSError as error:
        raise AlbumError(f"{output} cannot be written: {error}") from error
    try:
        progress(0.0, "Writing audio")
        audio_name = _write_audio(analysis, work, progress, check)
        progress(0.97, "Writing the chart")
        chart = chart_text(analysis.merged.chart, analysis.values, audio_name)
        (work / "notes.chart").write_bytes(chart.encode("utf-8-sig"))
        (work / "song.ini").write_bytes(ini_text(analysis.values).encode("utf-8"))
        first = next(song for song in analysis.album.songs if song.chart)
        for path in sorted(first.folder.iterdir()):
            if path.stem.lower() in ("album", "background", "highway") and path.is_file():
                if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    shutil.copyfile(path, work / path.name)
        check()
        _move_in(work, output)
        if remember and output.parent == analysis.album.folder:
            _save_name(analysis.album.folder, output.name)
    except (RuntimeError, OSError) as error:
        raise AlbumError(f"The album could not be written: {error}") from error
    finally:
        shutil.rmtree(work, ignore_errors=True)
    progress(1.0, "Done")
    return output


def _write_audio(
    analysis: Analysis, work: Path, progress: Progress, check: Callable[[], None]
) -> str:
    """Write the album's audio, and give the main file's name."""
    settings = analysis.settings
    extension = sound.EXTENSIONS[settings.codec]

    def report(done: float) -> None:
        check()
        progress(min(done, 1.0) * 0.96, "Writing audio")

    if settings.album_audio is not None:
        codec = sound.codec_of(settings.album_audio)
        if codec in ("opus", "vorbis"):  # Kept exactly as it is.
            name = f"song{'.opus' if codec == 'opus' else '.ogg'}"
            shutil.copyfile(settings.album_audio, work / name)
            return name
        rate = sound.OPUS_RATE if settings.codec == "opus" else analysis.rate
        frames = analysis.seconds * rate
        sound.write(
            work / f"song{extension}",
            sound.blocks(settings.album_audio, rate),
            rate,
            settings.codec,
            settings.bitrate,
            lambda done: report(done / frames),
        )
        return f"song{extension}"
    stems = list(dict.fromkeys(stem for clip in analysis.clips for stem in clip.audio))
    for index, stem in enumerate(stems):
        start = index / len(stems)
        sound.write(
            work / f"{stem}{extension}",
            sound.joined(analysis.clips, stem, analysis.rate, analysis.total),
            analysis.rate,
            settings.codec,
            settings.bitrate,
            lambda done, start=start: report(start + done / analysis.total / len(stems)),  # type: ignore[misc]
        )
    return f"{'song' if 'song' in stems else stems[0]}{extension}"


_REPLACED: Final = re.compile(
    r"(notes\.(chart|mid)|song\.ini|(album|background|highway)\.(png|jpe?g)"
    rf"|({'|'.join(sound_stem for sound_stem in ('song', 'guitar', 'bass', 'rhythm', 'keys'))}"
    r"|vocals(_\d)?|drums(_\d)?|crowd)\.(opus|ogg|mp3|flac|wav))",
    re.IGNORECASE,
)


def _move_in(work: Path, output: Path) -> None:
    """Put the finished files in place. Only files of a song are replaced."""
    if not output.exists():
        os.replace(work, output)
        return
    made = {path.name.lower() for path in work.iterdir()}
    for path in work.iterdir():
        os.replace(path, output / path.name)
    for path in list(output.iterdir()):
        if path.is_file() and path.name.lower() not in made and _REPLACED.fullmatch(path.name):
            path.unlink()  # An old song.ogg beside a new song.opus would also be played.


# --- Listening


def span(analysis: Analysis, row: int, around: float = 6.0) -> tuple[float, float]:
    """Album times to show or play for the join before a row, some seconds around it."""
    start = analysis.rows[row].start
    low = high = start
    if analysis.clips and row:
        end = analysis.clips[row - 1].end / analysis.rate
        low, high = min(start, end), max(start, end)
    for i, placed in enumerate(analysis.placed):  # Its notes, unless they are far away.
        if analysis.row_of[i] == row and placed.begins:
            high = max(high, min(placed.block.time(placed.block.first), start + 15))
            if i:
                before = analysis.placed[i - 1].block
                low = min(low, max(before.time(before.last_played), start - 15))
            break
    return max(low - around, 0.0), min(high + around, analysis.seconds)


def preview(
    analysis: Analysis, row: int, path: Path, around: float = 6.0, *, clicks: bool = True
) -> Path:
    """Write a short WAV of the join before a row, with a metronome on the chart's beats.

    It covers the times that ``span`` gives.

    Args:
        analysis: The plan.
        row: Index of the row.
        path: File to write.
        around: Seconds before and after the join.
        clicks: Whether to add the metronome. There is none while the album has problems.
    """
    import soundfile

    rate = analysis.rate
    first, last = span(analysis, row, around)
    start, stop = round(first * rate), min(round(last * rate), analysis.total)
    clips: Sequence[Clip] = analysis.clips
    if analysis.settings.album_audio is not None:
        clips = [Clip({"song": analysis.settings.album_audio}, 0, 0, analysis.total)]
    audio = sound.excerpt(clips, rate, start, stop) * 0.6
    if analysis.merged is not None and clicks:
        _add_clicks(audio, analysis.merged.chart, rate, start, stop)
    soundfile.write(str(path), np.clip(audio, -1, 1), rate, subtype="PCM_16")
    return path


def _add_clicks(audio: Samples, chart: Chart, rate: int, start: int, stop: int) -> None:
    tick = -(-chart.tempo_map.seconds_to_tick(start / rate) // chart.resolution) * chart.resolution
    bars = barlines(chart, tick, chart.tempo_map.seconds_to_tick(stop / rate))
    length = round(0.03 * rate)
    fade = np.exp(-np.arange(length) / (0.006 * rate))
    while (at := round(chart.tempo_map.tick_to_seconds(tick) * rate) - start) < len(audio):
        if at >= 0:
            pitch = 1760 if tick in bars else 880
            click = 0.35 * fade * np.sin(2 * np.pi * pitch * np.arange(length) / rate)
            part = audio[at : at + length]
            part += click[: len(part), None].astype(np.float32)
        tick += chart.resolution


def barlines(chart: Chart, start: int, stop: int) -> set[int]:
    """Ticks where bars start, from one tick to another."""
    from albuminator.seams import ticks_per_bar

    found = set()
    signatures = [*chart.signatures, (stop + 1, "4")]
    for (tick, value), (following, _) in zip(signatures, signatures[1:], strict=False):
        bar = ticks_per_bar(value, chart.resolution)
        first = max(-(-(start - tick) // bar), 0)
        at = tick + first * bar
        while at < min(following, stop + 1):
            found.add(int(at))
            at += bar
    return found
