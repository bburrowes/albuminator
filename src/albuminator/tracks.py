"""Matching a folder of audio files to an album's songs, by name and track number."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import soundfile
from chartography.model import Metadata

from albuminator.songs import AUDIO_TYPES, Song, is_full_album


def _words(text: str) -> str:
    """A name's words, without case, accents or punctuation.

    >>> _words("Give 'Em Hell, Kid"), _words("Señor & Co.")
    ('give em hell kid', 'senor and co')
    """
    text = re.sub(r"['\u2018\u2019`]", "", text.replace("&", " and "))
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", text.casefold().replace("_", " ")))


def _number(stem: str) -> int | None:
    """The track number in a file's name.

    >>> _number("03 - Goliath"), _number("1-07 Agadez"), _number("Artist - 05 - Song")
    (3, 7, 5)
    >>> _number("Goliath") is None
    True
    """
    match = re.match(r"(?:\d-)?(\d{1,2})(?!\d)", stem) or re.search(
        r"[\s\-_](\d{1,2})[\s\-_.]", stem
    )
    return int(match[1]) if match else None


def _tags(path: Path) -> tuple[str, int | None]:
    """A file's own title and track number, where it has them."""
    try:
        with soundfile.SoundFile(str(path)) as file:
            number = re.match(r"\d+", file.tracknumber or "")
            return file.title or "", int(number[0]) if number else None
    except (soundfile.SoundFileError, OSError):  # Reported when it is used.
        return "", None


def _about(path: Path) -> tuple[str, int | None, str]:
    """A file's own title, its track number, and its name without that number."""
    title, tagged = _tags(path)
    bare = re.sub(r"^(?:\d-)?\d{1,2}(?!\d)[\s.\-_)]*", "", path.stem)
    return title, tagged or _number(path.stem), bare


def with_files(songs: Sequence[Song], files: Sequence[Path]) -> list[Song]:
    """An album's songs, and files that none of them has as songs without a chart.

    Each goes where its track number says, or last if that cannot be known. One with the
    number of another song, or that seems to be the whole album, is left out unless a
    person includes it.
    """
    numbers = [song.number for song in songs]
    ordered = None not in numbers and len(set(numbers)) == len(numbers)
    found = list(songs)
    for path in files:
        title, number, bare = _about(path)
        name = title.strip() or bare.strip() or path.stem
        optional = number in numbers and number is not None or is_full_album(path.stem)
        song = Song(path.parent, name, number, Metadata(), None, {"song": path}, path, optional)
        at = len(found)
        if ordered and number is not None:
            later = (i for i, other in enumerate(found) if (other.number or 0) > number)
            at = next(later, at)
        found.insert(at, song)
    return found


def match_songs(songs: Sequence[Song], folder: Path) -> tuple[dict[str, Path], list[Path]]:
    """Find each song's file in a folder. Names count for more than track numbers.

    Returns:
        Each file by its song's folder name, and the files that no song has.
    """
    files = sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in AUDIO_TYPES
    )
    pairs: list[tuple[float, int, int]] = []
    for f, path in enumerate(files):
        title, number, bare = _about(path)
        names = [name for name in map(_words, (title, bare, path.stem)) if name]
        for s, song in enumerate(songs):
            score = 0.5 if number is not None and number == song.number else 0.0
            wanted = {_words(song.name), _words(re.sub(r"[(\[].*?[)\]]", "", song.name))} - {""}
            if wanted & set(names):
                score += 3
            elif found := [w for w in wanted for name in names if f" {w} " in f" {name} "]:
                score += 1 + min(max(map(len, found)) / 100, 0.9)
            if score:
                pairs.append((-score, f, s))
    matched: dict[str, Path] = {}
    used: set[int] = set()
    for _, f, s in sorted(pairs):
        if f not in used and songs[s].key not in matched:
            used.add(f)
            matched[songs[s].key] = files[f]
    return matched, [path for f, path in enumerate(files) if f not in used]
