"""Small charts and audio to build albums from."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
import soundfile

RATE = 44100


def music(seconds: float, seed: int, rate: int = RATE) -> np.ndarray:
    """Audio that is like no other seed's: noise whose loudness and colour keep changing."""
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    noise = np.convolve(rng.normal(size=n), np.hanning(24) / 12, mode="same")
    swell = np.interp(
        np.arange(n),
        np.arange(0, n + rate, rate // 4),
        rng.uniform(0.4, 1.0, n // (rate // 4) + 5)[: len(range(0, n + rate, rate // 4))],
    )
    return (0.25 * noise * swell).astype(np.float32)


def silence(seconds: float, rate: int = RATE) -> np.ndarray:
    return np.zeros(int(seconds * rate), np.float32)


def clicks(bpm: float, count: int, rate: int = RATE) -> np.ndarray:
    """A count-in of ``count`` beats."""
    beat = 60 / bpm
    out = np.zeros(round(count * beat * rate), np.float32)
    n = int(0.03 * rate)
    sound = 0.6 * np.sin(2 * np.pi * 1500 * np.arange(n) / rate) * np.exp(-np.arange(n) / 250)
    for i in range(count):
        at = round(i * beat * rate)
        out[at : at + n] += sound.astype(np.float32)
    return out


SongMaker = Callable[..., Path]


@pytest.fixture
def album(tmp_path: Path) -> Path:
    folder = tmp_path / "Artist - Album"
    folder.mkdir()
    return folder


@pytest.fixture
def make_song(album: Path) -> SongMaker:
    """Make a song folder in the album."""

    def make(
        number: int,
        audio: np.ndarray | dict[str, np.ndarray],
        *,
        bpm: float = 120,
        beats: Sequence[float] = (4, 5, 6, 7),
        sync: Sequence[str] = (),
        events: Sequence[str] = (),
        notes: Sequence[str] = (),
        resolution: int = 192,
        name: str | None = None,
        ini: str = "",
        rate: int = RATE,
        folder: str | None = None,
    ) -> Path:
        name = name or f"Song {number}"
        path = album / (folder or f"{number:02}. {name}")
        path.mkdir()
        stems = audio if isinstance(audio, dict) else {"song": audio}
        for stem, samples in stems.items():
            soundfile.write(str(path / f"{stem}.wav"), samples, rate, subtype="FLOAT")
        lines = ["[Song]", "{", f"  Resolution = {resolution}", "}", "[SyncTrack]", "{"]
        lines += [f"  {line}" for line in (*sync, "0 = TS 4", f"0 = B {round(bpm * 1000)}")]
        lines += ["}", "[Events]", "{", *(f"  {line}" for line in events), "}"]
        lines += ["[ExpertSingle]", "{", *(f"  {round(b * resolution)} = N 0 0" for b in beats)]
        lines += [*(f"  {line}" for line in notes), "}"]
        (path / "notes.chart").write_text("\n".join(lines), encoding="utf-8")
        (path / "song.ini").write_text(
            f"[song]\nname = {name}\nartist = Artist\nalbum = Album\ncharter = C{number}\n"
            f"album_track = {number}\n{ini}\n",
            encoding="utf-8",
        )
        return path

    return make
