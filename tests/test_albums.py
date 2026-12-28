"""Whole albums: planned, built, read back, and measured against their songs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile
from conftest import RATE, SongMaker, clicks, music, silence

from albuminator import project, songs, transition
from albuminator.cli import main
from albuminator.project import (
    Adjustment,
    Adjustments,
    Analysis,
    Cancelled,
    Settings,
    analyze,
    build,
)
from albuminator.songs import AlbumError, Chart, read_chart_events


def written(folder: Path, resolution: int = 192) -> Chart:
    return read_chart_events(folder / "notes.chart", resolution)


def notes(chart: Chart, track: str = "ExpertSingle") -> list[float]:
    """Seconds of every note."""
    return [chart.tempo_map.tick_to_seconds(e.tick) for e in chart.sections[track] if e.kind == "N"]


def heard_at(whole: np.ndarray, rate: int, part: np.ndarray, near: float) -> float:
    """Where a part of a song is in the album's audio, in seconds."""
    times = np.arange(0, len(part) / RATE - 1 / rate, 1 / rate)
    part = np.interp(times, np.arange(len(part)) / RATE, part)
    start = max(int((near - 0.1) * rate), 0)
    window = whole[start : start + len(part) + int(0.2 * rate)]
    n = 1 << int(np.ceil(np.log2(len(window) + len(part))))
    match = np.fft.irfft(np.fft.rfft(window, n) * np.conj(np.fft.rfft(part, n)), n)
    return (start + int(match[: int(0.2 * rate)].argmax())) / rate


def mono(path: Path) -> tuple[np.ndarray, int]:
    audio, rate = soundfile.read(str(path), always_2d=True)
    return audio.mean(axis=1), rate


def check_sync(
    folder: Path, parts: list[tuple[np.ndarray, float, list[float]]], resolution: int = 192
) -> Chart:
    """Check that each song's notes come at the right moment of its own audio.

    ``parts`` has each song's audio, a time in it to listen for, and its note times.
    """
    chart = written(folder, resolution)
    audio, rate = mono(next(folder.glob("song.o*")))
    found = notes(chart)
    assert len(found) == sum(len(times) for *_, times in parts)
    for own, listen, times in parts:
        mine, found = found[: len(times)], found[len(times) :]
        origin = mine[0] - times[0]
        assert np.allclose(np.array(mine) - origin, times, atol=1e-4)
        piece = own[int(listen * RATE) : int((listen + 1.5) * RATE)]
        at = heard_at(audio, rate, piece, origin + listen)
        assert at == pytest.approx(origin + listen, abs=0.001)
    return chart


BEATS = [2.0, 2.5, 3.0, 3.5]  # Seconds of beats 4 to 7 at 120 BPM.


# --- Joining


def test_first_lead_in_is_kept_and_others_are_cut(album: Path, make_song: SongMaker) -> None:
    a = np.concatenate([silence(2), music(6, 1)])
    b = np.concatenate([clicks(120, 4), music(6, 2)])
    c = np.concatenate([silence(2), music(6, 3)])
    for number, audio in enumerate((a, b, c), start=1):
        make_song(number, audio)
    analysis = analyze(album)
    assert [row.lead_in.kind for row in analysis.rows if row.lead_in] == [
        "silence", "clicks", "silence"]  # fmt: skip
    assert analysis.rows[0].cut == 0
    assert analysis.rows[1].cut == pytest.approx(2, abs=0.06)
    assert analysis.rows[2].cut == pytest.approx(2, abs=0.02)
    assert analysis.seconds == pytest.approx(20, abs=0.6)
    check_sync(build(analysis), [(a, 3, BEATS), (b, 3, BEATS), (c, 3, BEATS)])


def test_lead_ins_can_be_kept(album: Path, make_song: SongMaker) -> None:
    for number in (1, 2):
        make_song(number, np.concatenate([silence(2), music(6, number)]))
    analysis = analyze(album, Settings(keep_lead_ins=True))
    assert analysis.rows[1].cut == 0
    # With a second between them, and up to another for whole measures.
    assert 16.9 <= analysis.seconds <= 18.1


def test_unclear_start_is_not_cut_and_is_reviewed(album: Path, make_song: SongMaker) -> None:
    make_song(1, music(6, 1), beats=(0, 1))
    make_song(2, music(8, 2), beats=(8, 9))
    row = analyze(album).rows[1]
    assert (row.cut, row.review) == (0, True)


def test_long_silence_between_songs_is_shortened(album: Path, make_song: SongMaker) -> None:
    a = np.concatenate([music(5, 1), silence(5)])
    b = music(5, 2)
    make_song(1, a)
    make_song(2, b, beats=(0, 1, 2))
    analysis = analyze(album)
    assert analysis.rows[1].start == pytest.approx(6, abs=0.6)
    check_sync(build(analysis), [(a, 1, BEATS), (b, 1, [0, 0.5, 1])])


def test_songs_that_run_on_get_no_silence(album: Path, make_song: SongMaker) -> None:
    whole = music(12, 5)
    a, b = whole[: int(6.13 * RATE)], whole[int(6.13 * RATE) :]
    make_song(1, a, bpm=131, beats=range(12))
    make_song(2, b, bpm=97, beats=range(8))
    analysis = analyze(album)
    assert analysis.rows[1].silence == 0
    made = build(analysis)
    audio, rate = mono(made / "song.opus")
    assert len(audio) / rate == pytest.approx(12, abs=0.01)
    check_sync(
        made, [(a, 1, [i * 60 / 131 for i in range(12)]), (b, 1, [i * 60 / 97 for i in range(8)])]
    )


def test_shared_fade_is_heard_once(album: Path, make_song: SongMaker) -> None:
    whole = music(16, 6)
    a, b = whole[: 9 * RATE], whole[7 * RATE :]
    make_song(1, a, beats=range(0, 12))
    make_song(2, b, beats=range(6, 12))
    analysis = analyze(album)
    assert any("overlaps" in note for note in analysis.rows[1].notes)
    assert analysis.rows[1].start == pytest.approx(7, abs=0.001)
    made = build(analysis)
    audio, rate = mono(made / "song.opus")
    assert len(audio) / rate == pytest.approx(16, abs=0.01)


def test_nearly_every_join_is_clean(album: Path, make_song: SongMaker) -> None:
    rng = np.random.default_rng(7)
    parts = []
    for number in range(1, 9):
        bpm = float(rng.uniform(80, 190))
        audio = np.concatenate([music(5 + float(rng.uniform(0, 1)), number), silence(0.5)])
        beats = range(1, 7)
        make_song(number, audio, bpm=bpm, beats=beats)
        parts.append((audio, 1.0, [i * 60 / bpm for i in beats]))
    analysis = analyze(album)
    assert not any(row.review for row in analysis.rows)
    assert all(row.join is not None and row.join.change <= 0.08 for row in analysis.rows)
    chart = check_sync(build(analysis), parts)
    # Only plain bars are added.
    assert all(len(value.split()) == 1 for _, value in chart.signatures)


def test_join_without_room(album: Path, make_song: SongMaker) -> None:
    # The first song's last note is 0.16 s before the next one's first.
    a, b = music(5.03, 1), music(5, 2)
    make_song(1, a, beats=(4, 1870 / 192))
    make_song(2, b, beats=(0, 1))
    kept = analyze(album, adjustments=Adjustments({"02. Song 2": Adjustment(silence=0.0)}))
    assert kept.rows[1].review  # Nothing fits well, so it says so.
    helped = analyze(album)  # A little silence makes it fit.
    assert not helped.rows[1].review
    assert 1.0 <= helped.rows[1].silence < 2.5
    check_sync(build(helped), [(a, 1, [2, 1870 / 384]), (b, 1, [0, 0.5])])


def bar_starts(chart: Chart, until: int) -> set[int]:
    """Every tick up to one where a measure starts."""
    found = set()
    ends = [*(tick for tick, _ in chart.signatures[1:]), until + 1]
    for (start, value), end in zip(chart.signatures, ends, strict=True):
        found |= set(range(start, end, int(value.split()[0]) * chart.resolution))
    return found


@pytest.mark.parametrize("last", [16, 17, 18, 19])  # On each beat of a measure.
@pytest.mark.parametrize("lead_in", [0.0, 2.0])
@pytest.mark.parametrize("tempos", [(234, 113), (90, 200)])
def test_tempo_changes_at_the_start_of_a_measure(
    album: Path, make_song: SongMaker, last: int, lead_in: float, tempos: tuple[int, int]
) -> None:
    first, second = tempos
    a = music((last + 5) * 60 / first, 1)
    b = np.concatenate([silence(lead_in), music(12, 2)])
    make_song(1, a, bpm=first, beats=range(4, last + 1))
    make_song(2, b, bpm=second, beats=range(4, 12))
    analysis = analyze(album)
    assert analysis.merged is not None
    chart = analysis.merged.chart
    starts = bar_starts(chart, chart.played[-1].tick)
    for (_, old), (tick, new) in zip(chart.tempos, chart.tempos[1:], strict=False):
        if max(old / new, new / old) > 1.03:
            assert tick in starts
    # The second song's own measures are where they were.
    assert chart.sections["ExpertSingle"][last - 3].tick in starts
    assert all(len(value.split()) == 1 for _, value in chart.signatures)
    join = analysis.rows[1].join
    assert join is not None and not join.review


def test_lyrics_at_the_very_end_do_not_force_a_bad_join(album: Path, make_song: SongMaker) -> None:
    make_song(1, music(5, 1), beats=(4, 7), events=['1918 = E "phrase_end"'])
    make_song(2, np.concatenate([silence(2), music(5, 2)]), beats=(4.05, 5))
    analysis = analyze(album)
    assert not analysis.rows[1].review
    assert analysis.merged is not None
    chart = analysis.merged.chart
    end = next(e for e in chart.sections["Events"] if "phrase_end" in e.value)
    assert chart.tempo_map.tick_to_seconds(end.tick) == pytest.approx(1918 / 384, abs=0.003)


def test_everything_is_kept_and_named(album: Path, make_song: SongMaker) -> None:
    make_song(
        1, music(6.25, 1),
        sync=["768 = TS 7 3", "1440 = TS 4", "0 = A 0"],
        events=['0 = E "section Intro"', '768 = E "section Verse"', '800 = E "lyric Oh"',
                '1000 = E "end"'],
        notes=["768 = S 2 192", "768 = N 5 0", "960 = E solo", "1152 = E soloend"],
    )  # fmt: skip
    make_song(2, music(6, 2), ini="diff_guitar = 4")
    chart = written(build(analyze(album)))
    names = [e.value for e in chart.sections["Events"]]
    assert names[:3] == ['"section <b>Song 1</b> - Intro"', '"section Verse"', '"lyric Oh"']
    assert '"section <b>Song 2</b>"' in names
    assert not any("end" in name for name in names)  # It would stop the game after one song.
    kinds = [(e.kind, e.value) for e in chart.sections["ExpertSingle"]]
    for wanted in (("S", "2 192"), ("N", "5 0"), ("E", "solo"), ("E", "soloend")):
        assert wanted in kinds
    assert (768, "7 3") in chart.signatures


def test_mixed_resolutions(album: Path, make_song: SongMaker) -> None:
    a, b = music(6, 1), music(6, 2)
    make_song(1, a, resolution=192)
    make_song(2, b, resolution=480)
    analysis = analyze(album)
    assert analysis.album.resolution == 960
    check_sync(build(analysis), [(a, 1, BEATS), (b, 1, BEATS)], 960)


def test_delay_moves_the_chart(album: Path, make_song: SongMaker) -> None:
    a, b = music(6, 1), music(6, 2)
    make_song(1, a)
    make_song(2, b, ini="delay = 250")
    check_sync(build(analyze(album)), [(a, 1, BEATS), (b, 1, [t + 0.25 for t in BEATS])])


def test_sustains_past_the_end_are_cut(album: Path, make_song: SongMaker) -> None:
    make_song(1, music(5, 1), notes=["1536 = N 1 1536"])
    make_song(2, music(5, 2), beats=(0, 1))
    analysis = analyze(album)
    assert any("cut short" in note for note in analysis.rows[0].notes)
    chart = written(build(analysis))
    long = next(e for e in chart.sections["ExpertSingle"] if e.value.startswith("1 "))
    end = chart.tempo_map.tick_to_seconds(long.tick + int(long.value.split()[1]))
    assert end <= analysis.rows[1].start + 0.003


def test_stems_are_joined_by_name(album: Path, make_song: SongMaker) -> None:
    a = {"song": music(5, 1), "drums": music(5, 11)}
    make_song(1, a)
    make_song(2, music(5, 2))
    made = build(analyze(album, Settings(codec="vorbis")))
    song, rate = mono(made / "song.ogg")
    drums, _ = mono(made / "drums.ogg")
    assert rate == RATE
    assert len(song) == len(drums)
    assert np.abs(drums[: 5 * RATE]).max() > 0.05
    assert np.abs(drums[int(5.6 * RATE) :]).max() < 0.001


def test_audio_without_a_chart_is_included(album: Path, make_song: SongMaker) -> None:
    make_song(1, music(5, 1))
    (make_song(2, music(5, 2)) / "notes.chart").unlink()
    make_song(3, music(5, 3))
    analysis = analyze(album)
    assert analysis.seconds == pytest.approx(15, abs=0.6)
    names = [e.value for e in written(build(analysis)).sections["Events"]]
    assert '"section <b>Song 2</b>"' in names


# --- With other audio for the songs


def save(folder: Path, name: str, audio: np.ndarray, rate: int = RATE) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / name
    soundfile.write(str(path), audio, rate, subtype="FLOAT")
    return path


@pytest.fixture
def own(album: Path, make_song: SongMaker) -> list[np.ndarray]:
    """Three songs with count-ins, 50 s long."""
    audio = [np.concatenate([clicks(120, 4), music(48, number)]) for number in (1, 2, 3)]
    for number, samples in enumerate(audio, start=1):
        make_song(number, samples, beats=LONG, name=["Alpha", "Bravo", "Charlie"][number - 1])
    return audio


def test_files_in_place_of_the_songs_audio(
    album: Path, own: list[np.ndarray], tmp_path: Path
) -> None:
    folder = tmp_path / "tracks"
    # Without count-ins, quieter, duller, and with more at the end of one.
    other = [np.convolve(0.6 * a[2 * RATE :], np.ones(4) / 4, mode="same") for a in own]
    other[0] = np.concatenate([np.zeros(2 * RATE), other[0]])
    other[1] = np.concatenate([other[1], music(7, 55)])
    save(folder, "Artist - 01 - Alpha.wav", other[0])
    save(folder, "02 bravo.flac.wav", other[1])
    save(folder, "3.wav", other[2])  # Only its number is known.
    save(folder, "99 Extra.wav", music(5, 60))
    analysis = analyze(album, Settings(song_audio=folder))
    assert not analysis.problems
    assert [row.name for row in analysis.rows] == ["Alpha", "Bravo", "Charlie", "Extra"]
    assert "from 99 Extra.wav" in analysis.rows[3].notes and not analysis.rows[3].charted
    assert [row.audio.name for row in analysis.rows if row.audio] == [
        "Artist - 01 - Alpha.wav", "02 bravo.flac.wav", "3.wav"]  # fmt: skip
    assert analysis.seconds == pytest.approx(50 + 55 + 48 + 5, abs=0.6)
    times = [t - 2 for t in LONG_TIMES]
    check_sync(
        build(analysis),
        [(other[0], 5, LONG_TIMES), (other[1], 5, times), (other[2], 5, times)],
    )


def test_a_file_without_a_chart_is_a_track_like_any_other(
    album: Path, own: list[np.ndarray], tmp_path: Path
) -> None:
    (album / "01. Alpha").rename(tmp_path / "gone")  # Its number is free for the prelude.
    folder = tmp_path / "tracks"
    prelude = music(20, 61)
    save(folder, "01 - Prelude.wav", prelude)
    save(folder, "02 Bravo.wav", own[1])
    save(folder, "02 Bravo (live).wav", music(9, 62))
    save(folder, "Artist - Album (Full Album).wav", music(9, 63))
    settings = Settings(song_audio=folder)
    before = analyze(album, settings)
    assert not before.problems
    assert [row.name for row in before.rows] == ["Prelude", "Bravo", "Charlie"]
    assert {row.key for row in before.left_out} == {
        "02 Bravo (live).wav",
        "Artist - Album (Full Album).wav",
    }
    assert any("Left out unless" in warning for warning in before.warnings)
    made = build(before, tmp_path / "out")
    chart = check_sync(made, [(own[1], 10, LONG_TIMES), (own[2], 10, LONG_TIMES)])
    names = [e.value for e in chart.sections["Events"]]
    assert names[0] == '"section <b>Prelude</b>"'
    audio, rate = mono(made / "song.opus")
    assert heard_at(audio, rate, prelude[RATE : 3 * RATE], 1) == pytest.approx(1, abs=0.001)

    changes = {
        "01 - Prelude.wav": Adjustment(name="Intro", order=2, cut=5.0, end=15.0, silence=2.0),
        "02 Bravo (live).wav": Adjustment(skip=False),
        "03. Charlie": Adjustment(skip=True),
    }
    project.save_adjustments(album, Adjustments(changes))
    assert project.load_adjustments(album).songs == changes
    after = analyze(album, settings)
    assert not after.problems
    assert [row.name for row in after.rows] == ["Bravo", "Intro", "Bravo (live)"]
    assert after.clips[1].start == 5 * after.rate and after.clips[1].stop == 15 * after.rate
    assert after.rows[1].silence == 2.0
    assert {row.key for row in after.left_out} == {
        "03. Charlie",
        "Artist - Album (Full Album).wav",
    }


def test_the_preview_time_follows_the_first_charted_song(
    album: Path, make_song: SongMaker, tmp_path: Path
) -> None:
    make_song(2, music(20, 2), ini="preview_start_time = 5000")
    save(tmp_path / "tracks", "01 Prelude.wav", music(10, 1))
    save(tmp_path / "tracks", "02 Song 2.wav", music(20, 2))
    analysis = analyze(album, Settings(song_audio=tmp_path / "tracks"))
    assert [row.name for row in analysis.rows] == ["Prelude", "Song 2"]
    start = analysis.placed[0].block.origin
    assert start >= 10
    assert int(analysis.values["preview_start_time"]) == round((start + 5) * 1000)


def test_a_file_whose_place_is_not_known_comes_last(
    album: Path, own: list[np.ndarray], tmp_path: Path
) -> None:
    save(tmp_path / "tracks", "Alpha.wav", own[0])
    save(tmp_path / "tracks", "Interlude.wav", music(8, 64))
    settings = Settings(song_audio=tmp_path / "tracks")
    analysis = analyze(album, settings)
    assert [row.name for row in analysis.rows][-1] == "Interlude"
    assert any("Check the order" in warning for warning in analysis.warnings)
    moved = analyze(album, settings, Adjustments({"Interlude.wav": Adjustment(order=2)}))
    assert [row.name for row in moved.rows] == ["Alpha", "Interlude", "Bravo", "Charlie"]
    assert not any("Check the order" in warning for warning in moved.warnings)
    # A file that was chosen for a song by hand is not a track as well.
    chosen = str(tmp_path / "tracks" / "Interlude.wav")
    by_hand = Adjustments({"02. Bravo": Adjustment(audio=chosen, offset=0.0)})
    assert len(analyze(album, settings, by_hand).rows) == 3


def test_first_song_gets_its_lead_in_back(
    album: Path, own: list[np.ndarray], tmp_path: Path
) -> None:
    path = save(tmp_path / "x", "a.wav", own[0][2 * RATE :])
    analysis = analyze(album, adjustments=Adjustments({"01. Alpha": Adjustment(audio=str(path))}))
    assert analysis.rows[0].start == pytest.approx(2, abs=0.001)
    assert not analysis.rows[0].review
    check_sync(build(analysis), [(a, 10, LONG_TIMES) for a in own])


def test_one_file_for_one_song(album: Path, own: list[np.ndarray], tmp_path: Path) -> None:
    before = {p: p.read_bytes() for p in album.rglob("*") if p.is_file()}
    path = save(
        tmp_path / "x", "anything.wav", np.concatenate([music(3.3, 70), own[1][2 * RATE :]])
    )
    chosen = Adjustments({"02. Bravo": Adjustment(audio=str(path))})
    project.save_adjustments(album, chosen)
    assert project.load_adjustments(album) == chosen
    (album / project.ADJUSTMENTS_FILE).unlink()
    analysis = analyze(album, adjustments=chosen)
    assert [row.audio for row in analysis.rows] == [None, path, None]
    assert analysis.rows[1].offset == pytest.approx(1.3, abs=0.001)
    check_sync(
        build(analysis, tmp_path / "out"),
        [(a, 10, LONG_TIMES) for a in own],
    )
    assert all(p.read_bytes() == data for p, data in before.items())


def test_edited_file_is_placed_in_parts(album: Path, make_song: SongMaker, tmp_path: Path) -> None:
    a = music(60, 2)
    beats = [b for b in range(4, 112) if not 50 < b < 60]
    make_song(1, a, beats=beats)
    make_song(2, music(20, 3), beats=(4, 5))
    for kind in ("added", "removed"):
        other, moved = edited(kind, a)
        path = save(tmp_path, f"{kind}.wav", other)
        chosen = Adjustments({"01. Song 1": Adjustment(audio=str(path))})
        analysis = analyze(album, adjustments=chosen)
        assert not analysis.problems
        assert analysis.merged is not None
        wanted = [b / 2 + (moved if b >= 60 else 0) for b in beats]
        assert np.allclose(notes(analysis.merged.chart)[: len(beats)], wanted, atol=0.0005)


def test_files_that_do_not_fit_are_reported(
    album: Path, own: list[np.ndarray], tmp_path: Path
) -> None:
    def problems(audio: np.ndarray, **more: float) -> str:
        path = save(tmp_path, "other.wav", audio)
        chosen = Adjustments({"01. Alpha": Adjustment(audio=str(path), **more)})  # type: ignore[arg-type]
        return " ".join(analyze(album, adjustments=chosen).problems)

    assert "does not sound like" in problems(music(50, 80))
    assert problems(music(50, 80), offset=0.0) == ""  # Placed by hand.
    assert "ends before its last" in problems(own[0][: 40 * RATE])
    assert "starts after its first" in problems(own[0][5 * RATE :])
    with pytest.raises(AlbumError, match="no file"):
        analyze(album, adjustments=Adjustments({"01. Alpha": Adjustment(audio="gone.wav")}))
    (tmp_path / "empty").mkdir()
    with pytest.raises(AlbumError, match="No audio file"):
        analyze(album, Settings(song_audio=tmp_path / "empty"))


def test_audio_used_cannot_be_replaced_by_the_output(
    album: Path, own: list[np.ndarray], tmp_path: Path
) -> None:
    path = save(tmp_path / "out", "song.wav", own[0])
    chosen = Adjustments({"01. Alpha": Adjustment(audio=str(path))})
    with pytest.raises(AlbumError, match="would be replaced"):
        build(analyze(album, adjustments=chosen), tmp_path / "out", replace_existing=True)
    assert path.exists()


# --- With the album's own audio


def album_file(tmp_path: Path, audio: np.ndarray) -> Path:
    path = tmp_path / "album.wav"
    soundfile.write(str(path), audio, RATE, subtype="FLOAT")
    return path


LONG = tuple(range(4, 100, 4))
LONG_TIMES = [b / 2 for b in LONG]


def test_songs_are_found_with_an_uncharted_intro(
    album: Path, make_song: SongMaker, tmp_path: Path
) -> None:
    a = np.concatenate([silence(2), music(50, 2)])
    b = np.concatenate([clicks(120, 4), music(50, 3)])
    make_song(2, a, beats=LONG)
    make_song(3, b, beats=LONG)
    # Without the songs' own lead-ins, quieter, and with its treble cut.
    whole = np.concatenate([music(20, 1), a[2 * RATE :], b[2 * RATE :], silence(1)])
    whole = 0.5 * np.convolve(whole, np.ones(5) / 5, mode="same")
    analysis = analyze(album, Settings(album_file(tmp_path, whole)))
    assert not analysis.problems
    assert [row.name for row in analysis.rows] == ["Track 1", "Song 2", "Song 3"]
    assert analysis.rows[1].start == pytest.approx(20, abs=0.02)
    made = build(analysis)
    chart = written(made)
    origins = np.array(notes(chart)) - np.array(LONG_TIMES * 2)
    assert np.allclose(origins[: len(LONG)], 18, atol=0.0005)
    assert np.allclose(origins[len(LONG) :], 68, atol=0.0005)
    audio, rate = mono(made / "song.opus")
    assert len(audio) / rate == pytest.approx(121, abs=0.01)

    named = Adjustments(tracks={1: "Prelude"})
    assert analyze(album, analysis.settings, named).rows[0].name == "Prelude"


def test_uncharted_tracks_of_an_album_are_adjusted_like_others(
    album: Path, make_song: SongMaker, tmp_path: Path
) -> None:
    a, b = music(50, 2), music(50, 5)
    make_song(1, a, beats=LONG)
    make_song(4, b, beats=LONG)
    # Two tracks without a folder between them, a pause in one, and another at the end.
    between = [music(12, 3), silence(0.4), music(6, 6), silence(1.5), music(15, 4), silence(1)]
    whole = np.concatenate([a, silence(1), *between, b, silence(1), music(14, 7)])
    settings = Settings(album_file(tmp_path, whole))
    analysis = analyze(album, settings)
    assert not analysis.problems
    assert [row.key for row in analysis.rows] == ["01. Song 1", "Track 2", "Track 3", "04. Song 4"]
    assert [row.start for row in analysis.rows[1:3]] == pytest.approx([51, 70.9], abs=0.1)
    assert analysis.rows[2].review and not analysis.rows[1].review
    assert [row.key for row in analysis.left_out] == ["After 04. Song 4"]

    changes = {
        "Track 2": Adjustment(name="Interlude", start=52.0),
        "Track 3": Adjustment(skip=True),
        "After 04. Song 4": Adjustment(name="Outro", skip=False),
    }
    project.save_adjustments(album, Adjustments(changes))
    assert project.load_adjustments(album).songs == changes
    changed = analyze(album, settings)
    assert [row.name for row in changed.rows] == ["Song 1", "Interlude", "Song 4", "Outro"]
    assert [row.key for row in changed.left_out] == ["Track 3"]
    assert changed.rows[1].start == 52.0
    assert changed.rows[3].start == pytest.approx(137.9, abs=0.1)
    chart = written(build(changed, tmp_path / "out"))
    sections = {e.value: chart.tempo_map.tick_to_seconds(e.tick) for e in chart.sections["Events"]}
    assert sections['"section <b>Interlude</b>"'] == pytest.approx(52, abs=0.3)
    assert sections['"section <b>Outro</b>"'] == pytest.approx(137.9, abs=0.3)
    assert not any("Track 3" in name for name in sections)

    shown = transition(changed, 1)
    assert shown is not None and shown.after is not None
    assert shown.after.part and shown.after.origin == 52.0 and len(shown.after.points)
    # It cannot be moved past the songs beside it.
    far = analyze(album, settings, Adjustments({"Track 2": Adjustment(start=500.0)}))
    assert [row.key for row in far.rows][-1] == "04. Song 4"


def test_album_opus_is_copied_exactly(album: Path, make_song: SongMaker, tmp_path: Path) -> None:
    a = music(50, 2)
    make_song(1, a, beats=LONG)
    path = tmp_path / "album.opus"
    with soundfile.SoundFile(str(path), "w", 48000, 1, format="OGG", subtype="OPUS") as out:
        out.write(music(50, 2, 48000)[:48000])
    path.unlink()
    wav = album_file(tmp_path, a)
    first = build(analyze(album, Settings(wav)), tmp_path / "first")
    made = build(analyze(album, Settings(first / "song.opus")), tmp_path / "second")
    assert (made / "song.opus").read_bytes() == (first / "song.opus").read_bytes()


def edited(kind: str, a: np.ndarray) -> tuple[np.ndarray, float]:
    """A song's audio changed at 27 s, and how far the rest moves."""
    at = 27 * RATE
    if kind == "added":
        return np.concatenate([a[:at], music(3.2, 90), a[at:]]), 3.2
    return np.concatenate([a[:at], a[at + int(2.5 * RATE) :]]), -2.5


@pytest.mark.parametrize("kind", ["added", "removed"])
def test_edited_song_is_placed_in_parts(
    album: Path, make_song: SongMaker, tmp_path: Path, kind: str
) -> None:
    a = music(60, 2)
    beats = [b for b in range(4, 112) if not 50 < b < 60]  # No notes near the edit.
    make_song(1, a, beats=beats)
    whole, moved = edited(kind, a)
    analysis = analyze(album, Settings(album_file(tmp_path, whole)))
    assert not analysis.problems
    assert any("edited" in note for note in analysis.rows[0].notes)
    assert analysis.merged is not None
    found = np.array(notes(analysis.merged.chart))
    wanted = [b / 2 + (moved if b >= 60 else 0) for b in beats]
    assert np.allclose(found, wanted, atol=0.0005)


def test_notes_without_audio_stop_the_build(
    album: Path, make_song: SongMaker, tmp_path: Path
) -> None:
    a = music(60, 2)
    make_song(1, a, beats=range(4, 112))
    whole, _ = edited("removed", a)
    analysis = analyze(album, Settings(album_file(tmp_path, whole)))
    assert "no matching audio" in " ".join(analysis.problems)
    with pytest.raises(AlbumError):
        build(analysis)


def test_other_speed(album: Path, make_song: SongMaker, tmp_path: Path) -> None:
    a = music(150, 2)
    beats = tuple(range(4, 292, 4))
    make_song(1, a, beats=beats)
    speed = 1.0001  # The album runs a little slower, 15 ms by the end.
    n = int(len(a) * speed)
    whole = np.interp(np.arange(n) / speed, np.arange(len(a)), a).astype(np.float32)
    analysis = analyze(album, Settings(album_file(tmp_path, whole)))
    assert not analysis.problems
    assert analysis.merged is not None
    found = np.array(notes(analysis.merged.chart))
    assert np.allclose(found, [b / 2 * speed for b in beats], atol=0.0005)


def test_repeated_riff_does_not_confuse_the_search(
    album: Path, make_song: SongMaker, tmp_path: Path
) -> None:
    riff = music(20, 50)
    a = np.concatenate([riff, music(20, 2), riff])
    b = np.concatenate([music(20, 3), riff, music(20, 4)])
    make_song(1, a, beats=LONG)
    make_song(2, b, beats=LONG)
    analysis = analyze(album, Settings(album_file(tmp_path, np.concatenate([a, b]))))
    assert not analysis.problems
    assert [row.start for row in analysis.rows] == pytest.approx([0, 60], abs=0.001)
    assert not any("edited" in note for row in analysis.rows for note in row.notes)


def test_missing_song_is_named_and_can_be_placed_by_hand(
    album: Path, make_song: SongMaker, tmp_path: Path
) -> None:
    a = music(50, 2)
    make_song(1, a, beats=LONG)
    make_song(2, music(50, 3), beats=LONG)
    settings = Settings(album_file(tmp_path, np.concatenate([a, music(50, 77)])))
    analysis = analyze(album, settings)
    assert ["Song 2" in problem for problem in analysis.problems] == [True]
    assert [(row.name, row.missing) for row in analysis.rows] == [
        ("Song 1", False),
        ("Song 2", True),
    ]
    placed = analyze(album, settings, Adjustments({"02. Song 2": Adjustment(start=50.0)}))
    assert not placed.problems
    left_out = analyze(album, settings, Adjustments({"02. Song 2": Adjustment(skip=True)}))
    assert [row.name for row in left_out.rows] == ["Song 1"]


# --- Choices, files and stopping


@pytest.fixture
def pair(album: Path, make_song: SongMaker) -> Path:
    make_song(1, music(5, 1))
    make_song(2, music(5, 2))
    return album


def snapshot(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_adjustments_are_saved_and_used(pair: Path) -> None:
    wanted = Adjustments(
        {"01. Song 1": Adjustment(order=2.5), "02. Song 2": Adjustment(name="Two", cut=0.5)},
        {4: "Hidden"},
    )
    project.save_adjustments(pair, wanted)
    assert project.load_adjustments(pair) == wanted
    rows = analyze(pair).rows
    assert [row.name for row in rows] == ["Two", "Song 1"]
    assert rows[0].cut == 0.5
    project.save_adjustments(pair, Adjustments())
    assert not (pair / project.ADJUSTMENTS_FILE).exists()


@pytest.mark.parametrize("text", ["{", '{"songs": {"a": {"nonsense": 1}}}', "[]",
                                  '{"songs": {"a": {"cut": "x"}}}'])  # fmt: skip
def test_bad_adjustments_are_reported(pair: Path, text: str) -> None:
    (pair / project.ADJUSTMENTS_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(AlbumError):
        analyze(pair)


def test_silence_and_beats_by_hand(pair: Path) -> None:
    chosen = Adjustments({"02. Song 2": Adjustment(silence=1.0, beats=8)})
    row = analyze(pair, adjustments=chosen).rows[1]
    assert row.silence == 1.0
    assert row.join is not None
    assert row.join.ticks == 8 * 192


def test_analyzing_changes_nothing(pair: Path) -> None:
    before = snapshot(pair.parent)
    analyze(pair)
    assert snapshot(pair.parent) == before


def test_answering_no_leaves_everything(pair: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert main([str(pair)]) == 0
    before = snapshot(pair)
    for answer in ("", "n", "what"):
        monkeypatch.setattr("builtins.input", lambda text, answer=answer: answer)
        assert main([str(pair)]) == 1
        assert snapshot(pair) == before
    monkeypatch.setattr("builtins.input", lambda text: "y")
    assert main([str(pair)]) == 0


def test_replacing_keeps_other_files(pair: Path) -> None:
    analysis = analyze(pair)
    made = build(analysis)
    (made / "my notes.txt").write_text("keep")
    (made / "song.ogg").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        build(analysis)
    build(analysis, replace_existing=True)
    assert (made / "my notes.txt").read_text() == "keep"
    assert not (made / "song.ogg").exists()


def test_album_made_by_hand_is_not_offered_for_replacing(pair: Path) -> None:
    hand = pair / "03. Album (Full Album)"
    hand.mkdir()
    (hand / "song.ini").write_text("[song]\nname = Album (Full Album)\n", encoding="utf-8")
    assert analyze(pair).output.name == "04. Album (Full Album)"
    made = build(analyze(pair))
    assert analyze(pair).output == made


def test_finished_album_is_not_used_as_a_song(pair: Path) -> None:
    made = build(analyze(pair))
    assert songs.is_full_album(made.name)
    assert len(analyze(pair).rows) == 2


@pytest.mark.parametrize("after", [0, 1, 3])
def test_cancelling_leaves_nothing(pair: Path, after: int) -> None:
    analysis: Analysis = analyze(pair)
    before = snapshot(pair)
    calls = 0

    def cancelled() -> bool:
        nonlocal calls
        calls += 1
        return calls > after

    with pytest.raises(Cancelled):
        build(analysis, cancelled=cancelled)
    assert snapshot(pair) == before
    assert len(list(pair.iterdir())) == 2
    with pytest.raises(Cancelled):
        analyze(pair, cancelled=lambda: True)


def test_output_cannot_be_a_song_or_the_album(pair: Path) -> None:
    analysis = analyze(pair)
    for folder in (pair, pair / "01. Song 1"):
        with pytest.raises(AlbumError):
            build(analysis, folder, replace_existing=True)


def test_clear_messages_for_unusable_albums(album: Path, make_song: SongMaker) -> None:
    with pytest.raises(AlbumError, match="no song folders"):
        analyze(album)
    song = make_song(1, music(5, 1))
    (song / "song.wav").write_bytes(b"not audio")
    with pytest.raises(AlbumError, match=r"song\.wav could not be read"):
        analyze(album)
    (song / "song.wav").unlink()
    with pytest.raises(AlbumError, match="no audio"):
        analyze(album)
    (song / "notes.chart").rename(song / "notes.mid")
    with pytest.raises(AlbumError, match=r"\.mid"):
        analyze(album)


def test_details(album: Path, make_song: SongMaker) -> None:
    make_song(1, music(5, 1), ini="diff_guitar = 3\npreview_start_time = 1000")
    make_song(2, music(5, 2), ini="diff_guitar = 5\ndiff_bass = -1")
    values = analyze(album).values
    assert values["name"] == "Album (Full Album)"
    assert values["charter"] == "C1, C2"
    assert values["diff_guitar"] == "5"
    assert "diff_bass" not in values
    assert values["preview_start_time"] == "1000"
    assert values["album_track"] == "3"


def test_preview_is_a_short_clip(pair: Path, tmp_path: Path) -> None:
    analysis = analyze(pair)
    path = project.preview(analysis, 1, tmp_path / "clip.wav", around=2)
    audio, rate = mono(path)
    start, stop = project.span(analysis, 1, 2.0)
    assert len(audio) / rate == pytest.approx(stop - start, abs=0.01)
    assert np.abs(audio).max() > 0.1
