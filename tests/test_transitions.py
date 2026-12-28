"""Silence between songs, transitions changed by hand, and what is shown of them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile
from conftest import SongMaker, clicks, music, silence

from albuminator import (
    Adjustment,
    Adjustments,
    AlbumError,
    Analysis,
    Settings,
    analyze,
    build,
    ini_changes,
    ini_text,
    ini_values,
    load_adjustments,
    save_adjustments,
    transition,
    with_changes,
)
from albuminator.merge import split_names
from albuminator.seams import incomplete_bars


def plan(album: Path, **songs: Adjustment) -> Analysis:
    """Plan the album, with choices for songs given as ``two=`` and so on."""
    numbers = {"one": 1, "two": 2, "three": 3}
    keys = {f"{numbers[name]:02}. Song {numbers[name]}": value for name, value in songs.items()}
    return analyze(album, Settings(), Adjustments(keys))


def gap(analysis: Analysis, row: int = 1) -> float:
    """Seconds between the clips of two songs."""
    return (analysis.clips[row].at - analysis.clips[row - 1].end) / analysis.rate


@pytest.fixture
def three(album: Path, make_song: SongMaker) -> Path:
    """Three songs that end in silence, so none runs into the next."""
    for number, bpm in ((1, 120), (2, 131), (3, 94)):
        make_song(number, np.concatenate([music(6, number), silence(0.3)]), bpm=bpm)
    return album


# --- Silence between songs


@pytest.mark.parametrize("ending", [0.0, 0.2, 0.9, 3.0])
@pytest.mark.parametrize("bpm", [61, 97, 143, 211])
def test_songs_are_a_second_apart(
    album: Path, make_song: SongMaker, ending: float, bpm: int
) -> None:
    # A quiet end, though nothing of the file is silent at first.
    fade = music(6, 1) * np.linspace(1, 0, 6 * 44100, dtype=np.float32) ** 2
    beats = (4, 5)
    make_song(1, np.concatenate([fade, silence(ending)]), bpm=bpm, beats=beats)
    make_song(2, np.concatenate([clicks(130, 4), music(6, 2)]), bpm=130)
    analysis = analyze(album)
    heard = np.flatnonzero(np.abs(fade) > 0.003)[-1] / 44100  # Quieter than that is silence.
    total = analysis.clips[1].at / analysis.rate - heard
    assert 0.95 <= total <= 3.6
    join = analysis.rows[1].join
    assert join is not None and not join.offbeat and join.change <= 0.03 and join.jump <= 0.03
    assert analysis.merged is not None
    assert not incomplete_bars(analysis.merged.chart.signatures, analysis.album.resolution)


def test_songs_that_flow_get_no_silence(album: Path, make_song: SongMaker) -> None:
    whole = music(12, 1)
    make_song(1, whole[: 6 * 44100])
    make_song(2, whole[6 * 44100 :], beats=(0, 1, 2, 3))
    assert gap(analyze(album)) == 0


def test_a_song_without_a_chart_also_gets_silence(three: Path) -> None:
    (three / "02. Song 2" / "notes.chart").unlink()
    analysis = analyze(three)
    assert gap(analysis, 1) + 0.3 == pytest.approx(1.0, abs=0.02)
    assert gap(analysis, 2) + 0.3 >= 0.98


# --- By hand


def test_end_and_fades(three: Path) -> None:
    one = Adjustment(end=5.0, fade_out=0.5)
    analysis = plan(three, one=one, two=Adjustment(silence=0.25, fade_in=0.1))
    first, second = analysis.clips[:2]
    assert first.stop == 5 * analysis.rate and first.fade_out == analysis.rate // 2
    assert second.fade_in == analysis.rate // 10
    assert gap(analysis) == pytest.approx(0.25, abs=1e-4)
    assert not analysis.problems
    early = plan(three, one=Adjustment(end=1.0))
    assert "cut off before its last note" in early.problems[0]


def test_crossfade(three: Path, tmp_path: Path) -> None:
    analysis = plan(three, two=Adjustment(overlap=0.75))
    assert gap(analysis) == pytest.approx(-0.75, abs=1e-4)
    assert analysis.clips[0].fade_out == analysis.clips[1].fade_in == 0.75 * analysis.rate
    assert "overlaps the song before by 0.8 s" in analysis.rows[1].notes
    made = build(analysis, tmp_path / "out")
    assert soundfile.info(str(made / "song.opus")).duration == pytest.approx(
        analysis.seconds, abs=0.01
    )


def test_where_tempos_change(three: Path) -> None:
    first = plan(three)
    silence = first.rows[1].silence
    shown = transition(first, 1)
    assert shown is not None and shown.leave is not None and shown.enter is not None
    for name, handover in (("one", shown.leave), ("two", shown.enter)):
        for time, beat in handover.choices:
            enter = beat if name == "two" else None
            chosen = {"two": Adjustment(silence=silence, enter=enter)}
            if name == "one":
                chosen["one"] = Adjustment(leave=beat)
            analysis = plan(three, **chosen)
            assert not analysis.problems
            again = transition(analysis, 1)
            assert again is not None
            found = again.leave if name == "one" else again.enter
            assert found is not None and found.time == pytest.approx(time, abs=0.002)
            assert abs(analysis.rows[1].error) < 1e-5


def test_impossible_handover_is_named(three: Path) -> None:
    analysis = plan(three, one=Adjustment(leave=2))  # Before its last note.
    assert any("could not stop where you chose" in note for note in analysis.rows[1].notes)
    assert not analysis.problems


def test_approving_ends_the_review(album: Path, make_song: SongMaker) -> None:
    make_song(1, music(6, 1))
    start = np.concatenate([music(0.1, 5), silence(0.9), music(0.3, 6), silence(0.7), music(6, 2)])
    make_song(2, start)
    before = analyze(album).rows[1]
    after = plan(album, two=Adjustment(approved=True)).rows[1]
    assert before.review and not before.approved
    assert after.approved and not after.review and after.start == before.start


# --- What is shown


def test_transition_shows_where_everything_is(three: Path) -> None:
    analysis = plan(three)
    shown = transition(analysis, 1)
    assert shown is not None and shown.before is not None and shown.after is not None
    before, after = shown.before, shown.after
    assert before.origin + before.last == pytest.approx(analysis.clips[0].end / analysis.rate)
    assert after.origin + after.first == pytest.approx(shown.seam)
    assert before.earliest == pytest.approx(3.5) and after.latest == pytest.approx(4 * 60 / 131)
    assert shown.last_note is not None and shown.first_note is not None
    # The waveform is where the audio is: silent in the last 0.3 s of the file.
    times = before.at + np.arange(len(before.points)) / 2000
    loud = np.abs(before.points).max(axis=1)
    assert loud[times > 6.01].max() < 1e-4 < 0.01 < loud[(times > 5.8) & (times < 5.99)].max()
    # Beats go through both songs' notes.
    beats = np.array([time for time, _ in shown.beats])
    for note in (shown.last_note, shown.first_note):
        assert np.abs(beats - note).min() < 1e-4
    assert any(bar for _, bar in shown.beats)
    assert shown.signatures[0] == (shown.start, "4/4")
    assert [round(bpm) for _, bpm in shown.tempos][0] == 120
    first = transition(analysis, 0)
    assert first is not None and first.before is None and first.leave is None


def test_transition_is_shown_while_there_are_problems(three: Path) -> None:
    analysis = plan(three, two=Adjustment(silence=-5.5))
    assert analysis.problems and analysis.merged is None
    shown = transition(analysis, 1)
    assert shown is not None and shown.after is not None and not shown.beats


def test_transition_in_the_albums_own_audio(three: Path, tmp_path: Path) -> None:
    long = [np.concatenate([music(30, n), silence(0.5)]) for n in (1, 2)]
    for number, audio in enumerate(long, start=1):
        folder = three / f"{number:02}. Song {number}"
        soundfile.write(str(folder / "song.wav"), audio, 44100, subtype="FLOAT")
    (three / "03. Song 3" / "notes.chart").unlink()
    (three / "03. Song 3" / "song.wav").unlink()
    whole = tmp_path / "album.wav"
    soundfile.write(str(whole), np.concatenate(long), 44100, subtype="FLOAT")
    memory: dict[object, object] = {}
    analysis = analyze(three, Settings(album_audio=whole), Adjustments(), memory=memory)
    shown = transition(analysis, 1)
    assert shown is not None and shown.before is not None and shown.after is not None
    assert not shown.joined and shown.before.key is None
    assert shown.after.origin == pytest.approx(30.5, abs=0.001)
    again = analyze(three, Settings(album_audio=whole), Adjustments(), memory=memory)
    assert again.rows == analysis.rows


def test_memory_changes_nothing_but_the_time(three: Path) -> None:
    memory: dict[object, object] = {}
    first = analyze(three, memory=memory)
    size = len(memory)
    choices = Adjustments({"02. Song 2": Adjustment(name="Other", silence=0.5)})
    again = analyze(three, adjustments=choices, memory=memory)
    assert len(memory) == size
    fresh = analyze(three, adjustments=choices)
    assert again.rows == fresh.rows and again.merged == fresh.merged
    assert again.rows[1].name == "Other" and first.rows[1].name == "Song 2"
    # A changed file is heard again.
    soundfile.write(str(three / "02. Song 2" / "song.wav"), music(8, 9), 44100)
    assert analyze(three, memory=memory).seconds > first.seconds + 0.3


# --- song.ini


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("", []),
        ("A,, B ,", ["A", "B"]),
        ("<color=#f00>M</color><color=#0f0>i</color>, B", None),
        ("<b>A, <i>B, C</i></b>", ["<b>A</b>", "<b><i>B</i></b>", "<b><i>C</i></b>"]),
        ("A, <color=#E2CA00", ["A"]),
        ("<b>First Last</b>", ["<b>First Last</b>"]),
    ],
)
def test_names_keep_their_tags(text: str, names: list[str] | None) -> None:
    if names is None:
        names = ["<color=#f00>M</color><color=#0f0>i</color>", "B"]
    assert split_names(text) == names


def test_charters_of_every_song(album: Path, make_song: SongMaker) -> None:
    tagged = "<color=#6ff536><b>python</b></color>"
    make_song(1, music(5, 1), ini="charter = python, Zed")
    make_song(2, music(5, 2), ini=f"charter = {tagged}")
    make_song(3, music(5, 3), ini=f"charter = {tagged}, <b>Boo</b>")
    for path in album.glob("*/song.ini"):  # Only the last charter line is meant.
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(x for x in lines if "= C" not in x), encoding="utf-8")
    values = analyze(album).values
    assert values["charter"] == f"{tagged}, Zed, <b>Boo</b>"
    assert "made_with" not in values


def test_albums_made_here_are_known_without_a_mark_in_song_ini(three: Path) -> None:
    made = build(analyze(three))
    assert "made_with" not in (made / "song.ini").read_text(encoding="utf-8")
    assert json.loads((three / "albuminator.json").read_text(encoding="utf-8"))["made"] == made.name
    assert analyze(three).output == made
    made.rename(three / "09. By hand (Full Album)")
    assert analyze(three).output.name == "10. Album (Full Album)"


# --- The song.ini, changed by hand


def test_ini_changes_are_written_and_the_rest_is_still_worked_out(three: Path) -> None:
    plain = analyze(three)
    assert plain.values == plain.defaults
    values = ini_values(ini_text(plain.defaults))
    assert values == plain.defaults
    values |= {"name": "Mine = <b>ours</b>", "loading_phrase": "Hello", "genre": ""}
    del values["album_track"]
    changes = ini_changes(plain.defaults, values)
    assert with_changes(plain.defaults, changes) == values
    save_adjustments(three, Adjustments(ini=changes))
    assert load_adjustments(three).ini == changes

    shorter = analyze(
        three, adjustments=Adjustments({"03. Song 3": Adjustment(skip=True)}, {}, changes)
    )
    assert shorter.values["song_length"] != plain.values["song_length"]
    analysis = analyze(three)
    assert analysis.output == plain.output
    made = build(analysis)
    written = ini_values((made / "song.ini").read_text(encoding="utf-8"))
    assert written == values
    assert 'Name = "Mine = <b>ours</b>"' in (made / "notes.chart").read_text(encoding="utf-8-sig")
    assert load_adjustments(three).ini == changes  # Kept when the album made is remembered.


@pytest.mark.parametrize("text", ["name", "[other]", "; note = 1", "= 3", "a = 1\nA = 2"])
def test_ini_lines_that_would_be_lost_are_refused(text: str) -> None:
    with pytest.raises(AlbumError, match="Line"):
        ini_values(f"[song]\n{text}\n")


@pytest.mark.parametrize("value", [True, ["x"], "two\nlines"])
def test_bad_ini_adjustments_are_refused(three: Path, value: object) -> None:
    path = three / "albuminator.json"
    path.write_text(json.dumps({"ini": {"year": value}}), encoding="utf-8")
    with pytest.raises(AlbumError, match="year"):
        load_adjustments(three)
    path.write_text(json.dumps({"ini": {"Year": 2008, "icon": None}}), encoding="utf-8")
    assert load_adjustments(three).ini == {"year": "2008", "icon": None}


def test_a_delay_is_warned_about(three: Path) -> None:
    for delay, warned in (("0", False), ("-120", True)):
        analysis = analyze(three, adjustments=Adjustments(ini={"delay": delay}))
        assert any("delay" in text for text in analysis.warnings) == warned


def test_nothing_is_kept_in_the_album_folder_if_not_wanted(three: Path) -> None:
    made = build(analyze(three), remember=False)
    assert not (three / "albuminator.json").exists()
    assert analyze(three).output != made
    assert analyze(three, made_before=made.name).output == made


# --- What is marked before a song is heard


def said(analysis: Analysis, near: int = 1) -> dict[str, float]:
    """Every event's time after the start of a song, up to its first notes."""
    assert analysis.merged is not None
    chart = analysis.merged.chart
    start = analysis.clips[near].at / analysis.rate
    times = {
        e.value.strip('"'): chart.tempo_map.tick_to_seconds(e.tick)
        for e in chart.sections["Events"]
    }
    return {value: time - start for value, time in times.items() if time > start - 0.5}


@pytest.fixture
def sung(album: Path, make_song: SongMaker) -> Path:
    """A song that runs into one whose lyrics start with its sound, after some silence."""
    whole = music(14, 1)
    make_song(1, whole[: 6 * 44100], beats=range(4, 9), bpm=120)
    events = [
        '0 = E "section Start"',
        '720 = E "phrase_start"',  # At 1.875 s.
        '800 = E "lyric One"',  # At 2.083 s.
        '960 = E "lyric two"',
        '1040 = E "phrase_end"',
        '1536 = E "section Verse"',  # At 4 s.
    ]
    make_song(
        2, np.concatenate([silence(2), whole[6 * 44100 :]]), beats=range(8, 16), events=events
    )
    return album


def test_silence_is_cut_past_what_makes_no_sound(sung: Path) -> None:
    analysis = plan(sung)
    assert not analysis.problems
    assert analysis.rows[1].cut == pytest.approx(2, abs=0.011)
    assert gap(analysis) == 0
    cut = analysis.rows[1].cut
    found = said(analysis)
    assert found["phrase_start"] == pytest.approx(0, abs=0.003)
    assert found["section <b>Song 2</b> - Start"] == pytest.approx(0, abs=0.003)
    for value, tick in (("lyric One", 800), ("lyric two", 960), ("phrase_end", 1040)):
        assert found[value] == pytest.approx(tick / 384 - cut, abs=0.003)


def test_cut_by_hand_stops_at_the_first_lyric(sung: Path) -> None:
    shown = transition(plan(sung), 1)
    assert shown is not None and shown.after is not None
    limit = shown.after.latest
    assert not plan(sung, two=Adjustment(cut=limit - 0.001)).problems
    assert (
        "after its first note or lyric" in plan(sung, two=Adjustment(cut=limit + 0.01)).problems[0]
    )


# --- Whose tempo map is followed


def test_either_songs_tempo_map_can_be_followed(sung: Path) -> None:
    chart = sung / "02. Song 2" / "notes.chart"
    chart.write_text(chart.read_text().replace("0 = B 120000", "0 = B 90000\n  1536 = B 120000"))
    found = {}
    for tempo in ("before", "after", None):
        analysis = plan(sung, two=Adjustment(tempo=tempo))  # type: ignore[arg-type]
        assert not analysis.problems and analysis.merged is not None
        assert not analysis.merged.incomplete
        assert max(map(abs, analysis.merged.errors)) < 1e-5
        row = analysis.rows[1]
        assert row.join is not None and row.tempos is not None
        found[tempo] = row.join, row.tempos[1], said(analysis)
    before, after = found["before"], found["after"]
    assert before[0].enter > 800 >= after[0].enter  # Past the first lyric, or not.
    assert abs(before[1] / 120 - 1) < abs(after[1] / 120 - 1)
    # Lyrics stay where they are heard, whichever it is.
    for value in ("lyric One", "lyric two", "phrase_end", "section <b>Song 2</b> - Start"):
        assert before[2][value] == pytest.approx(after[2][value], abs=0.004)


def test_the_tempo_choice_is_saved_and_checked(three: Path) -> None:
    wanted = Adjustments({"02. Song 2": Adjustment(tempo="before")})
    save_adjustments(three, wanted)
    assert load_adjustments(three) == wanted
    (three / "albuminator.json").write_text('{"songs": {"02. Song 2": {"tempo": "both"}}}')
    with pytest.raises(AlbumError, match="tempo of"):
        load_adjustments(three)
