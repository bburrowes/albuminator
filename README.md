# Albuminator

Joins an album's Clone Hero charts into one full album chart, in sync with its audio.

Give it a folder of song folders. It writes one more song folder: the whole album's audio, and
one `notes.chart` with every song's notes, flags, star power, solos, sections, lyrics and tempo
map. The songs themselves are never changed.

[Backbeat](https://github.com/bburrowes/backbeat) has a window for it, under Songs ▸ Create
full album chart.

## Use

```
uv run albuminator "D:/Artist - Album" --dry-run          # show the plan, write nothing
uv run albuminator "D:/Artist - Album"                    # join the songs' own audio
uv run albuminator "D:/Artist - Album" --song-audio D:/Remaster # join other files instead
uv run albuminator "D:/Artist - Album" --audio album.flac # find the songs in your own audio
```

| Option | What it does |
|---|---|
| `--audio FILE` | The whole album's audio. Each song is found in it |
| `--song-audio FOLDER` | Other audio for the songs, one file each, to join instead of their own |
| `-o FOLDER` | Folder to make. By default, a new one inside the album's folder |
| `--dry-run` | Show the plan and write nothing |
| `--preview FOLDER` | Write a short clip of every transition there, with a metronome |
| `--yes` | Replace the output without asking |
| `--keep-lead-ins` | Keep every song's clicks or silence, not only the first's |
| `--format opus\|vorbis`, `--bitrate KBPS` | How the audio is encoded (Opus, 80 kbps) |

## What it does

- **Lead-ins**: the first song keeps its own. The others are trimmed, whether they are clicks
  or silence, up to their first note or lyric: a section or lyric phrase marked before that moves
  to where the song starts. A start that is unclear is left alone and marked for review.
- **Transitions**: only the stretch between one song's last event and the next one's first is
  changed. It gets one steady tempo, close to the two songs', and a whole number of beats. A
  song that has to start off the beat does. Set `tempo` to say which song's tempo map to follow
  where either could be. A tempo outside the two songs' by more than 8% is
  marked for review.
- **Silence**: songs that run straight into each other stay that way. All others get at least a
  second of silence between them, and up to about 2.5 more if that keeps the tempo map clean.
  Longer silences at the end of a song are shortened.
- **Measures**: a tempo change of more than 3% between songs lands on the first beat of a measure.
  If there is no room for that, a jump of more than 25% inside a measure is marked for review.
  The space between songs has the time signature that the next one starts with. Every measure is
  complete: beats left over go first, as a plain one such as 2/4 or 5/4, which can shorten
  a song's last. Only a song that has to start off the beat gets a measure such as 5/8 before it.
  A song whose own chart has an incomplete measure is reported, because Moonscraper may not save
  the album until it is fixed.
- **Fades**: if one song file ends with the audio that the next starts with, they are overlapped.
- **Details**: the charter is everyone who charted a song, once each, with the HTML tags of their
  names. Each difficulty rating is the highest of any song's. Other details are those most songs
  share, and images come from the first song.
- **Sections**: each song's first becomes `<b>Song</b> - Section`.
- **Missing difficulties** are left empty, and listed.
- **Left out**: `end`, `music_start` and `music_end` events, because in the middle of an album
  they could end the song. Lyrics between two songs may move by a millisecond or so.

### With the album's own audio

Use this when an album has tracks with no chart, or songs whose own audio was edited. Each song
is found by its sound. Opus and Ogg Vorbis files are copied exactly as they are.

- A stretch where a track number is missing is a track of its own, called `Track 1` unless you
  name it. If several are missing in one place, they are split at the longest pauses.
- Any other stretch of 10 seconds or more without a chart is listed as left out, as it may only
  be the end of a song. Include it to make it a track.
- If audio was cut from a song, or added to it, each part is placed separately.
- A song that cannot be found stops the build. Set where it starts, or leave it out.
- Small speed differences, around 0.01%, are followed. Much larger ones, as from vinyl or tape,
  are not, and the song is reported as not found.

### With other audio for the songs

Use `--song-audio` to join slightly different files, such as a remaster, in place of the ones in
the song folders. Those are not changed.

- Files are matched to songs by name or track number. A song without one keeps its own audio.
- A file that no song has, such as an intro, becomes a track without a chart. Its track number
  gives its place. One with another song's number, or that seems to be the whole album, is left
  out unless you include it.
- Each chart is moved to match its file by sound, so a file may start earlier or later, or be a
  little shorter or longer.
- A file that does not sound like its song, or lacks audio that has notes, stops the build.

## Adjustments

`albuminator.json`, in the album's folder, overrides anything that was worked out wrongly.
Write it yourself: every value is optional. The command line keeps it. Backbeat reads it, and
deletes it once it has built the album.

```json
{
  "songs": {
    "08. Interlude": { "name": "Interlude", "order": 8, "cut": 1.25, "silence": 0.5, "beats": 4 },
    "09. Bonus": { "skip": true },
    "11. Soothsayer": { "start": 3668.0 },
    "12. Finale": { "audio": "D:/Remaster/Finale.flac", "offset": -0.35 }
  },
  "tracks": { "1": "Prelude" },
  "ini": { "genre": "Progressive Rock", "diff_drums": "6", "icon": null }
}
```

For a song:

| Name | What it is |
|---|---|
| `cut`, `end` | Seconds into its audio where it starts and stops being used |
| `silence` | Seconds of silence added before it. Negative cuts into the song before |
| `overlap` | Seconds it is crossfaded with the song before |
| `fade_in`, `fade_out` | Seconds it fades over |
| `beats` | Beats between the song before and this one |
| `leave`, `enter` | Beats of its own chart where its tempo map stops, and where it takes over |
| `tempo` | Whose tempo map to follow between the two songs: `"before"` or `"after"`, its own |
| `start` | Where its own audio starts in the album's audio |
| `audio`, `offset` | A file to use in place of its own audio, and where that audio starts in it |
| `skip` | Whether to leave it out. `false` includes what is left out by default |
| `approved` | Whether you checked it, which takes away its review mark |

What has no folder is adjusted in the same way, by the name in the plan: a file's name such as
`01 Prelude.flac`, or `Track 1` for a stretch of the album's audio, which has a `start`, a `name`
and `skip`. `tracks` is a shorter way to name those. `ini` sets values in the album's `song.ini`, or leaves
one out with `null`; all others are still worked out. `made` is the full album chart made before, so that it
is offered again.

## Limits

- Only `.chart` songs, not `.mid`.
- Songs that share no audio are only crossfaded if you set an `overlap`.
- A few Opus files that play normally cannot be read by libsndfile. The message names the file:
  convert it to another file first.

## Use from Python

```python
from pathlib import Path
from albuminator import Settings, analyze, build

analysis = analyze(Path("D:/Artist - Album"), Settings(album_audio=Path("album.flac")))
if not analysis.problems:
    build(analysis)
```

## Develop

```
uv run pytest -n 6 --doctest-modules src tests
uv run mypy
uv run ruff check
uv run ruff format
```

## Licence

MIT: see [LICENSE](LICENSE).
