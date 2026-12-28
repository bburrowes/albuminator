"""Finding what comes before the music in a song's own audio: clicks, silence or nothing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

from albuminator.audio import LOOK, Samples, level, peaks

Kind = Literal["silence", "clicks", "music", "unclear", "set by hand"]

QUIET: Final = -60.0  # dB. Louder than the noise that lossy encoding leaves in silence.
_SHORTEST_SILENCE: Final = 0.1
_CLICK_LOUDNESS: Final = -40.0
_ON_BEAT: Final = 0.025  # Seconds a click may be from its beat.
_CLICK_RINGS: Final = 0.1  # Seconds after a click before it may be cut.


@dataclass(frozen=True)
class LeadIn:
    """How a song starts.

    Attributes:
        kind: What comes before the music.
        cut: Seconds into the audio where the music can be cut from.
    """

    kind: Kind
    cut: float


def find_lead_in(
    audio: Samples,
    first_event: float | None,
    half_beats: Sequence[float],
    first_heard: float | None = None,
) -> LeadIn:
    """Work out how a song starts.

    Click sounds differ between charters, so clicks are known by where they
    are: sounds that fall on beats before the first event, dying away between.

    Args:
        audio: The start of the song, from ``audio.look``, past the first event.
        first_event: Seconds to the first note, section or lyric.
        half_beats: Times of every beat and half beat up to it.
        first_heard: Seconds to the first note or lyric, if a section comes before it.
            Silence can be cut up to there.
    """
    if first_heard is None:
        first_heard = first_event
    loud = peaks(audio)
    sounding = np.flatnonzero(loud > QUIET)
    if not len(sounding):
        return LeadIn("silence", first_heard or 0.0)
    limit = first_event if first_event is not None else len(audio) / LOOK
    first = sounding[0] / 100
    if first >= _SHORTEST_SILENCE:
        return LeadIn("silence", float(min(first, limit if first_heard is None else first_heard)))
    if first_event is None or first_event <= 0.3:
        return LeadIn("music", 0.0)

    # A sound starts where it is suddenly louder than the moments before it.
    onsets = [0.0]
    for i in range(4, min(len(loud), int(limit * 100) - 2)):
        if loud[i] > _CLICK_LOUDNESS and loud[i - 3 : i].max() < loud[i] - 12:
            if i / 100 - onsets[-1] > 0.06:
                onsets.append(i / 100)
    beats = np.asarray(half_beats)
    clicks = [t for t in onsets if len(beats) and np.abs(beats - t).min() < _ON_BEAT]
    fades = []  # Whether each sound dies away before the next.
    for a, b in zip(onsets, onsets[1:], strict=False):
        if b - a > 0.08:
            low, high = int(a * 100), int(b * 100)
            fades.append(bool(loud[low + 1 : high].min() < loud[low : low + 4].max() - 15))
    if len(clicks) < 3 or len(clicks) < 0.7 * len(onsets) or sum(fades) <= 0.7 * len(fades):
        return LeadIn("music" if first_event <= 1 else "unclear", 0.0)

    # Cut where it is quietest between the last click and the music.
    after, width = clicks[-1] + _CLICK_RINGS, LOOK // 100
    starts = range(int(after * LOOK), int(limit * LOOK) - width, width // 2)
    if not starts:
        return LeadIn("clicks", limit)
    levels = [level(audio[i : i + width]) for i in starts]
    # The latest of the quiet points, so that no silence is left before the music.
    quiet = max(min(levels) + 1, QUIET)
    latest = max(i for i, loudness in zip(starts, levels, strict=True) if loudness <= quiet)
    return LeadIn("clicks", latest / LOOK)


def trailing_silence(audio: Samples) -> float:
    """Seconds of silence at the end of some audio."""
    sounding = np.flatnonzero(peaks(audio) > QUIET)
    if not len(sounding):
        return len(audio) / LOOK
    return max(len(audio) / LOOK - (sounding[-1] + 1) / 100, 0.0)
