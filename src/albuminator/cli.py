"""The command line: ``albuminator "Album folder"``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from albuminator.project import (
    Analysis,
    Settings,
    analyze,
    build,
    clock,
    preview,
    safe_name,
)
from albuminator.songs import AlbumError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="albuminator",
        description="Join an album's Clone Hero charts into one full album chart.",
    )
    parser.add_argument("folder", type=Path, help="folder with the album's song folders")
    parser.add_argument(
        "--audio", type=Path, metavar="FILE", help="the whole album's audio, to find the songs in"
    )
    parser.add_argument(
        "--song-audio",
        type=Path,
        metavar="FOLDER",
        help="audio files to use in place of the songs' own, matched by name or track number",
    )
    parser.add_argument("-o", "--output", type=Path, metavar="FOLDER", help="folder to make")
    parser.add_argument(
        "--dry-run", action="store_true", help="show what would be made, and write nothing"
    )
    parser.add_argument("--yes", action="store_true", help="replace the output without asking")
    parser.add_argument(
        "--preview",
        type=Path,
        metavar="FOLDER",
        help="write a short clip of every join there, with a metronome",
    )
    parser.add_argument(
        "--keep-lead-ins", action="store_true", help="keep every song's clicks or silence"
    )
    parser.add_argument("--format", choices=("opus", "vorbis"), default="opus")
    parser.add_argument("--bitrate", type=int, default=80, metavar="KBPS", help="default: 80")
    return parser


def report(analysis: Analysis) -> str:
    """The whole plan, for people."""
    lines = [f"{analysis.values['artist']} - {analysis.values['name']}", ""]
    for place, row in enumerate(analysis.rows, start=1):
        state = "NOT FOUND" if row.missing else "REVIEW" if row.review else ""
        start = "-" if row.missing else clock(row.start)
        lines.append(f"{place:3} {start:>8}  {row.name[:38]:38}  {row.transition:22} {state}")
        lines += [f"                 {note}" for note in row.notes]
    if analysis.left_out:
        lines += ["", "Left out:"]
        lines += [f"  - {' - '.join((row.key, *row.notes))}" for row in analysis.left_out]
    worst = max((abs(row.error) for row in analysis.rows), default=0.0)
    lines += ["", f"Length {clock(analysis.seconds)}, sync within {worst * 1e6:.0f} microseconds."]
    if analysis.warnings:
        lines += ["", "Warnings:", *(f"  - {warning}" for warning in analysis.warnings)]
    if analysis.problems:
        lines += ["", "Cannot be built:", *(f"  - {problem}" for problem in analysis.problems)]
    return "\n".join(lines)


def _ask(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command line, and give the exit code."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    wanted = _parser().parse_args(arguments)
    settings = Settings(
        wanted.audio.resolve() if wanted.audio else None,
        wanted.keep_lead_ins,
        wanted.format,
        wanted.bitrate,
        wanted.song_audio.resolve() if wanted.song_audio else None,
    )
    shown = sys.stderr.isatty()

    def progress(share: float, text: str) -> None:
        if shown:
            print(f"\r{share:4.0%} {text[:60]:60}", end="", file=sys.stderr, flush=True)

    try:
        analysis = analyze(wanted.folder.resolve(), settings, progress=progress)
        if shown:
            print("\r" + " " * 70 + "\r", end="", file=sys.stderr)
        print(report(analysis))
        if analysis.problems:
            return 1
        if wanted.preview:
            wanted.preview.mkdir(parents=True, exist_ok=True)
            for i, row in enumerate(analysis.rows):
                preview(analysis, i, wanted.preview / f"{i + 1:02} {safe_name(row.name)}.wav")
            print(f"\nPreviews are in {wanted.preview}")
        if wanted.dry_run:
            return 0
        output = (wanted.output or analysis.output).resolve()
        existing = output.exists() and (not output.is_dir() or any(output.iterdir()))
        if existing and not wanted.yes:
            question = f"\n{output}\nalready exists. Replace its chart, details, images and audio?"
            if not _ask(question):
                print("Nothing was written.")
                return 1
        made = build(analysis, output, replace_existing=existing, progress=progress)
        if shown:
            print("\r" + " " * 70 + "\r", end="", file=sys.stderr)
        print(f"\nMade {made}")
    except AlbumError as error:
        print(f"\n{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Nothing was written.", file=sys.stderr)
        return 130
    return 0
