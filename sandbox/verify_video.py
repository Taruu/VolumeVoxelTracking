"""Verify a chaptered 1080p30 test video against its CSV and decode every frame."""

import argparse
import csv
import json
import subprocess
from pathlib import Path


def verify(root):
    path = root / "demo.mp4"
    with (root / "chapters.csv").open(newline="") as stream:
        index = list(csv.DictReader(stream))
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_chapters",
                "-show_streams",
                "-show_packets",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_frames:packet=pts_time:chapter=start_time,end_time:chapter_tags=title",
                "-of",
                "json",
                path,
            ]
        )
    )
    video = probe["streams"][0]
    if (video["width"], video["height"], video["avg_frame_rate"]) != (1920, 1080, "30/1"):
        raise ValueError(f"{path} expected 1920 × 1080 at 30 Hz")
    times = sorted(float(packet["pts_time"]) for packet in probe["packets"])
    if len(times) != int(video["nb_frames"]) or any(
        abs(t - i / 30) > 1e-5 for i, t in enumerate(times)
    ):
        raise ValueError(f"{path} irregular frame timestamps")
    end = 0.0
    for expected, chapter in zip(index, probe["chapters"], strict=True):
        start = float(chapter["start_time"])
        if (
            abs(start - end) > 0.001
            or abs(start - float(expected["start_s"])) > 0.001
            or chapter["tags"]["title"] != expected["trial"] + "   " + expected["name"]
        ):
            raise ValueError(f"{path} unexpected chapter {chapter}")
        end = float(chapter["end_time"])
    if not index or abs(end - len(times) / 30) > 0.001:
        raise ValueError(f"{path} chapters do not cover the movie")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0", "-f", "null", "-"],
        check=True,
    )
    print(f"Verified {path}  /  {len(index)} chapters  /  {len(times)} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
