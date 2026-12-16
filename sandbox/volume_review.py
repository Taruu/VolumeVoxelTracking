"""A local chapter selector for short recordings in the volume benchmark."""

from html import escape
from pathlib import Path

from .common import read
from .voxel_scenes import FPS


def review(root):
    m = read(root / "manifest.json")
    inputs = read(Path(m["source"]) / "manifest.json")["inputs"]
    rows = []
    for case, chapter in zip(m["cases"], m["chapters"], strict=True):
        name = case["name"]
        source = inputs[name]
        start = chapter["start_s"]
        end = start + case["frames"] / FPS
        body = case.get("body_within10_pct")
        region = "—" if body is None else f"{body:.1f}%"
        warning = " • model warning" if case["model_pass"] is False else ""
        offset = f' • source {source["start_s"]:.2f} s' if case["family"] == "cmu" else ""
        rows.append(
            f'<button data-start="{start}" data-end="{end:.3f}">'
            f'<span><b>{escape(name)}</b> {escape(chapter["name"])}'
            f'<small>{int(start//60)}:{start%60:04.1f}{offset}{warning}</small></span>'
            f'<strong>{case["patch_within10_pct"]:.1f}%</strong><strong>{region}</strong></button>'
        )
    page = Path(__file__).with_name("volume_review.html").read_text()
    (root / "review.html").write_text(page.replace("<!-- chapters -->", "\n".join(rows)))
