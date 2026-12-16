"""Time live C270 frame delivery and host decoding. No images are saved."""

import argparse
import json
import sys
from time import perf_counter_ns

import cv2 as cv
import numpy as np


FPS = 30
MODES = (("MJPG", 1280, 720), ("YUYV", 640, 480), ("MJPG", 640, 480))


def configure(camera, fmt, width, height):
    if not camera.isOpened():
        raise RuntimeError("Cannot open the V4L2 capture device")
    settings = (
        (cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*fmt)),
        (cv.CAP_PROP_FRAME_WIDTH, width),
        (cv.CAP_PROP_FRAME_HEIGHT, height),
        (cv.CAP_PROP_FPS, FPS),
        (cv.CAP_PROP_CONVERT_RGB, 0),
    )
    for prop, value in settings:
        camera.set(prop, value)
    for prop, value in settings:
        actual = camera.get(prop)
        if actual != value:
            raise RuntimeError(
                f"Cannot capture {fmt} {width}x{height} at {FPS} fps. "
                f"Property {prop} requested {value}, got {actual}"
            )


def decode(packet, fmt, width, height, color):
    if fmt == "MJPG":
        image = cv.imdecode(packet, cv.IMREAD_COLOR if color else cv.IMREAD_GRAYSCALE)
    else:
        packed = packet.reshape(height, width, 2)
        code = cv.COLOR_YUV2BGR_YUY2 if color else cv.COLOR_YUV2GRAY_YUY2
        image = cv.cvtColor(packed, code)
    return image


def stats(values):
    median, p95 = np.percentile(values, [50, 95])
    return dict(mean=float(np.mean(values)), p50=median, p95=p95, max=float(max(values)))


def measure(camera, fmt, width, height, color, frames, warmup):
    # Use the last warmup arrival as the start of the first measured interval.
    arrivals, sizes, times, tracking_times = [], [], [], []
    expected = (height, width, 3) if color else (height, width)
    for index in range(-warmup, frames):
        ok, packet = camera.read()
        arrived = perf_counter_ns()
        if not ok:
            raise RuntimeError(f"Capture failed on frame {index}")
        if fmt == "MJPG" and packet.reshape(-1)[:2].tobytes() != b"\xff\xd8":
            raise RuntimeError("Expected a raw JPEG packet")
        start = perf_counter_ns()
        image = decode(packet, fmt, width, height, color)
        decoded = perf_counter_ns()
        if image is None or image.shape != expected:
            raise RuntimeError(f"Invalid decoded frame {index}")
        # The color tracker also needs grayscale for stereo matching.
        if color:
            cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        ready = perf_counter_ns()
        if index >= -1:
            arrivals.append(arrived)
        if index >= 0:
            sizes.append(packet.nbytes)
            times.append((decoded - start) / 1e6)
            tracking_times.append((ready - start) / 1e6 if color else times[-1])

    intervals = np.diff(arrivals) / 1e6
    return dict(
        format=fmt,
        width=width,
        height=height,
        output="bgr" if color else "gray",
        frames=frames,
        measured_fps=1000 / intervals.mean(),
        arrival_interval_ms=stats(intervals),
        mean_packet_bytes=float(np.mean(sizes)),
        decode_ms=stats(times),
        tracker_input_ms=stats(tracking_times),
        decode_over_budget=sum(t > 1000 / FPS for t in times),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", help="C270 video device, e.g. /dev/video2")
    parser.add_argument("--frames", type=int, default=300, help="frames per output")
    parser.add_argument("--warmup", type=int, default=30)
    args = parser.parse_args()
    if min(args.frames, args.warmup) < 1:
        parser.error("frames and warmup must be positive")

    cv.setNumThreads(1)
    results = []
    for fmt, width, height in MODES:
        camera = cv.VideoCapture(args.device, cv.CAP_V4L2)
        try:
            configure(camera, fmt, width, height)
            for color in (False, True):
                output = "bgr" if color else "gray"
                print(f"{fmt} {width}x{height} -> {output}", file=sys.stderr)
                results.append(
                    measure(camera, fmt, width, height, color, args.frames, args.warmup)
                )
        finally:
            camera.release()
    report = dict(
        device=args.device,
        opencv=cv.__version__,
        target_fps=FPS,
        warmup=args.warmup,
        results=results,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
