import argparse
from pathlib import Path

from .common import METHODS, ROOT
from .runner import compare, run
from .suites import SUITES


def main():
    from .mocap_bench import arguments

    parser = argparse.ArgumentParser(description="VolumeVoxelTracking experiments")
    sub = parser.add_subparsers(required=True)
    arguments(sub.add_parser("mocap", help="Five lower-body trackers on CMU motion at 720p30"))
    p = sub.add_parser("run")
    p.add_argument("--suite", choices=SUITES, default="smoke")
    p.add_argument("--config", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/cache")
    p.add_argument("--cache-gb", type=float, default=8)
    p.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    p.add_argument("--cases", nargs="+")
    p.add_argument("--modes", nargs="+", choices=METHODS)
    for opt in ("resume", "list", "strict", "strict-core","video"):
        p.add_argument("--" + opt, action="store_true")
    p.set_defaults(func=run)
    q = sub.add_parser("compare")
    q.add_argument("--before", type=Path, required=True)
    q.add_argument("--after", type=Path, required=True)
    q.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
