"""Consolidate the legacy and paired trials without counting alternate scores twice."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import ROOT, read
from .evaluation import predictions
from .paired import BINARY
from .performance import core_limits
from .runner import fingerprint
from .sphere_bench import write_table
from .sphere_cases import CACHE


def jobs(folder):
    for suite in sorted(folder.glob("*/results.json")):
        m = read(suite.parent / "manifest.json")
        if not m["complete"]:
            raise ValueError("Incomplete legacy suite")
        for r in read(suite):
            yield (
                suite.parent.name,
                r["case"],
                r["mode"],
                suite.parent / r["key"],
                CACHE / r["dataset"],
                r["mode"],
                m["binary_hash"],
                False,
            )
    for rate in [18, 30]:
        for group in ["paired", "focused"]:
            path = ROOT / f"runs/{group}-{rate}"
            meta = read(path / "manifest.json")
            if not meta["complete"]:
                raise ValueError("Incomplete motion suite")
            for r in meta["results"]:
                if r["role_count"] == 8:
                    continue
                work = path / r["mode"] / r["layout"] / r["motion"]
                case = read(work / "case.json")
                yield (
                    path.name,
                    r["layout"] + "/" + r["motion"],
                    r["mode"],
                    work,
                    CACHE / case["dataset"],
                    "persistent",
                    case["engine"],
                    True,
                )


def consolidate(folder, recheck):
    rows = []
    repeated = []
    for suite, case, mode, work, source, algorithm, engine, body in jobs(folder):
        rig = read(source / "input/rig.json")

        def timing(path):
            values = predictions(path)
            if len(values) != rig["frames"]:
                raise ValueError(f"Truncated {path}")
            live = (
                [r for r in values if r["t"] >= 0.4]
                if body
                else values[rig["background"] :]
            )
            return dict(
                frames=len(live),
                **core_limits([r["algorithm_ms"] for r in live]),
                late=sum(r["total_ms"] > 1000 / rig["fps"] for r in live),
            )

        row = dict(
            suite=suite,
            case=case,
            mode=mode,
            fps=rig["fps"],
            engine=engine,
            **timing(work / "predictions.jsonl"),
        )
        rows.append(row)
        if recheck and not row["core_pass"]:
            print("Rechecking", suite, case, mode, flush=True)
            with TemporaryDirectory() as tmp:
                out = Path(tmp) / "predictions.jsonl"
                subprocess.run(
                    [BINARY, source / "input", work / "tracking.json", algorithm, out],
                    check=True,
                )
                repeated.append(row | dict(engine=fingerprint(BINARY), **timing(out)))
    write_table(folder / "timing.csv", rows)
    if repeated:
        write_table(folder / "isolated.csv", repeated)
    print(
        f"{len(rows)} distinct trials, {sum(not r['core_pass'] for r in rows)} exceeded limits."
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "runs/perf-v2")
    p.add_argument("--recheck", action="store_true")
    args = p.parse_args()
    consolidate(args.out, args.recheck)
