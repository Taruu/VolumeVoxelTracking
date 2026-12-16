from .common import DEFAULT, METHODS, ROOT, digest, read
from .human import NAMES

SWEEPS = read(ROOT / "configs/sweeps.json")
SCENES = [
    "empty",
    "still",
    "linear",
    "circular",
    "sine",
    "depth",
    "rotate_x",
    "rotate_y",
    "rotate_z",
    "combined",
    "acceleration",
    "stop",
    "reversal",
    "pillar",
    "occlusion",
    "reentry",
    "floor",
    "crossing",
    "touch",
    "mixed",
    "connected",
]
SUITES = [
    "smoke",
    "regression",
    "baseline",
    *SWEEPS,
    "stress",
    "interactions",
    "human",
    "full",
]


def cases(suite):
    if suite == "full":
        for name in SUITES[:-1]:
            for label, options in cases(name):
                yield name + "-" + label, options
    elif suite == "smoke":
        for scene in ["empty", "linear", "still", "mixed"]:
            yield scene, dict(width=320, height=180, seconds=1.5, fps=15, scene=scene)
    elif suite == "baseline":
        for scene in ["linear", "pillar", "still", "empty"]:
            yield scene, dict(width=640, height=360, scene=scene)
        yield "720p", {}
    elif suite == "regression":
        for scene in SCENES:
            yield scene, dict(width=640, height=360, scene=scene)
        for shape in ["sphere", "cylinder", "box"]:
            yield (
                shape,
                dict(
                    width=640,
                    height=360,
                    shape=shape,
                    size=[0.32] * 3,
                    scene="combined",
                ),
            )
        yield (
            "ambiguous",
            dict(
                width=640,
                height=360,
                shape="sphere",
                size=[0.32] * 3,
                texture="uniform",
                scene="rotate_y",
            ),
        )
    elif suite == "human":
        defaults = read(ROOT / "configs/human.json")
        for label, options in defaults["cases"].items():
            yield label, defaults["simulation"] | defaults["tracking"] | options
    elif suite == "stress":
        for count in (1, 3, 6, 10, 20):
            yield (
                f"count-{count}",
                dict(count=count, scene="multi", size=[0.21, 0.2, 0.16]),
            )
        yield "1080p60", dict(width=1920, height=1080, fps=60)
        yield "drift", dict(scene="still", seconds=60)
        yield "cycles", dict(scene="linear", seconds=60)
    elif suite == "interactions":
        for seed in [42, 73, 137]:
            for angle, width, baseline in [
                (45, 640, 0.15),
                (75, 1280, 0.2),
                (90, 960, 0.25),
            ]:
                yield (
                    f"{seed}-{angle}-{width}",
                    dict(
                        seed=seed,
                        width=width,
                        height=width * 9 // 16,
                        baseline=baseline,
                        angle=angle,
                        scene="combined",
                    ),
                )
    else:
        for param, values in SWEEPS[suite].items():
            for value in values:
                args = {param: value}
                if param == "resolution":
                    args = dict(width=value[0], height=value[1])
                yield param + "-" + str(value).replace(" ", ""), args


def expand(suite, config=None, modes=None):
    config = config or {}
    if suite == "human":
        defaults = read(ROOT / "configs/human.json")
        config = {
            **defaults,
            **config,
            "simulation": defaults["simulation"] | config.get("simulation", {}),
            "tracking": defaults["tracking"] | config.get("tracking", {}),
        }
    unknown = set(config) - {"simulation", "tracking", "cases", "modes"}
    if unknown:
        raise ValueError(f"Unknown settings {unknown}")
    if modes is None:
        modes = config.get(
            "modes",
            METHODS
            if suite in ("smoke", "baseline", "regression", "full")
            else ["persistent", "hybrid"],
        )
    if not modes or set(modes) - set(METHODS):
        raise ValueError("Invalid algorithms")
    seen = set()
    for name, args in config["cases"].items() if "cases" in config else cases(suite):
        sim = DEFAULT["simulation"] | config.get("simulation", {})
        tracking = DEFAULT["tracking"] | config.get("tracking", {})
        if set(sim) - set(DEFAULT["simulation"]) or set(tracking) - set(
            DEFAULT["tracking"]
        ):
            raise ValueError("Unknown configuration key")
        for key, value in args.items():
            if key in sim:
                sim[key] = value
            elif key in tracking:
                tracking[key] = value
            else:
                raise ValueError(f"Unknown parameter {key}")
        if sim["scene"] in ("crossing", "touch", "connected", "mixed"):
            sim["count"] = 2
        if sim["scene"].startswith("human_"):
            sim.update(count=len(NAMES), shape="sphere")
        for mode in modes:
            key = digest([sim, tracking, mode])
            if key in seen:
                continue
            seen.add(key)
            yield dict(case=name, simulation=sim, tracking=tracking, mode=mode, key=key)
