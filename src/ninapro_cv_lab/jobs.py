"""Heavy jobs run in a child process so the UI and its native libraries stay isolated.

    python -m ninapro_cv_lab.jobs train '<json>'
    python -m ninapro_cv_lab.jobs bench '<json>'
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import AppConfig, ProfileLibrary


def main() -> None:
    command, args = sys.argv[1], json.loads(sys.argv[2])
    config = AppConfig.model_validate(args["config"])    # the UI's live settings
    profile = ProfileLibrary().get(args["profile"])
    log = lambda text: print(text, flush=True)
    try:
        if command == "train":
            from .evaluation.trainer import TrainConfig, train
            options = args["options"]
            options["test_reps"] = tuple(options.get("test_reps", (2, 5)))
            from .vision.features import FeatureConfig
            options["features"] = FeatureConfig(**options.get("features", {}))
            out = train([Path(p) for p in args["sessions"]], profile, TrainConfig(**options),
                        config.paths.resolve("models"), log)
            log(f"RESULT {out}")
        else:
            from .evaluation.benchmark import run_benchmark
            out = config.paths.resolve("exports") / "benchmarks" / args["name"]
            run_benchmark(config, profile, out, args["model"],
                          Path(args["image"]) if args.get("image") else None, args["runs"],
                          [tuple(r) for r in args["resolutions"]], log)
            log(f"RESULT {out}")
    except Exception as error:
        log(f"ERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
