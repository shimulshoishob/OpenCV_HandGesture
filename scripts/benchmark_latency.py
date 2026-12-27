"""Headless latency benchmark.

    python scripts/benchmark_latency.py --image hand.jpg --runs 200
    python scripts/benchmark_latency.py --pipeline 10     # end-to-end, synthetic camera
"""

import argparse
import time
from pathlib import Path

from ninapro_cv_lab.config import AppConfig, ProfileLibrary
from ninapro_cv_lab.evaluation.benchmark import run_benchmark


def pipeline_benchmark(config, profile, model: str, seconds: float) -> None:
    """Threaded pipeline with the synthetic source (landmarks precomputed, no detector)."""
    from ninapro_cv_lab.capture.manager import CameraManager
    from ninapro_cv_lab.core.clock import now_ns
    from ninapro_cv_lab.core.pipeline import Pipeline

    pipeline = Pipeline(config, profile, CameraManager())
    pipeline.set_model(model, profile)
    pipeline.start()
    end = time.time() + seconds
    while time.time() < end:
        result = pipeline.output.get(timeout=0.5)
        if result:
            pipeline.profiler.add("e2e", (now_ns() - result.frame.t_capture_ns) / 1e6)
    pipeline.stop()
    for stage, s in pipeline.profiler.summary().items():
        print(f"{stage:10s} p50 {s['p50']:7.3f}  p95 {s['p95']:7.3f}  p99 {s['p99']:7.3f} ms  n={s['n']}")
    print(f"dropped stale frames: {pipeline.dropped}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default="quick")
    parser.add_argument("--model", default="demo")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("exports/benchmarks/cli"))
    parser.add_argument("--pipeline", type=float, metavar="SECONDS")
    args = parser.parse_args()
    config = AppConfig.load()
    profile = ProfileLibrary().get(args.profile)
    if args.pipeline:
        pipeline_benchmark(config, profile, args.model, args.pipeline)
    else:
        run_benchmark(config, profile, args.out, args.model, args.image, args.runs)


if __name__ == "__main__":
    main()
