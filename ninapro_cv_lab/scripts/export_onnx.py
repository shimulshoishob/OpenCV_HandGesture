"""Convert a saved scikit-learn / LightGBM (joblib) or PyTorch model to ONNX variants.

    python scripts/export_onnx.py model.joblib --features 94
    python scripts/export_onnx.py net.pt --shape 1,94,8 --out exported/model.onnx

Only load files you trust: unpickling a model can run arbitrary code.
PyTorch files must hold a whole module (torch.save(model, path)).
"""

import argparse
from pathlib import Path

from ninapro_cv_lab.models import export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--features", type=int, help="input width for sklearn / LightGBM")
    parser.add_argument("--shape", help="comma separated input shape for PyTorch")
    args = parser.parse_args()
    out = args.out or args.source.with_suffix(".onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.source.suffix in (".pt", ".pth"):
        if not args.shape:
            parser.error("--shape is required for PyTorch models")
        import torch
        module = torch.load(args.source, map_location="cpu", weights_only=False)
        export.export_torch(module, tuple(int(v) for v in args.shape.split(",")), out)
    else:
        if not args.features:
            parser.error("--features is required for sklearn / LightGBM models")
        import joblib
        model = joblib.load(args.source)
        is_lgbm = type(model).__module__.startswith("lightgbm")
        (export.export_lightgbm if is_lgbm else export.export_sklearn)(model, args.features, out)
    for name, path in export.make_variants(out).items():
        print(f"{name}: {path} ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
