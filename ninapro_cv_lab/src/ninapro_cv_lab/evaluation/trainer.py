"""One-click split, train, evaluate, export and benchmark."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Profile
from ..core.profiler import summarize
from ..models import export
from ..models.runtime import OnnxModel, available_providers
from ..vision.features import FeatureConfig
from . import metrics, plots
from .dataset import Dataset, load_dataset
from .splits import leakage, make_splits

MODEL_KINDS = ("mlp", "lightgbm", "cnn1d", "tcn", "image_mobilenet_v3", "image_efficientnet")
TEMPORAL = {"cnn1d", "tcn"}
Log = Callable[[str], None]


@dataclass
class TrainConfig:
    kind: str = "mlp"
    split: str = "repetition"
    test_reps: tuple[int, ...] = (2, 5)
    window: int = 8
    epochs: int = 30
    pretrained: bool = False
    seed: int = 0
    features: FeatureConfig = field(default_factory=FeatureConfig)


class _Fitted:
    """A trained model plus its ONNX exporter."""

    def __init__(self, predict: Callable, save: Callable[[Path], Path]) -> None:
        self.predict = predict
        self.save = save


def _fit_mlp(x, y, x_val, y_val, classes, config, log) -> _Fitted:
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(128, 64), alpha=1e-3, batch_size=min(128, len(x)), max_iter=200,
        early_stopping=False, random_state=config.seed))
    model.fit(x, y)
    return _Fitted(model.predict, lambda path: export.export_sklearn(model, x.shape[1], path))


def _fit_lightgbm(x, y, x_val, y_val, classes, config, log) -> _Fitted:
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(n_estimators=120, num_leaves=31, learning_rate=0.08, subsample=0.8,
                           colsample_bytree=0.8, random_state=config.seed, verbose=-1)
    model.fit(x, y)
    return _Fitted(lambda a: model.predict(a), lambda path: export.export_lightgbm(model, x.shape[1], path))


def _fit_torch(x, y, x_val, y_val, classes, config, log) -> _Fitted:
    import torch
    from ..models import torch_nets
    from ..models.image_backbone import build_backbone

    torch.manual_seed(config.seed)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if config.kind in TEMPORAL:
        net = {"cnn1d": torch_nets.CNN1D, "tcn": torch_nets.TCN}[config.kind](x.shape[1], classes)
    else:
        net = build_backbone(config.kind, classes, config.pretrained)
    net.to(device)
    counts = np.bincount(y, minlength=classes).astype(np.float32)
    weights = torch.tensor(len(y) / (classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3 if config.kind in TEMPORAL else 3e-4)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    batch = 64 if config.kind in TEMPORAL else 16

    def predict(a: np.ndarray) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            return np.concatenate([net(torch.from_numpy(a[i:i + batch]).to(device)).argmax(1).cpu().numpy()
                                   for i in range(0, len(a), batch)])

    best, best_state = -1.0, None
    for epoch in range(config.epochs):
        net.train()
        order = torch.randperm(len(xt))
        total = 0.0
        for i in range(0, len(order), batch):
            index = order[i:i + batch]
            if len(index) < 2:
                continue
            optimiser.zero_grad()
            loss = loss_fn(net(xt[index].to(device)), yt[index].to(device))
            loss.backward()
            optimiser.step()
            total += loss.item() * len(index)
        message = f"epoch {epoch + 1}/{config.epochs} loss {total / len(xt):.4f}"
        if len(x_val):
            score = float((predict(x_val) == y_val).mean())
            message += f" val_acc {score:.3f}"
            if score > best:
                best, best_state = score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        log(message)
    if best_state:
        net.load_state_dict(best_state)

    def save(path: Path) -> Path:
        predict_device_net = net.cpu()
        out = export.export_torch(predict_device_net, (1, *x.shape[1:]), path)
        net.to(device)
        return out

    return _Fitted(predict, save)


_FITTERS = {"mlp": _fit_mlp, "lightgbm": _fit_lightgbm, "cnn1d": _fit_torch, "tcn": _fit_torch,
            "image_mobilenet_v3": _fit_torch, "image_efficientnet": _fit_torch}


def benchmark_model(path: Path, provider: str, runs: int = 300) -> np.ndarray:
    model = OnnxModel(path, provider)
    x = np.random.default_rng(0).standard_normal(model.shape).astype(np.float32)
    times = np.empty(runs)
    for i in range(runs):
        start = time.perf_counter_ns()
        model(x)
        times[i] = (time.perf_counter_ns() - start) / 1e6
    return times


def _fit_split(data: Dataset, split, classes: int, config: TrainConfig, log: Log):
    present = np.unique(data.y[split.train])
    if len(present) < 2:
        raise ValueError(f"{split.name}: training data contains fewer than two classes")
    missing = set(np.unique(data.y)) - set(present)
    if missing:
        raise ValueError(f"{split.name}: classes {sorted(missing)} are absent from the training fold")
    # Gestures never recorded get no output; remap to a dense label space.
    dense = {c: i for i, c in enumerate(present)}
    encode = np.vectorize(dense.get)
    y_train = encode(data.y[split.train]).astype(np.int64)
    val = split.val[np.isin(data.y[split.val], present)]
    y_val = encode(data.y[val]).astype(np.int64) if len(val) else np.empty(0, np.int64)
    fitted = _FITTERS[config.kind](data.x[split.train], y_train, data.x[val], y_val,
                                   len(present), config, log)
    predicted = present[fitted.predict(data.x[split.test]).astype(int)]
    return fitted, present, predicted


def train(sessions: list[Path], profile: Profile, config: TrainConfig, models_dir: Path,
          log: Log = print) -> Path:
    """Train on recorded sessions and write a self-contained model bundle.

    For LOSO the reported metrics pool every held-out fold and the exported model
    is refitted on all subjects.
    """
    image = config.kind.startswith("image_")
    window = config.window if config.kind in TEMPORAL else 1
    features = config.features
    log(f"Loading {len(sessions)} session(s)...")
    data = load_dataset(sessions, profile, features, window, image, stride=3 if image else 1)
    log(f"{len(data.y)} labelled frames, {len(np.unique(data.y))} classes")
    splits = make_splits(data.groups, config.split, config.test_reps, seed=config.seed)
    n = len(profile.gestures)
    cm = np.zeros((n, n), np.int64)
    folds = []
    for split in splits:
        if config.split != "random" and leakage(data.groups, split, config.split):
            raise RuntimeError(f"Leakage detected in {split.name}")
        if not len(split.test):
            raise ValueError(f"{split.name}: empty test fold")
        log(f"{split.name}: train {len(split.train)} / val {len(split.val)} / test {len(split.test)}")
        fitted, present, predicted = _fit_split(data, split, n, config, log)
        fold_cm = metrics.confusion_matrix(data.y[split.test], predicted, n)
        cm += fold_cm
        folds.append({"fold": split.name, "accuracy": float((predicted == data.y[split.test]).mean()),
                      "macro_f1": metrics.report(fold_cm, profile.names)["macro_f1"]})
    if config.split == "loso":
        log("Refitting the exported model on all subjects...")
        from .splits import Split
        everything = Split("all", np.arange(len(data.y)), np.empty(0, int), np.arange(len(data.y)))
        fitted, present, _ = _fit_split(data, everything, n, config, log)

    name = f"{config.kind}_{profile.key}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = models_dir / name
    out.mkdir(parents=True)
    log("Exporting ONNX (fp32 / fp16 / int8)...")
    variants = export.make_variants(fitted.save(out / "model.onnx"))
    result = metrics.report(cm, profile.names)
    latency, samples = [], {}
    for variant, path in variants.items():
        for provider in available_providers():
            try:
                times = benchmark_model(path, provider)
            except Exception as error:
                log(f"{variant}/{provider} skipped: {error}")
                continue
            used = OnnxModel(path, provider).provider
            if used != provider:
                continue
            label = f"{variant} {provider.replace('ExecutionProvider', '')}"
            samples[label] = times
            latency.append({"model": config.kind, "variant": variant, "provider": provider,
                            "size_kb": round(path.stat().st_size / 1024, 1), **summarize(times)})
    meta = {"kind": config.kind, "class_keys": [profile.gestures[i].key for i in present],
            "class_ids": [profile.gestures[i].id for i in present], "features": features.model_dump(),
            "window": window, "profile": profile.key, "split": config.split, "seed": config.seed,
            "sessions": [str(s) for s in sessions]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    summary = {**result, "split": config.split, "folds": folds, "latency": latency,
               "confusion_matrix": cm.tolist()}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    figures = out / "figures"
    plots.confusion_figure(cm, profile.names, figures)
    plots.f1_figure(result["per_class"], figures)
    plots.latency_figures(samples, figures)
    fps_points = [(f"{r['variant']} {r['provider'][:-17]}", 1000 / r["p50"], result["accuracy"]) for r in latency]
    plots.fps_accuracy_figure(fps_points, figures)
    metrics.write_csv(out / "per_class.csv", result["per_class"])
    metrics.write_csv(out / "latency.csv", latency)
    metrics.write_csv(out / "folds.csv", folds)
    log(f"Accuracy {result['accuracy']:.3f}  macro-F1 {result['macro_f1']:.3f}  -> {out.name}")
    return out


def compare_models(models_dir: Path) -> list[dict]:
    """One row per trained bundle (fp32, fastest provider)."""
    rows = []
    for path in sorted(models_dir.glob("*/metrics.json")):
        data = json.loads(path.read_text())
        fp32 = [r for r in data["latency"] if r["variant"] == "fp32"]
        best = min(fp32, key=lambda r: r["p50"]) if fp32 else {}
        rows.append({"model": path.parent.name, "split": data["split"], "accuracy": round(data["accuracy"], 4),
                     "macro_f1": round(data["macro_f1"], 4), "p50_ms": round(best.get("p50", 0), 3),
                     "p95_ms": round(best.get("p95", 0), 3),
                     "provider": best.get("provider", "").replace("ExecutionProvider", "")})
    return rows
