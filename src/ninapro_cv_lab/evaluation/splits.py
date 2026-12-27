"""Leak-aware train/val/test splits over grouped samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPLIT_KINDS = ("repetition", "session", "subject", "loso", "random")


@dataclass
class Groups:
    """Per-sample provenance arrays of equal length."""

    subject: np.ndarray
    session: np.ndarray
    repetition: np.ndarray

    def __len__(self) -> int:
        return len(self.subject)


@dataclass
class Split:
    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _by_values(name: str, values: np.ndarray, val: set, test: set) -> Split:
    is_test = np.isin(values, list(test))
    is_val = np.isin(values, list(val)) & ~is_test
    return Split(name, np.flatnonzero(~is_test & ~is_val), np.flatnonzero(is_val), np.flatnonzero(is_test))


def make_splits(groups: Groups, kind: str, test_reps: tuple[int, ...] = (2, 5),
                val_reps: tuple[int, ...] = (), seed: int = 0) -> list[Split]:
    """Return one split, or one per held-out subject for ``loso``.

    ``random`` mixes neighbouring frames between train and test; its scores are
    optimistic and are only meant as an upper bound.
    """
    rng = np.random.default_rng(seed)
    if kind == "random":
        order = rng.permutation(len(groups))
        a, b = int(0.7 * len(order)), int(0.8 * len(order))
        return [Split("random (leaky)", order[:a], order[a:b], order[b:])]
    if kind == "repetition":
        reps = sorted(set(groups.repetition.tolist()))
        test = [r for r in test_reps if r in reps] or reps[-1:]
        if len(reps) <= len(test):
            raise ValueError("Repetition split needs at least 2 recorded repetitions")
        return [_by_values("repetition-wise", groups.repetition, set(val_reps), set(test))]
    if kind in ("session", "subject", "loso"):
        values = groups.session if kind == "session" else groups.subject
        unique = sorted(set(values.tolist()))
        noun = "session" if kind == "session" else "subject"
        if len(unique) < 2:
            raise ValueError(f"{noun.title()}-wise split needs at least 2 {noun}s; found {len(unique)}")
        if kind == "loso":
            return [_by_values(f"LOSO test={u}", values, set(), {u}) for u in unique]
        order = [unique[i] for i in rng.permutation(len(unique))]
        n_test = max(1, round(0.2 * len(unique)))
        val = set(order[n_test:n_test + 1]) if len(unique) >= 3 else set()
        return [_by_values(f"{noun}-wise", values, val, set(order[:n_test]))]
    raise ValueError(f"Unknown split kind: {kind}")


def leakage(groups: Groups, split: Split, kind: str) -> set:
    """Group identities present in both train and test (empty when leak-free)."""
    if kind == "random":
        key = list(zip(groups.session.tolist(), groups.repetition.tolist()))
    elif kind == "repetition":
        key = groups.repetition.tolist()
    elif kind == "session":
        key = groups.session.tolist()
    else:
        key = groups.subject.tolist()
    held_out = {key[i] for i in split.test} | {key[i] for i in split.val}
    return {key[i] for i in split.train} & held_out
