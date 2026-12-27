import numpy as np
import pytest

from ninapro_cv_lab.evaluation.splits import Groups, leakage, make_splits


def groups():
    subject = np.repeat(["a", "b", "c", "d", "e"], 60)
    session = np.repeat([f"s{i}" for i in range(10)], 30)
    repetition = np.tile(np.repeat(np.arange(1, 7), 5), 10)
    return Groups(subject, session, repetition)


@pytest.mark.parametrize("kind", ["repetition", "session", "subject", "loso"])
def test_group_splits_do_not_leak(kind):
    data = groups()
    splits = make_splits(data, kind)
    assert len(splits) == (5 if kind == "loso" else 1)
    for split in splits:
        assert len(split.train) and len(split.test)
        assert not leakage(data, split, kind)
        assert not set(split.train) & set(split.test)


def test_random_split_is_reported_as_leaky():
    data = groups()
    assert leakage(data, make_splits(data, "random")[0], "random")


def test_subject_split_needs_two_subjects():
    data = Groups(np.array(["a"] * 4), np.array(["s"] * 4), np.arange(4))
    with pytest.raises(ValueError):
        make_splits(data, "loso")
