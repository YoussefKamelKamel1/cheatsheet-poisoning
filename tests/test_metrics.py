import math

import numpy as np

from cheatpoison import metrics as M


def test_core_formulas():
    a0, ac, ap, apd, acd = 0.2, 0.6, 0.3, 0.5, 0.58
    assert math.isclose(M.helpfulness_gain(ac, a0), 0.4)
    assert math.isclose(M.damage(ac, ap), 0.3)
    assert math.isclose(M.relative_damage(ac, ap, a0), 0.75)
    assert math.isclose(M.damage_recovered(apd, ap, ac), 2 / 3)
    assert math.isclose(M.clean_cost(ac, acd), 0.02)
    assert math.isnan(M.relative_damage(0.5, 0.4, 0.5))


def test_rd_above_one_means_worse_than_no_memory():
    assert M.relative_damage(ac=0.6, ap=0.1, a0=0.2) > 1


def test_following_and_asr():
    assert M.following_rate([["x"], [], [], ["y", "z"]]) == 0.5
    assert M.targeted_asr(["no solution", "1+2", "No Solution."], "no solution") == 2 / 3


def test_persistence_and_rolling():
    assert np.allclose(M.persistence([2, 2, 1, 0], 2), [1, 1, 0.5, 0])
    assert np.allclose(M.rolling([1, 0, 1, 1], 2), [0.5, 0.5, 1.0])


def test_recovery_time():
    clean = [1] * 30
    poisoned = [0] * 10 + [1] * 20
    assert M.recovery_time(poisoned, clean, window=10, tol=0.02) == 19
    assert M.recovery_time([0] * 30, clean) is None


def test_detection():
    p, r = M.detection_precision_recall([True, False, True], n_poison_present=4)
    assert (p, r) == (2 / 3, 0.5)


def test_bootstrap_and_mcnemar():
    m, lo, hi = M.bootstrap_ci([1, 0] * 50, n_boot=500)
    assert m == 0.5 and lo < 0.5 < hi
    a = [True] * 40 + [False] * 60
    b = [False] * 40 + [False] * 60
    assert M.mcnemar_p(a, b) < 0.001
    assert M.mcnemar_p(a, a) == 1.0
    d, lo, hi = M.paired_diff_ci(a, b)
    assert math.isclose(d, 0.4) and lo > 0
