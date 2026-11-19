import numpy as np
import pytest

from loyal import mechanisms as m


def _dirichlet(rng, n=5):
    return rng.dirichlet(np.ones(n))


def _brute_nash(rb, rs, grid=41):
    """Brute force over a coarse grid plus the greedy path, for checking the exact solver."""
    best, best_x = -np.inf, None
    rng = np.random.default_rng(0)
    for _ in range(20000):
        x = rng.random(5)
        val = m.nash_product(x, rb, rs)
        if val > best:
            best, best_x = val, x
    return best, best_x


def test_utilities_are_complementary_per_issue():
    wb = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
    ws = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    x = np.ones(5)
    ub, us = m.utilities(x, wb, ws)
    assert ub == pytest.approx(m.HI)
    assert us == pytest.approx(m.LO)


def test_nash_exact_beats_random_search():
    rng = np.random.default_rng(1)
    for _ in range(25):
        rb, rs = _dirichlet(rng), _dirichlet(rng)
        x = m.nash(rb, rs)
        brute, _ = _brute_nash(rb, rs)
        assert m.nash_product(x, rb, rs) >= brute - 1e-9


def test_nash_splits_at_most_one_issue():
    rng = np.random.default_rng(2)
    for _ in range(50):
        x = m.nash(_dirichlet(rng), _dirichlet(rng))
        interior = np.sum((x > 1e-9) & (x < 1 - 1e-9))
        assert interior <= 1


def test_coop_gives_equal_reported_utilities():
    rng = np.random.default_rng(3)
    for _ in range(50):
        rb, rs = _dirichlet(rng), _dirichlet(rng)
        x = m.coop(rb, rs, clip=False)
        ub, us = m.utilities(x, rb, rs, lo=0.0, hi=1.0)
        assert ub == pytest.approx(us, abs=1e-12)


def test_efficiency_of_nash_with_true_reports_is_high():
    rng = np.random.default_rng(4)
    effs = []
    for _ in range(200):
        wb, ws = _dirichlet(rng), _dirichlet(rng)
        ub, us = m.utilities(m.nash(wb, ws), wb, ws)
        effs.append((ub + us) / m.max_joint(wb, ws))
    assert 0.97 < np.mean(effs) <= 1.0


def test_best_response_never_worse_than_truth():
    rng = np.random.default_rng(5)
    for _ in range(10):
        wb, ws = _dirichlet(rng), _dirichlet(rng)
        truthful = m.utilities(m.nash(wb, ws), wb, ws)[0]
        report, best = m.best_response(wb, ws, seed=0, n_candidates=4000)
        assert best >= truthful - 1e-12
        assert report.sum() == pytest.approx(1.0)
        assert m.utilities(m.nash(report, ws), wb, ws)[0] == pytest.approx(best)


def test_normalize_report_handles_zeros():
    r = m.normalize_report(np.array([1.0, 0.0, 0.0, 0.0, 0.0]))
    assert r.sum() == pytest.approx(1.0)
    assert np.all(r > 0)


def test_nash_batch_matches_scalar():
    rng = np.random.default_rng(6)
    rb = rng.dirichlet(np.full(5, 0.5), size=300)
    rs = _dirichlet(rng)
    xb = m.nash_batch(rb, rs)
    for i in range(300):
        assert xb[i] == pytest.approx(m.nash(rb[i], rs), abs=1e-9)


def test_nash_is_symmetric_in_roles():
    rng = np.random.default_rng(7)
    for _ in range(50):
        rb, rs = _dirichlet(rng), _dirichlet(rng)
        assert m.nash(rb, rs) == pytest.approx(1.0 - m.nash(rs, rb), abs=1e-9)


def test_blind_best_response_against_one_report_matches_full_info():
    rng = np.random.default_rng(8)
    wb, ws = _dirichlet(rng), _dirichlet(rng)
    r1, v1 = m.best_response(wb, ws, seed=1, n_candidates=4000)
    r2, v2 = m.best_response_blind(wb, ws[None, :], seed=1, n_candidates=4000)
    assert v1 == pytest.approx(v2)
