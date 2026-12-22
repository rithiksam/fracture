import numpy as np
import pytest

from fracture.search import AdaptiveSearch, ExhaustiveSearch, build_search, solve


def test_monotonic_threshold_is_found_within_resolution():
    for true in np.linspace(0.03, 0.97, 40):
        out = solve(AdaptiveSearch(), lambda s, t=true: 0.2 + (s - t) * 1.5, 0.2)
        assert out.status == "broke"
        assert 0 <= out.breaking_point - true <= 0.025 + 1e-9
        assert out.intact_until <= true


def test_a_model_that_never_fails_is_held_not_broken():
    out = solve(AdaptiveSearch(), lambda s: 0.1 * s, 0.2)
    assert (out.status, out.breaking_point, out.intact_until) == ("held", None, 1.0)
    assert out.evaluations == 5  # a flat curve gives no reason to look further


def bump(center: float, width: float, height: float):
    return lambda s: height * max(0.0, 1 - abs(s - center) / width)


def test_early_failure_is_found_where_bisection_misses_it():
    """Breaks around 0.3, recovers, then breaks for good above 0.85."""
    curve = lambda s: max(bump(0.3, 0.14, 0.5)(s), 3 * (s - 0.8))  # noqa: E731
    low, high = 0.0, 1.0
    while high - low > 0.025:
        middle = (low + high) / 2
        low, high = (low, middle) if curve(middle) > 0.2 else (middle, high)
    assert high > 0.8  # textbook bisection reports the late threshold

    out = solve(AdaptiveSearch(), curve, 0.2)
    truth = 0.3 - 0.14 * (1 - 0.2 / 0.5)
    assert out.breaking_point == pytest.approx(truth, abs=0.026)
    assert out.recoveries and out.recoveries[0][0] > 0.3


def test_suspicion_rises_with_the_slope():
    """A hidden peak between two passing levels is found when the curve is seen to be steep."""
    curve = lambda s: max(bump(0.5, 0.12, 0.6)(s), 0.16 * (s > 0.3), 4 * (s - 0.9))  # noqa: E731
    out = solve(AdaptiveSearch(), curve, 0.2)
    assert out.breaking_point < 0.5


def test_budget_is_respected():
    rng = np.random.default_rng(0)
    noise = {}
    curve = lambda s: noise.setdefault(s, rng.uniform(0, 0.19))  # noqa: E731
    out = solve(AdaptiveSearch(budget=12, verify=0), curve, 0.2)
    assert out.evaluations <= 12


def test_never_reports_a_point_it_did_not_see_fail():
    rng = np.random.default_rng(1)
    for _ in range(200):
        knots = rng.uniform(-0.1, 0.6, 9)
        curve = lambda s, k=knots: float(np.interp(s, np.linspace(0, 1, 9), [0, *k[1:]]))  # noqa: E731
        out = solve(AdaptiveSearch(), curve, 0.2)
        if out.status == "broke":
            assert curve(out.breaking_point) > 0.2 >= curve(out.intact_until)
            assert out.breaking_point - out.intact_until <= 0.025 + 1e-9
        assert out.strongest[1] == pytest.approx(max(d for _, d in out.curve), abs=1e-6)


def test_verification_moves_past_a_fluke():
    """Repeat 0 fails early by bad luck; other draws only fail from 0.6."""
    generator = AdaptiveSearch(verify=2).run(0.2)
    probes = next(generator)
    while True:
        damages = {(s, r): 1.0 if s >= (0.35 if r == 0 else 0.6) else 0.0 for s, r in probes}
        try:
            probes = generator.send(damages)
        except StopIteration as stop:
            out = stop.value
            break
    assert out.breaking_point < 0.4
    assert out.verified_at >= 0.6
    assert out.persistence == 1.0


def test_exhaustive_grid_is_coarser_and_costs_the_same_every_time():
    out = solve(ExhaustiveSearch(levels=10), lambda s: s - 0.11, 0.2)
    assert out.breaking_point == 0.4 and out.evaluations == 10


def test_build_search():
    assert build_search("adaptive") == AdaptiveSearch()
    assert build_search({"strategy": "exhaustive", "levels": 4}).levels == 4
    with pytest.raises(ValueError, match="Choose from"):
        build_search("magic")
    with pytest.raises(ValueError, match="coarse"):
        AdaptiveSearch(coarse=1)


def test_exhaustive_takes_chosen_levels():
    search = build_search({"strategy": "exhaustive", "levels": [1, 0.25, 0.5]})
    assert search.levels == (0.25, 0.5, 1.0)
    out = solve(search, lambda s: s, 0.3)
    assert len(out.curve) == 4 and out.breaking_point == 0.5  # zero and the three levels
    with pytest.raises(ValueError, match="lie in"):
        ExhaustiveSearch(levels=[0, 0.5])
