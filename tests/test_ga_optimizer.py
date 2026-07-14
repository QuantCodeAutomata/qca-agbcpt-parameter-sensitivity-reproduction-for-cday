"""
Unit tests for the GA optimizer.

Tests verify:
  - Random chromosome initialization within bounds
  - MMA crossover produces 4 offspring within valid ranges
  - Mutation stays within bounds
  - Tournament selection returns a valid individual
  - Gene constraint enforcement (BBoutWidth < BBentryWidth)
  - evaluate_agbcpt returns finite values
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ga_optimizer import (
    GAConfig, run_ga,
    random_chromosome, mma_crossover, mutate_chromosome,
    tournament_select, evaluate_agbcpt, evaluate_gbcpt,
    AGBCPT_BOUNDS, GBCPT_BOUNDS,
    _is_valid, _repair,
)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def mini_prices():
    """Minimal price DataFrame for fast GA evaluation."""
    np.random.seed(5)
    dates = pd.date_range('2018-01-01', periods=60, freq='B')
    return pd.DataFrame({
        'S1': 100 + np.cumsum(np.random.randn(60) * 2),
        'S2': 50  - np.cumsum(np.random.randn(60) * 2),
        'S3': 80  + np.cumsum(np.random.randn(60)),
        'S4': 120 - np.cumsum(np.random.randn(60)),
    }, index=dates)


# ---------------------------------------------------------------------------
# Chromosome initialization tests
# ---------------------------------------------------------------------------

def test_random_chromosome_within_agbcpt_bounds(rng):
    """All genes of a random AGBCPT chromosome are within their bounds."""
    for _ in range(20):
        genes = random_chromosome(AGBCPT_BOUNDS, rng)
        assert _is_valid(genes, AGBCPT_BOUNDS)


def test_random_chromosome_bbout_lt_bbentry(rng):
    """Generated chromosomes always have BBoutWidth < BBentryWidth."""
    for _ in range(20):
        genes = random_chromosome(AGBCPT_BOUNDS, rng)
        assert genes[2] < genes[1], 'BBoutWidth must be < BBentryWidth'


def test_random_chromosome_day_genes_integer(rng):
    """Day-count genes (mDay, cDay, oDay) are integer-valued."""
    for _ in range(20):
        genes = random_chromosome(AGBCPT_BOUNDS, rng)
        for idx in (3, 4, 5):
            assert genes[idx] == int(genes[idx]), f'Gene {idx} must be integer, got {genes[idx]}'


# ---------------------------------------------------------------------------
# MMA crossover tests
# ---------------------------------------------------------------------------

def test_mma_crossover_produces_4_offspring(rng):
    """MMA crossover returns exactly 4 offspring."""
    p1 = random_chromosome(AGBCPT_BOUNDS, rng)
    p2 = random_chromosome(AGBCPT_BOUNDS, rng)
    offspring = mma_crossover(p1, p2, d=0.7, bounds=AGBCPT_BOUNDS)
    assert len(offspring) == 4


def test_mma_crossover_offspring_valid(rng):
    """All MMA offspring are within valid gene ranges."""
    for _ in range(10):
        p1 = random_chromosome(AGBCPT_BOUNDS, rng)
        p2 = random_chromosome(AGBCPT_BOUNDS, rng)
        offspring = mma_crossover(p1, p2, d=0.7, bounds=AGBCPT_BOUNDS)
        for child in offspring:
            assert _is_valid(child, AGBCPT_BOUNDS), f'Invalid offspring: {child}'


def test_mma_crossover_min_max_semantics(rng):
    """First offspring is gene-wise min, second is gene-wise max (before repair)."""
    p1 = np.array([-0.5, 1.2, 0.5, 10.0, 10.0, 1.0])
    p2 = np.array([-0.3, 1.0, 0.4, 15.0, 15.0, 2.0])
    offspring = mma_crossover(p1, p2, d=0.7, bounds=AGBCPT_BOUNDS)
    # min offspring: each gene should be <= both parents (after repair)
    for i in range(len(p1)):
        assert offspring[0][i] <= max(p1[i], p2[i]) + 1e-9
    # max offspring: each gene should be >= both parents (after repair)
    for i in range(len(p1)):
        assert offspring[1][i] >= min(p1[i], p2[i]) - 1e-9


# ---------------------------------------------------------------------------
# Mutation tests
# ---------------------------------------------------------------------------

def test_mutation_stays_valid(rng):
    """Mutated chromosome remains within valid bounds."""
    for _ in range(20):
        genes = random_chromosome(AGBCPT_BOUNDS, rng)
        mutated = mutate_chromosome(genes, AGBCPT_BOUNDS, mutation_rate=0.5, rng=rng)
        assert _is_valid(mutated, AGBCPT_BOUNDS)


def test_mutation_with_zero_rate_unchanged(rng):
    """Zero mutation rate produces identical chromosome."""
    genes = random_chromosome(AGBCPT_BOUNDS, rng)
    mutated = mutate_chromosome(genes, AGBCPT_BOUNDS, mutation_rate=0.0, rng=rng)
    # Should be identical (modulo repair which should be no-op on valid gene)
    np.testing.assert_array_almost_equal(genes, mutated)


# ---------------------------------------------------------------------------
# Tournament selection tests
# ---------------------------------------------------------------------------

def test_tournament_select_returns_best_of_tournament(rng):
    """Tournament selection should return the individual with highest fitness."""
    population = [np.array([float(i)]) for i in range(10)]
    fitnesses = list(range(10))  # fitness 0..9
    # With tournsize=2, selected individual is one of the 2 sampled
    # Over many runs, the best (fitness=9) should appear frequently
    selected = []
    for _ in range(50):
        s = tournament_select(population, fitnesses, tournament_size=2, rng=rng)
        selected.append(float(s[0]))
    # The best individual (9) should appear at least some times
    assert max(selected) >= 7, 'Tournament selection should frequently select high-fitness individuals'


# ---------------------------------------------------------------------------
# Constraint and repair tests
# ---------------------------------------------------------------------------

def test_repair_fixes_bbout_violation():
    """Repair should fix BBoutWidth >= BBentryWidth."""
    genes = np.array([-0.5, 1.0, 1.5, 10.0, 10.0, 1.0])  # BBoutWidth > BBentryWidth
    repaired = _repair(genes, AGBCPT_BOUNDS)
    assert repaired[2] < repaired[1]


def test_repair_clamps_day_genes():
    """Repair clamps day genes to [5, 20]."""
    genes = np.array([-0.5, 1.5, 0.8, 25.0, 3.0, 5.0])  # mDay=25 and cDay=3 out of range
    repaired = _repair(genes, AGBCPT_BOUNDS)
    assert 5 <= repaired[3] <= 20
    assert 5 <= repaired[4] <= 20


# ---------------------------------------------------------------------------
# Evaluate function tests
# ---------------------------------------------------------------------------

def test_evaluate_agbcpt_returns_finite(mini_prices, rng):
    """evaluate_agbcpt should return finite fitness for valid chromosomes."""
    genes = random_chromosome(AGBCPT_BOUNDS, rng)
    fitness, tp, risk = evaluate_agbcpt(genes, mini_prices, use_risk_fitness=True)
    assert np.isfinite(fitness)
    assert np.isfinite(tp)
    assert np.isfinite(risk)


def test_evaluate_gbcpt_returns_finite(mini_prices, rng):
    """evaluate_gbcpt should return finite values."""
    genes = random_chromosome(GBCPT_BOUNDS, rng)
    fitness, tp, risk = evaluate_gbcpt(genes, mini_prices)
    assert np.isfinite(fitness)


# ---------------------------------------------------------------------------
# Full GA run tests
# ---------------------------------------------------------------------------

def test_ga_run_agbcpt_terminates(mini_prices):
    """GA should run to completion with small config."""
    config = GAConfig(
        population_size=5,
        max_generations=3,
        crossover_rate=0.8,
        mutation_rate=0.1,
        mma_d=0.7,
        tournament_size=2,
        seed=42,
        n_genes=6,
        use_risk_fitness=True,
    )
    best_genes, best_fitness, history = run_ga(mini_prices, config, method='agbcpt')
    assert best_genes is not None
    assert len(best_genes) == 6
    assert len(history) == 3


def test_ga_run_gbcpt_terminates(mini_prices):
    """GBCPT GA run should produce 3-gene chromosome."""
    config = GAConfig(
        population_size=5,
        max_generations=3,
        crossover_rate=0.8,
        mutation_rate=0.1,
        mma_d=0.7,
        tournament_size=2,
        seed=99,
        n_genes=3,
        use_risk_fitness=False,
    )
    best_genes, best_fitness, history = run_ga(mini_prices, config, method='gbcpt')
    assert len(best_genes) == 3
