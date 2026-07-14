"""
Genetic Algorithm optimizer for AGBCPT and GBCPT chromosome search.

Implements:
- MMA (Min-Max Average) crossover producing 4 offspring per parent pair
- Redraw-style mutation (gene redrawn from valid range with probability mRate)
- Tournament selection (size 2)
- Constraint enforcement: BBoutWidth < BBentryWidth, integer clamping for day-count genes

Default GA hyperparameters (reconstruction assumptions, paper does not specify main run values):
  population_size = 60
  max_generations = 50
  crossover_rate  = 0.8
  mutation_rate   = 0.1
  mma_d           = 0.7   (MMA coefficient)
  tournament_size = 2

# Custom — Context7 found no library equivalent for MMA crossover with these specific constraints.
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.agbcpt_engine import Chromosome, simulate_agbcpt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gene bounds
# ---------------------------------------------------------------------------

# AGBCPT 6-gene bounds: [cLimit, BBentryWidth, BBoutWidth, mDay, cDay, oDay]
AGBCPT_BOUNDS = [
    (-1.0, 1.0),          # cLimit (exclusive)
    (0.0, 2.0),           # BBentryWidth (exclusive upper per Table 2; paper uses 2.3 in Section 4.1)
    (0.0, 2.0),           # BBoutWidth (constrained < BBentryWidth)
    (5.0, 20.0),          # mDay (integer)
    (5.0, 20.0),          # cDay (integer)
    (1.0, 3.0),           # oDay (integer)
]

# GBCPT 3-gene bounds: [cLimit, BBentryWidth, BBoutWidth]
GBCPT_BOUNDS = [
    (-1.0, 1.0),
    (0.0, 2.0),
    (0.0, 2.0),
]

# Fixed exogenous engine parameters for GBCPT (not optimized)
# Best-faith reconstruction: use paper Section 4.1 defaults for non-optimized genes
GBCPT_FIXED_MDAY: int = 10
GBCPT_FIXED_CDAY: int = 10
GBCPT_FIXED_ODAY: int = 1


@dataclass
class GAConfig:
    """GA hyperparameters for AGBCPT or GBCPT optimization."""
    population_size: int = 60
    max_generations: int = 50
    crossover_rate: float = 0.8
    mutation_rate: float = 0.1
    mma_d: float = 0.7
    tournament_size: int = 2
    seed: int = 42
    n_genes: int = 6           # 6 for AGBCPT, 3 for GBCPT
    use_risk_fitness: bool = True  # True=AGBCPT fitness, False=GBCPT (totalProfit only)
    n_jobs: int = 1            # joblib parallel workers (1=sequential; threading GIL overhead negates gain on 4-CPU box)


# ---------------------------------------------------------------------------
# Chromosome initialization
# ---------------------------------------------------------------------------

def random_chromosome(bounds: List[Tuple[float, float]], rng: np.random.Generator) -> np.ndarray:
    """
    Generate a random chromosome within the given bounds.
    Day-count genes (indices 3, 4, 5 for AGBCPT) are integer-valued.
    Enforces BBoutWidth < BBentryWidth.
    """
    while True:
        genes = np.array([
            rng.uniform(lo + 1e-9, hi - 1e-9) if i not in (3, 4, 5)
            else float(rng.integers(int(lo), int(hi) + 1))
            for i, (lo, hi) in enumerate(bounds)
        ])
        if len(bounds) >= 3 and genes[1] > 0 and genes[2] >= genes[1]:
            genes[2] = rng.uniform(1e-9, genes[1] - 1e-9)
        if _is_valid(genes, bounds):
            return genes


def _is_valid(genes: np.ndarray, bounds: List[Tuple[float, float]]) -> bool:
    """
    Check gene validity including BBoutWidth < BBentryWidth.
    Integer genes (indices 3, 4, 5) use inclusive bound checks [lo, hi].
    Continuous genes (indices 0, 1, 2) use exclusive bound checks (lo, hi).
    """
    for i, (lo, hi) in enumerate(bounds):
        if i in (3, 4, 5):                     # integer day-count genes: inclusive bounds
            if genes[i] < lo or genes[i] > hi:
                return False
        else:                                   # continuous genes: exclusive bounds
            if genes[i] <= lo or genes[i] >= hi:
                return False
    if len(bounds) >= 3 and genes[2] >= genes[1]:
        return False
    return True


def _repair(genes: np.ndarray, bounds: List[Tuple[float, float]]) -> np.ndarray:
    """
    Clamp genes to valid ranges and enforce BBoutWidth < BBentryWidth.
    Integer day-count genes (indices 3, 4, 5) are rounded and clamped.
    """
    genes = genes.copy()
    for i, (lo, hi) in enumerate(bounds):
        if i in (3, 4, 5):  # day-count genes: integer
            genes[i] = float(int(round(np.clip(genes[i], lo, hi))))
        else:
            genes[i] = float(np.clip(genes[i], lo + 1e-9, hi - 1e-9))
    # Enforce BBoutWidth < BBentryWidth
    if len(bounds) >= 3 and genes[2] >= genes[1]:
        genes[2] = genes[1] * 0.5
    return genes


# ---------------------------------------------------------------------------
# MMA Crossover
# ---------------------------------------------------------------------------

def mma_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    d: float,
    bounds: List[Tuple[float, float]],
) -> List[np.ndarray]:
    """
    Min-Max Average (MMA) crossover producing four offspring.

    offspring_1 = gene-wise minimum of parents
    offspring_2 = gene-wise maximum of parents
    offspring_3 = d * parent1 + (1 - d) * parent2
    offspring_4 = (1 - d) * parent1 + d * parent2

    Parameters
    ----------
    parent1, parent2 : np.ndarray
        Parent chromosomes.
    d : float
        MMA blending coefficient (paper uses d=0.7).
    bounds : List[Tuple[float, float]]
        Gene bounds for repair.

    Returns
    -------
    List of 4 offspring arrays, each repaired to valid range.
    """
    o1 = np.minimum(parent1, parent2)
    o2 = np.maximum(parent1, parent2)
    o3 = d * parent1 + (1 - d) * parent2
    o4 = (1 - d) * parent1 + d * parent2
    return [_repair(o, bounds) for o in [o1, o2, o3, o4]]


# ---------------------------------------------------------------------------
# Mutation
# ---------------------------------------------------------------------------

def mutate_chromosome(
    genes: np.ndarray,
    bounds: List[Tuple[float, float]],
    mutation_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Redraw-style mutation: each gene redrawn from its valid range
    with probability mutation_rate.

    Parameters
    ----------
    genes : np.ndarray
        Chromosome to mutate.
    bounds : List[Tuple[float, float]]
        Gene bounds.
    mutation_rate : float
        Per-gene mutation probability.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Mutated and repaired chromosome.
    """
    genes = genes.copy()
    for i, (lo, hi) in enumerate(bounds):
        if rng.random() < mutation_rate:
            if i in (3, 4, 5):  # integer day-count gene
                genes[i] = float(rng.integers(int(lo), int(hi) + 1))
            else:
                genes[i] = rng.uniform(lo + 1e-9, hi - 1e-9)
    return _repair(genes, bounds)


# ---------------------------------------------------------------------------
# Tournament selection
# ---------------------------------------------------------------------------

def tournament_select(
    population: List[np.ndarray],
    fitnesses: List[float],
    tournament_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Tournament selection: randomly sample tournament_size individuals
    and return the one with the highest fitness.
    """
    indices = rng.choice(len(population), size=tournament_size, replace=False)
    best_idx = indices[np.argmax([fitnesses[i] for i in indices])]
    return population[best_idx].copy()


# ---------------------------------------------------------------------------
# Fitness evaluation
# ---------------------------------------------------------------------------

def evaluate_agbcpt(
    genes: np.ndarray,
    prices: pd.DataFrame,
    use_risk_fitness: bool = True,
) -> Tuple[float, float, float]:
    """
    Evaluate AGBCPT chromosome fitness on a price DataFrame.

    Parameters
    ----------
    genes : np.ndarray
        6-gene AGBCPT chromosome.
    prices : pd.DataFrame
        Training price data.
    use_risk_fitness : bool
        If True, fitness = totalProfit/risk (AGBCPT).
        If False, fitness = totalProfit (GBCPT objective).

    Returns
    -------
    Tuple: (fitness, total_profit, risk)
    """
    chrom = Chromosome.from_array(genes)
    try:
        _, _, total_profit, risk, fitness = simulate_agbcpt(prices, chrom)
    except Exception as e:
        logger.debug('Simulation failed: %s', e)
        return -1e9, 0.0, 1.0
    if not use_risk_fitness:
        fitness = total_profit
    return fitness, total_profit, risk


def evaluate_gbcpt(
    genes_3: np.ndarray,
    prices: pd.DataFrame,
) -> Tuple[float, float, float]:
    """
    Evaluate GBCPT chromosome (3 genes) using fixed mDay/cDay/oDay.
    Fitness = totalProfit only (return-only objective).
    """
    # Build a 6-gene array using fixed exogenous values for GBCPT
    genes_6 = np.array([
        genes_3[0],              # cLimit
        genes_3[1],              # BBentryWidth
        genes_3[2],              # BBoutWidth
        float(GBCPT_FIXED_MDAY),
        float(GBCPT_FIXED_CDAY),
        float(GBCPT_FIXED_ODAY),
    ])
    return evaluate_agbcpt(genes_6, prices, use_risk_fitness=False)


# ---------------------------------------------------------------------------
# Main GA loop
# ---------------------------------------------------------------------------

def _eval_one(genes: np.ndarray, prices: pd.DataFrame, method: str) -> Tuple[float, float, float]:
    """Top-level helper for joblib-parallel chromosome evaluation (picklable)."""
    if method == 'agbcpt':
        return evaluate_agbcpt(genes, prices, use_risk_fitness=True)
    return evaluate_gbcpt(genes, prices)


def _eval_population(
    population: List[np.ndarray],
    prices: pd.DataFrame,
    method: str,
    n_jobs: int,
) -> List[Tuple[float, float, float]]:
    """Evaluate all chromosomes in parallel using threading backend (numpy releases GIL)."""
    return Parallel(n_jobs=n_jobs, prefer='threads')(
        delayed(_eval_one)(g, prices, method) for g in population
    )


def run_ga(
    prices: pd.DataFrame,
    config: GAConfig,
    method: str = 'agbcpt',
) -> Tuple[np.ndarray, float, List[Dict]]:
    """
    Run the genetic algorithm to find the best chromosome.

    Parameters
    ----------
    prices : pd.DataFrame
        Training price data.
    config : GAConfig
        GA hyperparameters.
    method : str
        'agbcpt' for 6-gene + risk fitness, 'gbcpt' for 3-gene + return fitness.

    Returns
    -------
    Tuple: (best_genes, best_fitness, generation_history)
    """
    rng = np.random.default_rng(config.seed)
    random.seed(config.seed)

    bounds = AGBCPT_BOUNDS if method == 'agbcpt' else GBCPT_BOUNDS

    # Initialize population
    population = [random_chromosome(bounds, rng) for _ in range(config.population_size)]
    fitnesses_and_stats = _eval_population(population, prices, method, config.n_jobs)
    fitnesses = [fs[0] for fs in fitnesses_and_stats]

    best_idx = int(np.argmax(fitnesses))
    best_genes = population[best_idx].copy()
    best_fitness = fitnesses[best_idx]

    history = []

    for gen in range(config.max_generations):
        new_population = [best_genes.copy()]  # elitism: keep best

        while len(new_population) < config.population_size:
            p1 = tournament_select(population, fitnesses, config.tournament_size, rng)
            p2 = tournament_select(population, fitnesses, config.tournament_size, rng)

            if rng.random() < config.crossover_rate:
                offspring = mma_crossover(p1, p2, config.mma_d, bounds)
            else:
                offspring = [p1.copy(), p2.copy()]

            for child in offspring:
                child = mutate_chromosome(child, bounds, config.mutation_rate, rng)
                new_population.append(child)
                if len(new_population) >= config.population_size:
                    break

        population = new_population[:config.population_size]
        fitnesses_and_stats = _eval_population(population, prices, method, config.n_jobs)
        fitnesses = [fs[0] for fs in fitnesses_and_stats]

        gen_best_idx = int(np.argmax(fitnesses))
        gen_best_fitness = fitnesses[gen_best_idx]

        if gen_best_fitness > best_fitness:
            best_fitness = gen_best_fitness
            best_genes = population[gen_best_idx].copy()

        history.append({'generation': gen, 'best_fitness': best_fitness})
        logger.info('Gen %d/%d best_fitness=%.4f', gen + 1, config.max_generations, best_fitness)

    return best_genes, best_fitness, history
