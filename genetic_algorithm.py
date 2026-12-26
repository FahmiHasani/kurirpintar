"""
Modul Genetic Algorithm (GA) untuk Mengoptimasi Urutan Pengantaran Paket.
Dirancang dan ditulis sendiri:
- Representasi Kromosom: Permutasi indeks tujuan [0 .. N-1]
- Fungsi Fitness: Memperhitungkan total biaya jalur + penalti prioritas Fuzzy
- Seleksi: Tournament Selection
- Crossover: Order Crossover (OX1) agar selalu menghasilkan permutasi valid
- Mutasi: Swap Mutation
- Elitism: Menyimpan individu terbaik tiap generasi
Serta menyediakan pembanding Brute Force untuk 8 tujuan.
"""

from __future__ import annotations

import itertools
import random
import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class GAResult:
    """Menyimpan hasil optimasi urutan kunjungan."""

    method: str
    best_order: List[int]
    best_objective: float
    best_fitness: float
    route_cost: float
    fuzzy_penalty: float
    history_best: List[float]
    history_avg: List[float]
    execution_time_ms: float


def evaluate_order(
    order: Sequence[int],
    cost_matrix: List[List[float]],
    priorities: Sequence[float],
    fuzzy_weight: float = 1.5,
    return_to_depot: bool = True,
) -> Tuple[float, float, float]:
    """
    Menghitung nilai objektif suatu urutan kunjungan.
    Semakin tinggi prioritas fuzzy suatu paket, semakin besar penalti bila ia
    diantar belakangan (cumulative cost tinggi).

    Mengembalikan (objective, route_cost, fuzzy_penalty).
    """
    cum_cost = 0.0
    fuzzy_penalty = 0.0
    prev_node = 0  # Indeks 0 pada cost_matrix adalah Depo Utama

    for target_idx in order:
        node = target_idx + 1  # Target i berada di indeks i+1 pada cost_matrix
        step_cost = cost_matrix[prev_node][node]
        if step_cost == float("inf"):
            return float("inf"), float("inf"), float("inf")
        cum_cost += step_cost
        # Penalti keterlambatan berbobot prioritas fuzzy terkuadratkan
        p_norm = priorities[target_idx] / 100.0
        fuzzy_penalty += fuzzy_weight * (p_norm ** 2) * cum_cost
        prev_node = node

    if return_to_depot:
        back_cost = cost_matrix[prev_node][0]
        if back_cost == float("inf"):
            return float("inf"), float("inf"), float("inf")
        route_cost = cum_cost + back_cost
    else:
        route_cost = cum_cost

    objective = route_cost + fuzzy_penalty
    return objective, route_cost, fuzzy_penalty


def _tournament_select(
    population: List[List[int]],
    objectives: List[float],
    rng: random.Random,
    k: int = 3,
) -> List[int]:
    """Memilih satu induk terbaik dari k kandidat acak (minimasi objektif)."""
    indices = rng.sample(range(len(population)), min(k, len(population)))
    best_idx = min(indices, key=lambda idx: objectives[idx])
    return list(population[best_idx])


def order_crossover(
    parent1: Sequence[int], parent2: Sequence[int], rng: random.Random
) -> Tuple[List[int], List[int]]:
    """
    Order Crossover (OX1): menghasilkan dua anak permutasi valid tanpa duplikat.
    """
    n = len(parent1)
    if n < 2:
        return list(parent1), list(parent2)

    a, b = sorted(rng.sample(range(n), 2))

    def _ox_child(p1: Sequence[int], p2: Sequence[int]) -> List[int]:
        child = [-1] * n
        child[a : b + 1] = p1[a : b + 1]
        in_slice = set(child[a : b + 1])

        fill_values = [gene for gene in p2 if gene not in in_slice]
        fill_idx = 0
        for pos in list(range(b + 1, n)) + list(range(0, a)):
            child[pos] = fill_values[fill_idx]
            fill_idx += 1
        return child

    return _ox_child(parent1, parent2), _ox_child(parent2, parent1)


def swap_mutation(
    chromosome: List[int], mutation_rate: float, rng: random.Random
) -> List[int]:
    """
    Mutasi permutasi: dengan peluang mutation_rate melakukan Swap Mutation
    atau Inversion Mutation (membalik sub-urutan) untuk menghindari konvergensi dini.
    """
    mutated = list(chromosome)
    if len(mutated) >= 2 and rng.random() < mutation_rate:
        i, j = sorted(rng.sample(range(len(mutated)), 2))
        if rng.random() < 0.5:
            mutated[i], mutated[j] = mutated[j], mutated[i]
        else:
            mutated[i : j + 1] = reversed(mutated[i : j + 1])
    return mutated


def run_genetic_algorithm(
    num_targets: int,
    cost_matrix: List[List[float]],
    priorities: Sequence[float],
    fuzzy_weight: float = 1.5,
    return_to_depot: bool = True,
    population_size: int = 80,
    generations: int = 120,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.2,
    elitism_count: int = 2,
    tournament_size: int = 3,
    seed: int = 42,
) -> GAResult:
    """Menjalankan Genetic Algorithm untuk mencari urutan pengantaran terbaik."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    base = list(range(num_targets))

    # Inisialisasi populasi awal berisi permutasi acak
    population: List[List[int]] = []
    for _ in range(population_size):
        chrom = list(base)
        rng.shuffle(chrom)
        population.append(chrom)

    history_best: List[float] = []
    history_avg: List[float] = []

    best_chrom = list(population[0])
    best_obj = float("inf")
    best_route_cost = float("inf")
    best_penalty = float("inf")

    for _ in range(generations):
        evals = [
            evaluate_order(
                chrom, cost_matrix, priorities, fuzzy_weight, return_to_depot
            )
            for chrom in population
        ]
        objectives = [e[0] for e in evals]

        # Catat statistik generasi ini
        finite_objs = [o for o in objectives if o != float("inf")]
        gen_best_idx = min(range(len(population)), key=lambda i: objectives[i])
        if objectives[gen_best_idx] < best_obj:
            best_chrom = list(population[gen_best_idx])
            best_obj, best_route_cost, best_penalty = evals[gen_best_idx]

        history_best.append(best_obj)
        history_avg.append(
            sum(finite_objs) / len(finite_objs) if finite_objs else float("inf")
        )

        # Elitism: pertahankan individu terbaik langsung ke generasi berikutnya
        sorted_indices = sorted(range(len(population)), key=lambda i: objectives[i])
        next_population: List[List[int]] = [
            list(population[idx]) for idx in sorted_indices[:elitism_count]
        ]

        # Reproduksi hingga populasi penuh
        while len(next_population) < population_size:
            p1 = _tournament_select(population, objectives, rng, tournament_size)
            p2 = _tournament_select(population, objectives, rng, tournament_size)

            if rng.random() < crossover_rate:
                c1, c2 = order_crossover(p1, p2, rng)
            else:
                c1, c2 = list(p1), list(p2)

            c1 = swap_mutation(c1, mutation_rate, rng)
            c2 = swap_mutation(c2, mutation_rate, rng)

            next_population.append(c1)
            if len(next_population) < population_size:
                next_population.append(c2)

        population = next_population

    elapsed = (time.perf_counter() - t0) * 1000.0
    fitness = 1.0 / (1.0 + best_obj) if best_obj != float("inf") else 0.0

    return GAResult(
        method="Genetic Algorithm",
        best_order=best_chrom,
        best_objective=round(best_obj, 4),
        best_fitness=round(fitness, 6),
        route_cost=round(best_route_cost, 2),
        fuzzy_penalty=round(best_penalty, 2),
        history_best=history_best,
        history_avg=history_avg,
        execution_time_ms=elapsed,
    )


def solve_brute_force(
    num_targets: int,
    cost_matrix: List[List[float]],
    priorities: Sequence[float],
    fuzzy_weight: float = 1.5,
    return_to_depot: bool = True,
) -> GAResult:
    """
    Mencari solusi optimal absolut dengan menguji seluruh permutasi (N!).
    Digunakan pada eksperimen pembanding GA untuk 8 tujuan (8! = 40.320).
    """
    t0 = time.perf_counter()
    best_order: List[int] = list(range(num_targets))
    best_obj = float("inf")
    best_route_cost = float("inf")
    best_penalty = float("inf")

    for perm in itertools.permutations(range(num_targets)):
        obj, r_cost, f_pen = evaluate_order(
            perm, cost_matrix, priorities, fuzzy_weight, return_to_depot
        )
        if obj < best_obj:
            best_obj = obj
            best_route_cost = r_cost
            best_penalty = f_pen
            best_order = list(perm)

    elapsed = (time.perf_counter() - t0) * 1000.0
    fitness = 1.0 / (1.0 + best_obj) if best_obj != float("inf") else 0.0

    return GAResult(
        method="Brute Force",
        best_order=best_order,
        best_objective=round(best_obj, 4),
        best_fitness=round(fitness, 6),
        route_cost=round(best_route_cost, 2),
        fuzzy_penalty=round(best_penalty, 2),
        history_best=[best_obj],
        history_avg=[best_obj],
        execution_time_ms=elapsed,
    )
