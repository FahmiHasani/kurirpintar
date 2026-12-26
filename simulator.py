"""
Modul Simulator Terpadu:
Menghubungkan Lingkungan Grid, Pencarian Jalur (A*/BFS/Greedy),
Logika Fuzzy (Skor Prioritas), dan Genetic Algorithm (Urutan Pengantaran).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from environment import CityEnvironment, Coord
from fuzzy_logic import FuzzyPrioritySystem
from genetic_algorithm import GAResult, run_genetic_algorithm, solve_brute_force
from pathfinding import SearchResult, build_networkx_graph, run_search, verify_with_networkx


@dataclass
class SimulationOutput:
    """Keluaran lengkap satu kali eksekusi sistem agen cerdas terpadu."""

    algorithm: str
    priorities: List[float]
    priority_categories: List[str]
    ga_result: GAResult
    ordered_target_ids: List[str]
    legs: List[SearchResult]
    full_path: List[Coord]
    total_steps: int
    total_route_cost: float
    total_nodes_explored: int
    total_search_time_ms: float
    nx_all_valid: bool
    nx_summary: str
    brute_force_result: Optional[GAResult] = None


def compute_all_pairs_paths(
    env: CityEnvironment, algorithm: str
) -> Tuple[List[List[float]], Dict[Tuple[int, int], SearchResult]]:
    """
    Menghitung matriks biaya jalur antar seluruh titik penting:
    indeks 0 = Depo Utama, indeks 1..N = Target 1..N.
    """
    points: List[Coord] = [env.depot] + [t.pos for t in env.targets]
    m = len(points)
    cost_matrix: List[List[float]] = [[0.0] * m for _ in range(m)]
    pair_results: Dict[Tuple[int, int], SearchResult] = {}

    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            res = run_search(env, points[i], points[j], algorithm=algorithm)
            cost_matrix[i][j] = res.total_cost
            pair_results[(i, j)] = res

    return cost_matrix, pair_results


def run_simulation(
    env: CityEnvironment,
    algorithm: str = "A*",
    ga_override: Optional[Dict[str, float]] = None,
    with_brute_force: bool = False,
) -> SimulationOutput:
    """Menjalankan seluruh alur kerja sistem agen cerdas dari awal hingga rute akhir."""
    fuzzy_sys = FuzzyPrioritySystem()

    # 1. Hitung skor prioritas fuzzy tiap tujuan
    priorities: List[float] = []
    categories: List[str] = []
    for target in env.targets:
        score, _ = fuzzy_sys.evaluate(target.urgency, target.traffic)
        target.fuzzy_priority = score
        priorities.append(score)
        categories.append(fuzzy_sys.label_category(score))

    # 2. Hitung biaya jalur antar seluruh titik dengan algoritma pilihan
    t_search_start = time.perf_counter()
    cost_matrix, pair_results = compute_all_pairs_paths(env, algorithm)
    total_search_time_ms = (time.perf_counter() - t_search_start) * 1000.0

    # 3. Optimasi urutan pengantaran dengan Genetic Algorithm
    params = dict(env.ga_params)
    if ga_override:
        params.update(ga_override)

    ga_result = run_genetic_algorithm(
        num_targets=len(env.targets),
        cost_matrix=cost_matrix,
        priorities=priorities,
        fuzzy_weight=env.fuzzy_weight,
        return_to_depot=env.return_to_depot,
        population_size=int(params.get("population_size", 80)),
        generations=int(params.get("generations", 120)),
        crossover_rate=float(params.get("crossover_rate", 0.85)),
        mutation_rate=float(params.get("mutation_rate", 0.2)),
        elitism_count=int(params.get("elitism_count", 2)),
        tournament_size=int(params.get("tournament_size", 3)),
        seed=int(params.get("seed", 42)),
    )

    bf_result: Optional[GAResult] = None
    if with_brute_force and len(env.targets) <= 9:
        bf_result = solve_brute_force(
            num_targets=len(env.targets),
            cost_matrix=cost_matrix,
            priorities=priorities,
            fuzzy_weight=env.fuzzy_weight,
            return_to_depot=env.return_to_depot,
        )

    # 4. Susun daftar segmen perjalanan & gabungkan koordinat rute lengkap
    legs: List[SearchResult] = []
    full_path: List[Coord] = []
    ordered_ids: List[str] = []

    prev_idx = 0
    for t_idx in ga_result.best_order:
        ordered_ids.append(env.targets[t_idx].id)
        node_idx = t_idx + 1
        leg = pair_results[(prev_idx, node_idx)]
        legs.append(leg)
        if leg.found:
            if not full_path:
                full_path.extend(leg.path)
            else:
                full_path.extend(leg.path[1:])
        prev_idx = node_idx

    if env.return_to_depot and ga_result.best_order:
        back_leg = pair_results[(prev_idx, 0)]
        legs.append(back_leg)
        if back_leg.found:
            full_path.extend(back_leg.path[1:])

    total_steps = sum(leg.steps for leg in legs)
    total_route_cost = sum(leg.total_cost for leg in legs)
    total_nodes_explored = sum(leg.nodes_explored for leg in legs)

    # 5. Verifikasi seluruh segmen jalur terhadap NetworkX
    nx_graph = build_networkx_graph(env)
    all_valid = True
    messages: List[str] = []
    for leg in legs:
        ok, msg = verify_with_networkx(env, leg, graph=nx_graph)
        if not ok:
            all_valid = False
            messages.append(msg)

    if all_valid:
        if algorithm == "A*":
            nx_summary = "Terverifikasi NetworkX (biaya setiap segmen optimal)"
        elif algorithm == "BFS":
            nx_summary = "Terverifikasi NetworkX (jumlah langkah setiap segmen minimum)"
        else:
            nx_summary = "Terverifikasi NetworkX (seluruh jalur valid & terhubung)"
    else:
        nx_summary = "Gagal verifikasi: " + "; ".join(messages[:2])

    return SimulationOutput(
        algorithm=algorithm,
        priorities=priorities,
        priority_categories=categories,
        ga_result=ga_result,
        ordered_target_ids=ordered_ids,
        legs=legs,
        full_path=full_path,
        total_steps=total_steps,
        total_route_cost=total_route_cost,
        total_nodes_explored=total_nodes_explored,
        total_search_time_ms=total_search_time_ms,
        nx_all_valid=all_valid,
        nx_summary=nx_summary,
        brute_force_result=bf_result,
    )
