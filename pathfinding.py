"""
Modul Pencarian Jalur (Pathfinding) yang diimplementasikan secara mandiri:
- Breadth-First Search (BFS)
- Greedy Best-First Search
- A* Search dengan heuristik Manhattan * biaya_langkah_min (admissible)

NetworkX hanya dipakai secara opsional di fungsi verify_with_networkx()
untuk memeriksa kebenaran hasil.
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx

from environment import CityEnvironment, Coord


@dataclass
class SearchResult:
    """Menyimpan metrik lengkap hasil pencarian jalur."""

    algorithm: str
    start: Coord
    goal: Coord
    path: List[Coord]
    steps: int
    total_cost: float
    nodes_explored: int
    execution_time_ms: float
    found: bool = True


def manhattan_distance(a: Coord, b: Coord) -> int:
    """Menghitung jarak Manhattan pada grid 4 arah."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _reconstruct_path(
    came_from: Dict[Coord, Optional[Coord]], goal: Coord
) -> List[Coord]:
    path: List[Coord] = []
    current: Optional[Coord] = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    path.reverse()
    return path


def _compute_path_cost(env: CityEnvironment, path: List[Coord]) -> float:
    """Total biaya perjalanan adalah jumlah bobot sel yang dimasuki setelah titik awal."""
    if len(path) <= 1:
        return 0.0
    return float(sum(env.get_cost(cell) for cell in path[1:]))


def bfs(env: CityEnvironment, start: Coord, goal: Coord) -> SearchResult:
    """
    Breadth-First Search (BFS): menjamin jumlah langkah tersedikit pada graf tak berbobot,
    namun mengabaikan perbedaan bobot medan (jalan macet/rusak tetap dilewati jika lebih dekat).
    """
    t0 = time.perf_counter()
    if start == goal:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return SearchResult("BFS", start, goal, [start], 0, 0.0, 1, elapsed, True)

    queue: deque[Coord] = deque([start])
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    nodes_explored = 0

    while queue:
        current = queue.popleft()
        nodes_explored += 1

        if current == goal:
            path = _reconstruct_path(came_from, goal)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SearchResult(
                algorithm="BFS",
                start=start,
                goal=goal,
                path=path,
                steps=len(path) - 1,
                total_cost=_compute_path_cost(env, path),
                nodes_explored=nodes_explored,
                execution_time_ms=elapsed,
                found=True,
            )

        for nxt in env.neighbors(current):
            if nxt not in came_from:
                came_from[nxt] = current
                queue.append(nxt)

    elapsed = (time.perf_counter() - t0) * 1000.0
    return SearchResult("BFS", start, goal, [], 0, float("inf"), nodes_explored, elapsed, False)


def greedy_best_first(
    env: CityEnvironment, start: Coord, goal: Coord
) -> SearchResult:
    """
    Greedy Best-First Search: memilih simpul dengan nilai heuristik h(n) terkecil
    tanpa memperhitungkan biaya tempuh g(n) yang sudah dilalui.
    """
    t0 = time.perf_counter()
    min_cost = env.min_step_cost
    counter = 0
    open_heap: List[Tuple[int, int, Coord]] = [
        (manhattan_distance(start, goal) * min_cost, counter, start)
    ]
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    visited = set()
    nodes_explored = 0

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in visited:
            continue
        visited.add(current)
        nodes_explored += 1

        if current == goal:
            path = _reconstruct_path(came_from, goal)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SearchResult(
                algorithm="Greedy",
                start=start,
                goal=goal,
                path=path,
                steps=len(path) - 1,
                total_cost=_compute_path_cost(env, path),
                nodes_explored=nodes_explored,
                execution_time_ms=elapsed,
                found=True,
            )

        for nxt in env.neighbors(current):
            if nxt not in visited and nxt not in came_from:
                came_from[nxt] = current
                counter += 1
                h = manhattan_distance(nxt, goal) * min_cost
                heapq.heappush(open_heap, (h, counter, nxt))

    elapsed = (time.perf_counter() - t0) * 1000.0
    return SearchResult("Greedy", start, goal, [], 0, float("inf"), nodes_explored, elapsed, False)


def astar(env: CityEnvironment, start: Coord, goal: Coord) -> SearchResult:
    """
    Algoritma A* Search dengan fungsi evaluasi f(n) = g(n) + h(n).
    Heuristik h(n) = jarak_Manhattan(n, goal) * min_step_cost.
    Karena agen hanya bergerak 4 arah dan biaya tiap langkah minimal min_step_cost (= 1),
    maka h(n) <= biaya_sebenarnya(n, goal) sehingga heuristik bersifat admissible
    dan menjamin ditemukannya jalur berbiaya total minimum.
    """
    t0 = time.perf_counter()
    min_cost = env.min_step_cost
    counter = 0
    g_score: Dict[Coord, float] = {start: 0.0}
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    closed_set = set()

    h0 = manhattan_distance(start, goal) * min_cost
    open_heap: List[Tuple[float, int, Coord]] = [(h0, counter, start)]
    nodes_explored = 0

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed_set:
            continue
        closed_set.add(current)
        nodes_explored += 1

        if current == goal:
            path = _reconstruct_path(came_from, goal)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SearchResult(
                algorithm="A*",
                start=start,
                goal=goal,
                path=path,
                steps=len(path) - 1,
                total_cost=g_score[goal],
                nodes_explored=nodes_explored,
                execution_time_ms=elapsed,
                found=True,
            )

        for nxt in env.neighbors(current):
            if nxt in closed_set:
                continue
            tentative_g = g_score[current] + env.get_cost(nxt)
            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                f_val = tentative_g + manhattan_distance(nxt, goal) * min_cost
                counter += 1
                heapq.heappush(open_heap, (f_val, counter, nxt))

    elapsed = (time.perf_counter() - t0) * 1000.0
    return SearchResult("A*", start, goal, [], 0, float("inf"), nodes_explored, elapsed, False)


SEARCH_ALGORITHMS = {
    "A*": astar,
    "BFS": bfs,
    "Greedy": greedy_best_first,
}


def run_search(
    env: CityEnvironment, start: Coord, goal: Coord, algorithm: str = "A*"
) -> SearchResult:
    """Menjalankan algoritma pencarian jalur berdasarkan nama algoritma."""
    if algorithm not in SEARCH_ALGORITHMS:
        raise ValueError(
            f"Algoritma '{algorithm}' tidak dikenal. Pilihan: {list(SEARCH_ALGORITHMS.keys())}"
        )
    return SEARCH_ALGORITHMS[algorithm](env, start, goal)


def build_networkx_graph(env: CityEnvironment) -> nx.DiGraph:
    """Membangun graf berarah NetworkX khusus untuk verifikasi hasil."""
    graph = nx.DiGraph()
    for r in range(env.rows):
        for c in range(env.cols):
            u = (r, c)
            if not env.is_walkable(u):
                continue
            graph.add_node(u)
            for v in env.neighbors(u):
                graph.add_edge(u, v, weight=env.get_cost(v))
    return graph


def verify_with_networkx(
    env: CityEnvironment, result: SearchResult, graph: Optional[nx.DiGraph] = None
) -> Tuple[bool, str]:
    """
    Memeriksa validitas jalur hasil algoritma buatan sendiri menggunakan NetworkX.
    - Untuk semua algoritma: memastikan jalur valid & biayanya akurat.
    - Untuk A*: memastikan biaya sama dengan shortest weighted path Dijkstra NetworkX.
    - Untuk BFS: memastikan jumlah langkah sama dengan shortest unweighted path NetworkX.
    """
    if not result.found:
        return False, "Jalur tidak ditemukan."

    if result.path[0] != result.start or result.path[-1] != result.goal:
        return False, "Titik awal atau tujuan jalur tidak sesuai."

    for i in range(len(result.path) - 1):
        u, v = result.path[i], result.path[i + 1]
        if not env.is_walkable(v) or manhattan_distance(u, v) != 1:
            return False, f"Langkah tidak valid dari {u} ke {v}."

    if graph is None:
        graph = build_networkx_graph(env)

    if result.algorithm == "A*":
        nx_cost = float(
            nx.dijkstra_path_length(graph, result.start, result.goal, weight="weight")
        )
        if abs(nx_cost - result.total_cost) > 1e-6:
            return False, f"Ketidakcocokan biaya A*: {result.total_cost} vs NX {nx_cost}"
        return True, f"Valid (biaya optimal cocok dengan NetworkX = {nx_cost:.0f})"

    if result.algorithm == "BFS":
        nx_steps = int(nx.shortest_path_length(graph, result.start, result.goal))
        if nx_steps != result.steps:
            return False, f"Ketidakcocokan langkah BFS: {result.steps} vs NX {nx_steps}"
        return True, f"Valid (langkah minimum cocok dengan NetworkX = {nx_steps})"

    return True, f"Valid (jalur terhubung, biaya = {result.total_cost:.0f})"
