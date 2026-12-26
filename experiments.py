"""
Skrip Pengujian dan Eksperimen Otomatis (Bagian V Spesifikasi Tugas Besar):
1. Pencarian Jalur: 5 pasangan titik x 3 algoritma (rata-rata 10 kali eksekusi).
2. Logika Fuzzy: >=5 kombinasi masukan (termasuk nilai batas) + grafik fungsi keanggotaan
   + pembuktian 2 kondisi masukan berbeda menghasilkan rute/urutan berbeda.
3. Genetic Algorithm: 4 kombinasi parameter x 5 seed berbeda (best, mean, std, kurva konvergensi).
4. Perbandingan GA vs Brute Force pada 8 tujuan (8! = 40.320 permutasi).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from environment import CityEnvironment, Coord, load_environment
from fuzzy_logic import FuzzyPrioritySystem
from genetic_algorithm import run_genetic_algorithm, solve_brute_force
from pathfinding import SEARCH_ALGORITHMS, build_networkx_graph, run_search, verify_with_networkx
from simulator import compute_all_pairs_paths, run_simulation


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Mengubah DataFrame menjadi tabel Markdown tanpa ketergantungan tabulate."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[col]) for col in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _plot_route_on_ax(
    ax: plt.Axes, env: CityEnvironment, full_path: List[Coord], ordered_ids: List[str], title: str
) -> None:
    cmap = ListedColormap(["#2b2d42", "#edf2f4", "#ffd166", "#ef476f"])
    mapped = np.zeros((env.rows, env.cols), dtype=int)
    val_map = {0: 0, 1: 1, 3: 2, 5: 3}
    for r in range(env.rows):
        for c in range(env.cols):
            mapped[r, c] = val_map.get(env.grid[r][c], 1)

    ax.imshow(mapped, cmap=cmap, vmin=0, vmax=3)
    if full_path:
        ys = [p[0] for p in full_path]
        xs = [p[1] for p in full_path]
        ax.plot(xs, ys, color="#118ab2", linewidth=2.2, alpha=0.9)

    ax.scatter(env.depot[1], env.depot[0], marker="*", s=220, c="#06d6a0", edgecolors="black", zorder=5)
    ax.text(env.depot[1], env.depot[0] - 0.55, "DEPO", ha="center", fontsize=7, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.8))

    order_rank = {tid: idx + 1 for idx, tid in enumerate(ordered_ids)}
    for t in env.targets:
        rank = order_rank.get(t.id, 0)
        ax.scatter(t.pos[1], t.pos[0], s=110, c="#073b4c", edgecolors="white", zorder=5)
        ax.text(t.pos[1], t.pos[0] + 0.65, f"{t.id}(#{rank})", ha="center", fontsize=7,
                fontweight="bold", color="#073b4c",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.85))

    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xticks(range(0, env.cols, 2))
    ax.set_yticks(range(0, env.rows, 2))


def run_all_experiments(
    config_path: str | Path = "config.json",
    output_dir: str | Path = "outputs",
) -> Path:
    """Menjalankan seluruh eksperimen Bagian V dan menyimpan tabel serta grafik."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    env = load_environment(config_path)
    nx_graph = build_networkx_graph(env)

    # ------------------------------------------------------------------
    # 1. Eksperimen Pencarian Jalur (5 pasangan titik, 10x eksekusi)
    # ------------------------------------------------------------------
    pairs: List[Tuple[str, Coord, Coord]] = [
        ("Depo -> P1", env.depot, env.targets[0].pos),
        ("Depo -> P2", env.depot, env.targets[1].pos),
        ("Depo -> P4", env.depot, env.targets[3].pos),
        ("P3 -> P7", env.targets[2].pos, env.targets[6].pos),
        ("P1 -> P8", env.targets[0].pos, env.targets[7].pos),
    ]

    exp1_rows = []
    for pair_name, start, goal in pairs:
        for algo_name in SEARCH_ALGORITHMS:
            times = []
            last_res = None
            for _ in range(10):
                last_res = run_search(env, start, goal, algorithm=algo_name)
                times.append(last_res.execution_time_ms)
            ok, msg = verify_with_networkx(env, last_res, graph=nx_graph)
            exp1_rows.append(
                {
                    "Pasangan Titik": pair_name,
                    "Algoritma": algo_name,
                    "Langkah": last_res.steps,
                    "Total Biaya": last_res.total_cost,
                    "Simpul Diperiksa": last_res.nodes_explored,
                    "Waktu Rata-rata (ms)": round(float(np.mean(times)), 4),
                    "Verifikasi NetworkX": "OK" if ok else msg,
                }
            )

    df_exp1 = pd.DataFrame(exp1_rows)
    df_exp1.to_csv(out_path / "exp1_pathfinding.csv", index=False)

    # Plot perbandingan biaya & simpul diperiksa
    fig1, axes1 = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    pivot_cost = df_exp1.pivot(index="Pasangan Titik", columns="Algoritma", values="Total Biaya")
    pivot_nodes = df_exp1.pivot(index="Pasangan Titik", columns="Algoritma", values="Simpul Diperiksa")
    pivot_cost.plot(kind="bar", ax=axes1[0], rot=18)
    axes1[0].set_title("Perbandingan Total Biaya Jalur", fontweight="bold")
    axes1[0].set_ylabel("Total Biaya Medan")
    axes1[0].grid(axis="y", linestyle="--", alpha=0.4)

    pivot_nodes.plot(kind="bar", ax=axes1[1], rot=18)
    axes1[1].set_title("Perbandingan Simpul Diperiksa", fontweight="bold")
    axes1[1].set_ylabel("Jumlah Simpul")
    axes1[1].grid(axis="y", linestyle="--", alpha=0.4)
    fig1.savefig(out_path / "pathfinding_comparison.png", dpi=150)
    plt.close(fig1)

    # Cari kasus di mana satu algoritma menghasilkan biaya > A*
    cost_diff_notes = []
    for pair_name, _, _ in pairs:
        sub = df_exp1[df_exp1["Pasangan Titik"] == pair_name]
        astar_cost = float(sub[sub["Algoritma"] == "A*"]["Total Biaya"].iloc[0])
        for _, row in sub.iterrows():
            if row["Algoritma"] != "A*" and row["Total Biaya"] > astar_cost:
                cost_diff_notes.append(
                    f"- **{pair_name}**: `{row['Algoritma']}` menghasilkan biaya **{row['Total Biaya']:.0f}** "
                    f"(vs `A*` = **{astar_cost:.0f}**)."
                )

    # ------------------------------------------------------------------
    # 2. Eksperimen Logika Fuzzy (>=5 kombinasi termasuk nilai batas)
    # ------------------------------------------------------------------
    fuzzy_sys = FuzzyPrioritySystem()
    fuzzy_fig = fuzzy_sys.plot_membership_functions(out_path / "fuzzy_membership.png")
    plt.close(fuzzy_fig)

    fuzzy_cases = [
        ("Batas Minimum (0, 0)", 0, 0),
        ("Batas Maksimum (100, 100)", 100, 100),
        ("Batas Silang 1 (0, 100)", 0, 100),
        ("Batas Silang 2 (100, 0)", 100, 0),
        ("Titik Tengah (50, 50)", 50, 50),
        ("Rendah-Normal (20, 40)", 20, 40),
        ("Tinggi-Normal (85, 55)", 85, 55),
    ]
    exp2_rows = []
    for label, u_val, t_val in fuzzy_cases:
        score, _ = fuzzy_sys.evaluate(u_val, t_val)
        exp2_rows.append(
            {
                "Kasus Uji": label,
                "Urgensi": u_val,
                "Kepadatan": t_val,
                "Skor Prioritas Fuzzy": score,
                "Kategori": fuzzy_sys.label_category(score),
            }
        )
    df_exp2 = pd.DataFrame(exp2_rows)
    df_exp2.to_csv(out_path / "exp2_fuzzy.csv", index=False)

    # Pembuktian 2 kondisi masukan fuzzy berbeda mengubah rute & urutan
    env_a = env.clone()
    sim_a = run_simulation(env_a, algorithm="A*")

    env_b = env.clone()
    # Kondisi B: P1, P2, P4 dibuat sangat tinggi; P3, P6, P7 dibuat rendah
    env_b.targets[0].urgency, env_b.targets[0].traffic = 95, 95   # P1 tinggi
    env_b.targets[1].urgency, env_b.targets[1].traffic = 95, 90   # P2 tinggi
    env_b.targets[3].urgency, env_b.targets[3].traffic = 95, 90   # P4 tinggi
    env_b.targets[2].urgency, env_b.targets[2].traffic = 10, 10   # P3 rendah
    env_b.targets[5].urgency, env_b.targets[5].traffic = 10, 10   # P6 rendah
    env_b.targets[6].urgency, env_b.targets[6].traffic = 15, 15   # P7 rendah
    env_b.targets[7].urgency, env_b.targets[7].traffic = 15, 15   # P8 rendah
    sim_b = run_simulation(env_b, algorithm="A*")

    fig_cmp, axes_cmp = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    _plot_route_on_ax(
        axes_cmp[0],
        env_a,
        sim_a.full_path,
        sim_a.ordered_target_ids,
        f"Kondisi Fuzzy A (Default)\nUrutan: {' -> '.join(sim_a.ordered_target_ids)}",
    )
    _plot_route_on_ax(
        axes_cmp[1],
        env_b,
        sim_b.full_path,
        sim_b.ordered_target_ids,
        f"Kondisi Fuzzy B (Prioritas Diubah)\nUrutan: {' -> '.join(sim_b.ordered_target_ids)}",
    )
    fig_cmp.savefig(out_path / "fuzzy_route_comparison.png", dpi=150)
    plt.close(fig_cmp)

    # ------------------------------------------------------------------
    # 3. Eksperimen GA: 4 kombinasi parameter x 5 seed berbeda
    # ------------------------------------------------------------------
    cost_matrix, _ = compute_all_pairs_paths(env, "A*")
    priorities = [fuzzy_sys.evaluate(t.urgency, t.traffic)[0] for t in env.targets]

    ga_configs = [
        {"name": "K1 (Pop=30, Gen=60, Mut=0.10)", "pop": 30, "gen": 60, "cr": 0.80, "mut": 0.10},
        {"name": "K2 (Pop=50, Gen=100, Mut=0.20)", "pop": 50, "gen": 100, "cr": 0.85, "mut": 0.20},
        {"name": "K3 (Pop=80, Gen=120, Mut=0.20)", "pop": 80, "gen": 120, "cr": 0.85, "mut": 0.20},
        {"name": "K4 (Pop=100, Gen=150, Mut=0.30)", "pop": 100, "gen": 150, "cr": 0.90, "mut": 0.30},
    ]
    seeds = [11, 22, 33, 44, 55]

    exp3_rows = []
    fig_conv, ax_conv = plt.subplots(figsize=(9, 5), constrained_layout=True)

    for cfg in ga_configs:
        objs = []
        times = []
        histories = []
        for s in seeds:
            res = run_genetic_algorithm(
                num_targets=len(env.targets),
                cost_matrix=cost_matrix,
                priorities=priorities,
                fuzzy_weight=env.fuzzy_weight,
                return_to_depot=env.return_to_depot,
                population_size=cfg["pop"],
                generations=cfg["gen"],
                crossover_rate=cfg["cr"],
                mutation_rate=cfg["mut"],
                seed=s,
            )
            objs.append(res.best_objective)
            times.append(res.execution_time_ms)
            histories.append(res.history_best)

        mean_curve = np.mean(np.array(histories), axis=0)
        ax_conv.plot(range(1, len(mean_curve) + 1), mean_curve, linewidth=2, label=cfg["name"])

        exp3_rows.append(
            {
                "Kombinasi": cfg["name"],
                "Terbaik (Min Obj)": round(float(np.min(objs)), 4),
                "Rata-rata Obj": round(float(np.mean(objs)), 4),
                "Simpangan Baku": round(float(np.std(objs, ddof=1)), 4),
                "Waktu Rata-rata (ms)": round(float(np.mean(times)), 2),
            }
        )

    ax_conv.set_title("Kurva Konvergensi Rata-rata GA (5 Seed per Kombinasi)", fontweight="bold")
    ax_conv.set_xlabel("Generasi")
    ax_conv.set_ylabel("Nilai Objektif Terbaik")
    ax_conv.grid(True, linestyle="--", alpha=0.4)
    ax_conv.legend()
    fig_conv.savefig(out_path / "ga_convergence.png", dpi=150)
    plt.close(fig_conv)

    df_exp3 = pd.DataFrame(exp3_rows)
    df_exp3.to_csv(out_path / "exp3_ga_params.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Eksperimen GA vs Brute Force pada 8 Tujuan
    # ------------------------------------------------------------------
    ga_best = run_genetic_algorithm(
        num_targets=len(env.targets),
        cost_matrix=cost_matrix,
        priorities=priorities,
        fuzzy_weight=env.fuzzy_weight,
        return_to_depot=env.return_to_depot,
        population_size=80,
        generations=120,
        crossover_rate=0.85,
        mutation_rate=0.20,
        seed=42,
    )
    bf_exact = solve_brute_force(
        num_targets=len(env.targets),
        cost_matrix=cost_matrix,
        priorities=priorities,
        fuzzy_weight=env.fuzzy_weight,
        return_to_depot=env.return_to_depot,
    )
    gap_pct = ((ga_best.best_objective - bf_exact.best_objective) / bf_exact.best_objective) * 100.0

    df_exp4 = pd.DataFrame(
        [
            {
                "Metode": "Genetic Algorithm (Pop=80, Gen=120)",
                "Urutan": " -> ".join(env.targets[i].id for i in ga_best.best_order),
                "Nilai Objektif": ga_best.best_objective,
                "Biaya Rute": ga_best.route_cost,
                "Penalti Fuzzy": ga_best.fuzzy_penalty,
                "Waktu Eksekusi (ms)": round(ga_best.execution_time_ms, 2),
                "Gap ke Optimal (%)": round(gap_pct, 4),
            },
            {
                "Metode": "Brute Force (8! = 40.320 permutasi)",
                "Urutan": " -> ".join(env.targets[i].id for i in bf_exact.best_order),
                "Nilai Objektif": bf_exact.best_objective,
                "Biaya Rute": bf_exact.route_cost,
                "Penalti Fuzzy": bf_exact.fuzzy_penalty,
                "Waktu Eksekusi (ms)": round(bf_exact.execution_time_ms, 2),
                "Gap ke Optimal (%)": 0.0,
            },
        ]
    )
    df_exp4.to_csv(out_path / "exp4_ga_vs_bruteforce.csv", index=False)

    # ------------------------------------------------------------------
    # Susun Ringkasan Markdown untuk Bahan Bab III & Bab IV Laporan
    # ------------------------------------------------------------------
    report_md = out_path / "experiments_report.md"
    lines = [
        "# Ringkasan Hasil Pengujian dan Eksperimen",
        "",
        "## 1. Perbandingan Algoritma Pencarian Jalur (5 Pasangan Titik, 10x Eksekusi)",
        "",
        _df_to_markdown(df_exp1),
        "",
        "### Kasus Perbedaan Biaya Antar Algoritma",
        *(cost_diff_notes if cost_diff_notes else ["- Semua algoritma menghasilkan biaya identik pada pasangan yang diuji."]),
        "",
        "## 2. Pengujian Logika Fuzzy (Termasuk Nilai Batas)",
        "",
        _df_to_markdown(df_exp2),
        "",
        "### Bukti Perubahan Rute Akibat Masukan Fuzzy Berbeda",
        f"- **Kondisi A (Default)**: Urutan = `{' -> '.join(sim_a.ordered_target_ids)}`, Biaya Rute = `{sim_a.total_route_cost:.0f}`, Penalti Fuzzy = `{sim_a.ga_result.fuzzy_penalty:.2f}`",
        f"- **Kondisi B (Prioritas Diubah)**: Urutan = `{' -> '.join(sim_b.ordered_target_ids)}`, Biaya Rute = `{sim_b.total_route_cost:.0f}`, Penalti Fuzzy = `{sim_b.ga_result.fuzzy_penalty:.2f}`",
        "",
        "## 3. Pengujian Parameter Genetic Algorithm (4 Kombinasi x 5 Seed)",
        "",
        _df_to_markdown(df_exp3),
        "",
        "## 4. Perbandingan GA vs Brute Force pada 8 Tujuan",
        "",
        _df_to_markdown(df_exp4),
        "",
        "## Daftar Berkas Grafik yang Dihasilkan",
        "- `pathfinding_comparison.png`",
        "- `fuzzy_membership.png`",
        "- `fuzzy_route_comparison.png`",
        "- `ga_convergence.png`",
    ]
    report_md.write_text("\n".join(lines), encoding="utf-8")
    return report_md
