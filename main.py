"""
Program Utama (Entry Point) Sistem Agen Cerdas Terpadu:
Kurir Pengantar Paket di Kota (A*, BFS, Greedy, Logika Fuzzy, Genetic Algorithm).

Cara penggunaan:
- python main.py                 -> Membuka aplikasi GUI interaktif
- python main.py --experiments   -> Menjalankan seluruh eksperimen laporan (Bagian V)
- python main.py --cli           -> Menjalankan simulasi ringkas di terminal
"""

from __future__ import annotations

import argparse
from pathlib import Path

from environment import load_environment
from experiments import run_all_experiments
from simulator import run_simulation


def run_cli(config_path: str | Path, algorithm: str, with_brute_force: bool) -> None:
    """Menjalankan simulasi sekali melalui terminal."""
    env = load_environment(config_path)
    out = run_simulation(env, algorithm=algorithm, with_brute_force=with_brute_force)

    print(f"=== {env.project_title} ===")
    print(f"Algoritma Pencarian : {out.algorithm} ({out.nx_summary})")
    print(f"Urutan Kunjungan    : DEPO -> {' -> '.join(out.ordered_target_ids)}"
          + (" -> DEPO" if env.return_to_depot else ""))
    print(f"Total Langkah       : {out.total_steps}")
    print(f"Total Biaya Medan   : {out.total_route_cost:.0f}")
    print(f"Penalti Fuzzy       : {out.ga_result.fuzzy_penalty:.2f}")
    print(f"Nilai Objektif GA   : {out.ga_result.best_objective:.4f} (Fitness: {out.ga_result.best_fitness:.6f})")
    print(f"Simpul Diperiksa    : {out.total_nodes_explored}")
    print(f"Waktu Pencarian     : {out.total_search_time_ms:.2f} ms | Waktu GA: {out.ga_result.execution_time_ms:.2f} ms")
    if out.brute_force_result is not None:
        bf = out.brute_force_result
        bf_order = " -> ".join(env.targets[i].id for i in bf.best_order)
        print(f"Brute Force (8!)    : {bf_order} | Obj={bf.best_objective:.4f} | Waktu={bf.execution_time_ms:.2f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulasi Rute Kurir Pengantar Paket Cerdas (A*, BFS, Greedy, Fuzzy, GA)"
    )
    parser.add_argument(
        "--config", default="config.json", help="Lokasi berkas konfigurasi JSON (default: config.json)"
    )
    parser.add_argument(
        "--experiments", action="store_true", help="Jalankan seluruh eksperimen Bagian V ke folder outputs/"
    )
    parser.add_argument(
        "--cli", action="store_true", help="Jalankan simulasi di terminal tanpa GUI"
    )
    parser.add_argument(
        "--algo", default="A*", choices=["A*", "BFS", "Greedy"], help="Algoritma pencarian untuk mode --cli"
    )
    parser.add_argument(
        "--brute-force", action="store_true", help="Sertakan pembanding Brute Force (8!) di mode --cli"
    )
    args = parser.parse_args()

    if args.experiments:
        report = run_all_experiments(args.config, "outputs")
        print(f"Eksperimen selesai! Laporan & grafik tersimpan di: {report.resolve()}")
    elif args.cli:
        run_cli(args.config, args.algo, args.brute_force)
    else:
        from gui import CourierSimulatorGUI

        app = CourierSimulatorGUI(args.config)
        app.run()


if __name__ == "__main__":
    main()
