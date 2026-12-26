"""
Antarmuka Pengguna Grafis (GUI) Interaktif menggunakan Tkinter + Matplotlib.
Mendukung:
- Pemilihan algoritma pencarian (A*, BFS, Greedy)
- Pengaturan masukan Fuzzy per target & preset skenario pembanding
- Pengeditan peta langsung dengan klik sel (ubah rintangan/biaya medan)
- Visualisasi rute & animasi pergerakan kurir langkah demi langkah
- Menjalankan eksperimen otomatis untuk laporan
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from environment import CityEnvironment, TERRAIN_LABELS, load_environment
from experiments import run_all_experiments
from fuzzy_logic import FuzzyPrioritySystem
from simulator import SimulationOutput, run_simulation


class CourierSimulatorGUI:
    """Aplikasi GUI utama untuk simulasi rute kurir paket cerdas."""

    def __init__(self, config_path: str | Path = "config.json") -> None:
        self.config_path = Path(config_path)
        self.env: CityEnvironment = load_environment(self.config_path)
        self.fuzzy_sys = FuzzyPrioritySystem()
        self.last_output: Optional[SimulationOutput] = None
        self.anim_after_id: Optional[str] = None
        self.anim_index: int = 0
        self.courier_marker = None

        self.root = tk.Tk()
        self.root.title("Simulasi Kurir Pengantar Paket Cerdas (A*, BFS, Greedy, Fuzzy, GA)")
        self.root.geometry("1340x820")
        self.root.minsize(1150, 720)

        self._build_variables()
        self._build_layout()
        self._update_fuzzy_preview()
        self.run_and_draw()

    def _build_variables(self) -> None:
        self.algo_var = tk.StringVar(value=self.env.default_algorithm)
        self.selected_target_var = tk.StringVar(value=self.env.targets[0].id)
        self.urgency_var = tk.DoubleVar(value=self.env.targets[0].urgency)
        self.traffic_var = tk.DoubleVar(value=self.env.targets[0].traffic)
        self.fuzzy_preview_var = tk.StringVar(value="")

        self.brush_var = tk.StringVar(value="view")
        self.pop_var = tk.IntVar(value=int(self.env.ga_params.get("population_size", 80)))
        self.gen_var = tk.IntVar(value=int(self.env.ga_params.get("generations", 120)))
        self.mut_var = tk.DoubleVar(value=float(self.env.ga_params.get("mutation_rate", 0.2)))
        self.seed_var = tk.IntVar(value=int(self.env.ga_params.get("seed", 42)))
        self.brute_force_var = tk.BooleanVar(value=False)

    def _build_layout(self) -> None:
        main_frame = ttk.Frame(self.root, padding=8)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Panel kiri (kontrol)
        left_panel = ttk.Frame(main_frame, width=360)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left_panel.pack_propagate(False)

        # 1. Algoritma Pencarian
        algo_box = ttk.LabelFrame(left_panel, text="1. Algoritma Pencarian Jalur", padding=8)
        algo_box.pack(fill=tk.X, pady=(0, 6))
        algo_row = ttk.Frame(algo_box)
        algo_row.pack(fill=tk.X)
        for algo in ("A*", "BFS", "Greedy"):
            ttk.Radiobutton(
                algo_row, text=algo, value=algo, variable=self.algo_var
            ).pack(side=tk.LEFT, padx=(0, 14))

        # 2. Pengaturan Masukan Fuzzy
        fuzzy_box = ttk.LabelFrame(left_panel, text="2. Masukan Logika Fuzzy (Per Paket)", padding=8)
        fuzzy_box.pack(fill=tk.X, pady=(0, 6))

        target_row = ttk.Frame(fuzzy_box)
        target_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(target_row, text="Pilih Paket:").pack(side=tk.LEFT)
        target_ids = [t.id for t in self.env.targets]
        self.target_combo = ttk.Combobox(
            target_row, textvariable=self.selected_target_var, values=target_ids, state="readonly", width=10
        )
        self.target_combo.pack(side=tk.LEFT, padx=6)
        self.target_combo.bind("<<ComboboxSelected>>", self._on_target_selected)

        ttk.Label(fuzzy_box, text="Urgensi Pengiriman (0 - 100):").pack(anchor=tk.W)
        urg_scale = ttk.Scale(
            fuzzy_box, from_=0, to=100, variable=self.urgency_var,
            command=lambda _v: self._on_fuzzy_slider_changed()
        )
        urg_scale.pack(fill=tk.X)

        ttk.Label(fuzzy_box, text="Kepadatan Lalu Lintas (0 - 100):").pack(anchor=tk.W, pady=(4, 0))
        trf_scale = ttk.Scale(
            fuzzy_box, from_=0, to=100, variable=self.traffic_var,
            command=lambda _v: self._on_fuzzy_slider_changed()
        )
        trf_scale.pack(fill=tk.X)

        ttk.Label(
            fuzzy_box, textvariable=self.fuzzy_preview_var, foreground="#0b5394", font=("Segoe UI", 9, "bold")
        ).pack(anchor=tk.W, pady=(4, 4))

        preset_row = ttk.Frame(fuzzy_box)
        preset_row.pack(fill=tk.X)
        ttk.Button(
            preset_row, text="Preset Fuzzy A", command=self._apply_preset_a
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        ttk.Button(
            preset_row, text="Preset Fuzzy B", command=self._apply_preset_b
        ).pack(side=tk.LEFT, expand=True, fill=tk.X)

        # 3. Edit Peta Interaktif
        map_box = ttk.LabelFrame(left_panel, text="3. Edit Peta / Rintangan (Klik Grid)", padding=8)
        map_box.pack(fill=tk.X, pady=(0, 6))
        brushes = [
            ("Lihat Saja (Non-Edit)", "view"),
            ("Gedung / Rintangan (0)", "0"),
            ("Jalan Lancar (1)", "1"),
            ("Jalan Macet (3)", "3"),
            ("Jalan Rusak / Banjir (5)", "5"),
        ]
        for label, val in brushes:
            ttk.Radiobutton(map_box, text=label, value=val, variable=self.brush_var).pack(anchor=tk.W)
        ttk.Button(map_box, text="Reset Peta dari Config", command=self._reset_map).pack(
            fill=tk.X, pady=(6, 0)
        )

        # 4. Parameter Genetic Algorithm
        ga_box = ttk.LabelFrame(left_panel, text="4. Parameter Genetic Algorithm", padding=8)
        ga_box.pack(fill=tk.X, pady=(0, 6))

        grid_ga = ttk.Frame(ga_box)
        grid_ga.pack(fill=tk.X)
        fields = [
            ("Populasi:", self.pop_var, 0, 0),
            ("Generasi:", self.gen_var, 0, 2),
            ("Mutasi:", self.mut_var, 1, 0),
            ("Seed:", self.seed_var, 1, 2),
        ]
        for lbl, var, r, c in fields:
            ttk.Label(grid_ga, text=lbl).grid(row=r, column=c, sticky=tk.W, pady=2)
            ttk.Entry(grid_ga, textvariable=var, width=7).grid(row=r, column=c + 1, padx=(2, 8), pady=2)

        ttk.Checkbutton(
            ga_box, text="Bandingkan dengan Brute Force (8!)", variable=self.brute_force_var
        ).pack(anchor=tk.W, pady=(4, 0))

        # 5. Tombol Eksekusi
        action_box = ttk.Frame(left_panel)
        action_box.pack(fill=tk.X, pady=(4, 4))
        ttk.Button(
            action_box, text="Jalankan Simulasi", command=self.run_and_draw
        ).pack(fill=tk.X, pady=(0, 4))
        ttk.Button(
            action_box, text="Animasi Pergerakan Kurir", command=self.start_animation
        ).pack(fill=tk.X, pady=(0, 4))
        ttk.Button(
            action_box, text="Jalankan Semua Eksperimen Laporan", command=self._run_experiments_gui
        ).pack(fill=tk.X)

        # Panel kanan (Peta + Ringkasan)
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(figsize=(7.6, 6.2))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self._on_map_click)

        # Kotak ringkasan hasil
        summary_box = ttk.LabelFrame(right_panel, text="Hasil & Statistik Sistem Terpadu", padding=6)
        summary_box.pack(fill=tk.X, pady=(6, 0))

        self.summary_text = tk.Text(summary_box, height=9, font=("Consolas", 9), wrap=tk.WORD)
        self.summary_text.pack(fill=tk.X)

    def _get_selected_target_index(self) -> int:
        tid = self.selected_target_var.get()
        for idx, t in enumerate(self.env.targets):
            if t.id == tid:
                return idx
        return 0

    def _on_target_selected(self, _event=None) -> None:
        idx = self._get_selected_target_index()
        t = self.env.targets[idx]
        self.urgency_var.set(t.urgency)
        self.traffic_var.set(t.traffic)
        self._update_fuzzy_preview()

    def _on_fuzzy_slider_changed(self) -> None:
        idx = self._get_selected_target_index()
        self.env.targets[idx].urgency = round(float(self.urgency_var.get()), 1)
        self.env.targets[idx].traffic = round(float(self.traffic_var.get()), 1)
        self._update_fuzzy_preview()

    def _update_fuzzy_preview(self) -> None:
        u = float(self.urgency_var.get())
        t = float(self.traffic_var.get())
        score, _ = self.fuzzy_sys.evaluate(u, t)
        cat = self.fuzzy_sys.label_category(score)
        self.fuzzy_preview_var.set(
            f"U={u:.0f}, K={t:.0f}  ->  Prioritas Fuzzy: {score:.2f} ({cat})"
        )

    def _apply_preset_a(self) -> None:
        fresh = load_environment(self.config_path)
        for i, t in enumerate(fresh.targets):
            self.env.targets[i].urgency = t.urgency
            self.env.targets[i].traffic = t.traffic
        self._on_target_selected()
        self.run_and_draw()

    def _apply_preset_b(self) -> None:
        # Mengubah urgensi & kepadatan beberapa tujuan secara signifikan
        overrides = {
            "P1": (95, 95),
            "P2": (95, 90),
            "P3": (10, 10),
            "P4": (95, 90),
            "P5": (50, 50),
            "P6": (10, 10),
            "P7": (15, 15),
            "P8": (15, 15),
        }
        for t in self.env.targets:
            if t.id in overrides:
                t.urgency, t.traffic = overrides[t.id]
        self._on_target_selected()
        self.run_and_draw()

    def _reset_map(self) -> None:
        fresh = load_environment(self.config_path)
        self.env.grid = fresh.grid
        self.run_and_draw()

    def _on_map_click(self, event) -> None:
        brush = self.brush_var.get()
        if brush == "view" or event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        col = int(round(event.xdata))
        row = int(round(event.ydata))
        if self.env.set_cell((row, col), int(brush)):
            self.run_and_draw()
        else:
            messagebox.showwarning(
                "Tidak Diizinkan",
                "Titik Depo dan 8 titik tujuan tidak boleh ditutup dengan rintangan.",
            )

    def run_and_draw(self) -> None:
        self._stop_animation()
        ga_override = {
            "population_size": max(10, int(self.pop_var.get())),
            "generations": max(10, int(self.gen_var.get())),
            "mutation_rate": min(1.0, max(0.0, float(self.mut_var.get()))),
            "seed": int(self.seed_var.get()),
        }
        try:
            output = run_simulation(
                self.env,
                algorithm=self.algo_var.get(),
                ga_override=ga_override,
                with_brute_force=bool(self.brute_force_var.get()),
            )
        except Exception as exc:
            messagebox.showerror("Kesalahan Simulasi", str(exc))
            return

        self.last_output = output
        self._draw_map(output)
        self._update_summary(output)

    def _draw_map(self, output: SimulationOutput) -> None:
        self.ax.clear()
        self.courier_marker = None

        cmap = ListedColormap(["#2b2d42", "#edf2f4", "#ffd166", "#ef476f"])
        mapped = np.zeros((self.env.rows, self.env.cols), dtype=int)
        val_map = {0: 0, 1: 1, 3: 2, 5: 3}
        for r in range(self.env.rows):
            for c in range(self.env.cols):
                mapped[r, c] = val_map.get(self.env.grid[r][c], 1)

        self.ax.imshow(mapped, cmap=cmap, vmin=0, vmax=3)
        self.ax.set_xticks(np.arange(-0.5, self.env.cols, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.env.rows, 1), minor=True)
        self.ax.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=0.5)
        self.ax.tick_params(which="minor", bottom=False, left=False)
        self.ax.set_xticks(range(0, self.env.cols, 2))
        self.ax.set_yticks(range(0, self.env.rows, 2))

        # Gambar jalur rute kurir
        if output.full_path:
            ys = [p[0] for p in output.full_path]
            xs = [p[1] for p in output.full_path]
            self.ax.plot(xs, ys, color="#118ab2", linewidth=2.5, alpha=0.85, zorder=3)

        # Gambar Depo
        dr, dc = self.env.depot
        self.ax.scatter(dc, dr, marker="*", s=280, c="#06d6a0", edgecolors="black", zorder=5)
        self.ax.text(
            dc, dr - 0.55, "DEPO", ha="center", va="center", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="#06d6a0", ec="black", alpha=0.9), zorder=6
        )

        # Gambar 8 Titik Tujuan dengan nomor urut kunjungan & skor fuzzy
        order_rank = {tid: idx + 1 for idx, tid in enumerate(output.ordered_target_ids)}
        cat_colors = {"Tinggi": "#d90429", "Sedang": "#f77f00", "Rendah": "#2a9d8f"}

        for idx, t in enumerate(self.env.targets):
            rank = order_rank.get(t.id, 0)
            cat = output.priority_categories[idx]
            color = cat_colors.get(cat, "#073b4c")
            self.ax.scatter(
                t.pos[1], t.pos[0], s=145, c=color, edgecolors="white", linewidths=1.5, zorder=5
            )
            self.ax.text(
                t.pos[1], t.pos[0] + 0.62,
                f"{t.id} [#{rank}] ({output.priorities[idx]:.0f})",
                ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1d3557",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=color, alpha=0.9), zorder=6
            )

        legend_items = [
            Patch(facecolor="#2b2d42", edgecolor="gray", label="Gedung (0)"),
            Patch(facecolor="#edf2f4", edgecolor="gray", label="Lancar (1)"),
            Patch(facecolor="#ffd166", edgecolor="gray", label="Macet (3)"),
            Patch(facecolor="#ef476f", edgecolor="gray", label="Banjir (5)"),
        ]
        self.ax.legend(handles=legend_items, loc="upper right", fontsize=7.5, framealpha=0.92)
        self.ax.set_title(
            f"Algoritma: {output.algorithm} | Urutan: DEPO -> {' -> '.join(output.ordered_target_ids)}"
            + (" -> DEPO" if self.env.return_to_depot else ""),
            fontsize=10,
            fontweight="bold",
        )
        self.fig.tight_layout()
        self.canvas.draw()

    def _update_summary(self, output: SimulationOutput) -> None:
        lines: List[str] = [
            f"Algoritma Pencarian : {output.algorithm} | {output.nx_summary}",
            f"Urutan Kunjungan GA : DEPO -> {' -> '.join(output.ordered_target_ids)}"
            + (" -> DEPO" if self.env.return_to_depot else ""),
            f"Total Langkah       : {output.total_steps} langkah | Total Biaya Medan: {output.total_route_cost:.0f}",
            f"Penalti Fuzzy       : {output.ga_result.fuzzy_penalty:.2f} | Nilai Objektif: {output.ga_result.best_objective:.2f} (Fitness: {output.ga_result.best_fitness:.6f})",
            f"Simpul Diperiksa    : {output.total_nodes_explored} | Waktu Search: {output.total_search_time_ms:.2f} ms | Waktu GA: {output.ga_result.execution_time_ms:.2f} ms",
        ]
        if output.brute_force_result is not None:
            bf = output.brute_force_result
            bf_order = " -> ".join(self.env.targets[i].id for i in bf.best_order)
            gap = ((output.ga_result.best_objective - bf.best_objective) / bf.best_objective) * 100.0
            lines.append(
                f"Brute Force (8!)    : Obj={bf.best_objective:.2f} ({bf_order}) | Waktu={bf.execution_time_ms:.2f} ms | Gap GA={gap:.2f}%"
            )

        lines.append("-" * 92)
        detail_parts = []
        for idx, t in enumerate(self.env.targets):
            detail_parts.append(
                f"{t.id}(U:{t.urgency:.0f},K:{t.traffic:.0f}->P:{output.priorities[idx]:.1f}[{output.priority_categories[idx]}])"
            )
        lines.append("Detail Paket: " + " | ".join(detail_parts[:4]))
        lines.append("              " + " | ".join(detail_parts[4:]))

        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, "\n".join(lines))

    def start_animation(self) -> None:
        if self.last_output is None or not self.last_output.full_path:
            self.run_and_draw()
        self._stop_animation()
        self.anim_index = 0
        self._step_animation()

    def _stop_animation(self) -> None:
        if self.anim_after_id is not None:
            self.root.after_cancel(self.anim_after_id)
            self.anim_after_id = None

    def _step_animation(self) -> None:
        if self.last_output is None or not self.last_output.full_path:
            return
        path = self.last_output.full_path
        if self.anim_index >= len(path):
            self.anim_after_id = None
            return

        r, c = path[self.anim_index]
        if self.courier_marker is not None:
            self.courier_marker.remove()
        (self.courier_marker,) = self.ax.plot(
            c, r, marker="o", markersize=11, color="#ff006e", markeredgecolor="yellow", markeredgewidth=2, zorder=10
        )
        self.canvas.draw_idle()
        self.anim_index += 1
        self.anim_after_id = self.root.after(70, self._step_animation)

    def _run_experiments_gui(self) -> None:
        try:
            report_path = run_all_experiments(self.config_path, "outputs")
            messagebox.showinfo(
                "Eksperimen Selesai",
                f"Seluruh tabel CSV, grafik PNG, dan laporan ringkasan berhasil disimpan di:\n{report_path.resolve()}",
            )
        except Exception as exc:
            messagebox.showerror("Gagal Menjalankan Eksperimen", str(exc))

    def run(self) -> None:
        self.root.mainloop()
