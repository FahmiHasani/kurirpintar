"""
Modul Logika Fuzzy (Mamdani) untuk Menentukan Skor Prioritas Pengiriman Paket.
- 2 Masukan: Urgensi Pengiriman (0-100) & Kepadatan Lalu Lintas (0-100)
- 1 Keluaran: Skor Prioritas Pengiriman (0-100)
- Masing-masing variabel memiliki 3 himpunan fuzzy dengan total 9 aturan lengkap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


def trimf(x: np.ndarray, abc: Tuple[float, float, float]) -> np.ndarray:
    """Fungsi keanggotaan segitiga (triangular)."""
    a, b, c = abc
    y = np.zeros_like(x, dtype=float)
    if b > a:
        mask1 = (x >= a) & (x <= b)
        y[mask1] = (x[mask1] - a) / (b - a)
    if c > b:
        mask2 = (x >= b) & (x <= c)
        y[mask2] = (c - x[mask2]) / (c - b)
    y[x == b] = 1.0
    return np.clip(y, 0.0, 1.0)


def trapmf(x: np.ndarray, abcd: Tuple[float, float, float, float]) -> np.ndarray:
    """Fungsi keanggotaan trapesium (trapezoidal)."""
    a, b, c, d = abcd
    y = np.zeros_like(x, dtype=float)
    if b > a:
        mask1 = (x >= a) & (x < b)
        y[mask1] = (x[mask1] - a) / (b - a)
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        mask2 = (x > c) & (x <= d)
        y[mask2] = (d - x[mask2]) / (d - c)
    return np.clip(y, 0.0, 1.0)


class FuzzyPrioritySystem:
    """Sistem Inferensi Fuzzy Mamdani untuk penentuan prioritas pengiriman."""

    def __init__(self) -> None:
        self.universe = np.linspace(0.0, 100.0, 201)

        # Himpunan fuzzy Masukan 1: Urgensi Pengiriman
        self.urgency_sets: Dict[str, np.ndarray] = {
            "Rendah": trapmf(self.universe, (0, 0, 20, 45)),
            "Sedang": trimf(self.universe, (25, 50, 75)),
            "Tinggi": trapmf(self.universe, (55, 80, 100, 100)),
        }

        # Himpunan fuzzy Masukan 2: Kepadatan Lalu Lintas Tujuan
        self.traffic_sets: Dict[str, np.ndarray] = {
            "Sepi": trapmf(self.universe, (0, 0, 20, 45)),
            "Normal": trimf(self.universe, (25, 50, 75)),
            "Padat": trapmf(self.universe, (55, 80, 100, 100)),
        }

        # Himpunan fuzzy Keluaran: Skor Prioritas Pengiriman
        self.priority_sets: Dict[str, np.ndarray] = {
            "Rendah": trimf(self.universe, (0, 15, 45)),
            "Sedang": trimf(self.universe, (25, 50, 75)),
            "Tinggi": trimf(self.universe, (55, 85, 100)),
        }

        # 9 Aturan Lengkap (3 x 3 kombinasi)
        self.rules: List[Tuple[str, str, str]] = [
            ("Rendah", "Sepi", "Rendah"),
            ("Rendah", "Normal", "Rendah"),
            ("Rendah", "Padat", "Sedang"),
            ("Sedang", "Sepi", "Rendah"),
            ("Sedang", "Normal", "Sedang"),
            ("Sedang", "Padat", "Tinggi"),
            ("Tinggi", "Sepi", "Sedang"),
            ("Tinggi", "Normal", "Tinggi"),
            ("Tinggi", "Padat", "Tinggi"),
        ]

    def _fuzzify_point(
        self, value: float, sets: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        clipped = float(np.clip(value, 0.0, 100.0))
        return {
            name: float(np.interp(clipped, self.universe, mf))
            for name, mf in sets.items()
        }

    def evaluate(
        self, urgency: float, traffic: float
    ) -> Tuple[float, Dict[str, Dict[str, float]]]:
        """
        Menghitung skor prioritas crisp (0-100) dengan metode Mamdani & defuzzifikasi centroid.
        Mengembalikan (skor_prioritas, detail_derajat_keanggotaan).
        """
        u_deg = self._fuzzify_point(urgency, self.urgency_sets)
        t_deg = self._fuzzify_point(traffic, self.traffic_sets)

        aggregated = np.zeros_like(self.universe, dtype=float)
        for u_label, t_label, out_label in self.rules:
            firing_strength = min(u_deg[u_label], t_deg[t_label])
            if firing_strength > 0.0:
                clipped_out = np.minimum(firing_strength, self.priority_sets[out_label])
                aggregated = np.maximum(aggregated, clipped_out)

        denom = float(np.sum(aggregated))
        if denom == 0.0:
            crisp = 50.0
        else:
            crisp = float(np.sum(self.universe * aggregated) / denom)

        details = {"urgency": u_deg, "traffic": t_deg}
        return round(crisp, 2), details

    def label_category(self, score: float) -> str:
        """Mengembalikan label kategori dominan untuk skor prioritas."""
        deg = self._fuzzify_point(score, self.priority_sets)
        return max(deg, key=deg.get)  # type: ignore[arg-type]

    def plot_membership_functions(
        self, save_path: Optional[str | Path] = None
    ) -> plt.Figure:
        """Membuat grafik 3 subplot fungsi keanggotaan (2 masukan + 1 keluaran)."""
        fig, axes = plt.subplots(3, 1, figsize=(8, 9), constrained_layout=True)

        configs = [
            (axes[0], "Masukan 1: Urgensi Pengiriman", self.urgency_sets, "Nilai Urgensi (0-100)"),
            (axes[1], "Masukan 2: Kepadatan Lalu Lintas", self.traffic_sets, "Nilai Kepadatan (0-100)"),
            (axes[2], "Keluaran: Skor Prioritas Pengiriman", self.priority_sets, "Skor Prioritas (0-100)"),
        ]

        colors = ["#2b8cbe", "#f09436", "#d7301f"]
        for ax, title, sets, xlabel in configs:
            for (name, mf), color in zip(sets.items(), colors):
                ax.plot(self.universe, mf, label=name, linewidth=2.2, color=color)
                ax.fill_between(self.universe, 0, mf, alpha=0.12, color=color)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Derajat Keanggotaan")
            ax.set_ylim(-0.05, 1.1)
            ax.set_xlim(0, 100)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(loc="upper right")

        if save_path is not None:
            fig.savefig(save_path, dpi=150)
        return fig
