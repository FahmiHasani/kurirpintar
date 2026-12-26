"""
Modul Lingkungan Kota (Grid 2D Berbobot) untuk Simulasi Kurir Paket Cerdas.
Memuat peta, depot, daftar tujuan, serta parameter dari berkas JSON eksternal.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

Coord = Tuple[int, int]

TERRAIN_LABELS: Dict[int, str] = {
    0: "Gedung / Rintangan",
    1: "Jalan Lancar (Biaya 1)",
    3: "Jalan Macet (Biaya 3)",
    5: "Jalan Rusak / Banjir (Biaya 5)",
}


@dataclass
class TargetPoint:
    """Merepresentasikan satu titik alamat pengiriman paket."""

    id: str
    name: str
    pos: Coord
    urgency: float
    traffic: float
    fuzzy_priority: float = 0.0


@dataclass
class CityEnvironment:
    """Model lingkungan grid berbobot untuk simulasi agen kurir."""

    grid: List[List[int]]
    depot: Coord
    depot_name: str
    targets: List[TargetPoint]
    return_to_depot: bool = True
    fuzzy_weight: float = 1.5
    default_algorithm: str = "A*"
    ga_params: Dict[str, float] = field(default_factory=dict)
    project_title: str = "Simulasi Rute Kurir Pengantar Paket Cerdas"

    def __post_init__(self) -> None:
        self.rows = len(self.grid)
        self.cols = len(self.grid[0]) if self.rows > 0 else 0
        self.validate()

    @property
    def min_step_cost(self) -> int:
        """Mengembalikan biaya langkah terkecil (> 0) pada grid untuk heuristik admissible."""
        positive_costs = [
            cell for row in self.grid for cell in row if cell > 0
        ]
        return min(positive_costs) if positive_costs else 1

    def validate(self) -> None:
        """Memvalidasi batas minimum spesifikasi tugas besar."""
        if self.rows < 15 or self.cols < 15:
            raise ValueError(
                f"Ukuran grid minimal 15x15, terdeteksi {self.rows}x{self.cols}."
            )
        if not self.is_walkable(self.depot):
            raise ValueError(f"Posisi depot {self.depot} berada di atas rintangan!")
        for t in self.targets:
            if not self.is_walkable(t.pos):
                raise ValueError(
                    f"Posisi tujuan {t.id} {t.pos} berada di atas rintangan!"
                )

    def in_bounds(self, pos: Coord) -> bool:
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols

    def get_cost(self, pos: Coord) -> int:
        r, c = pos
        return self.grid[r][c]

    def set_cell(self, pos: Coord, value: int) -> bool:
        """Mengubah tipe sel secara dinamis (tidak mengizinkan menutup depot/target)."""
        if pos == self.depot or any(t.pos == pos for t in self.targets):
            if value == 0:
                return False
        if self.in_bounds(pos) and value in TERRAIN_LABELS:
            self.grid[pos[0]][pos[1]] = value
            return True
        return False

    def is_walkable(self, pos: Coord) -> bool:
        return self.in_bounds(pos) and self.get_cost(pos) > 0

    def neighbors(self, pos: Coord) -> List[Coord]:
        """Mengembalikan tetangga 4 arah (Atas, Bawah, Kiri, Kanan) yang dapat dilalui."""
        r, c = pos
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [nxt for nxt in candidates if self.is_walkable(nxt)]

    def clone(self) -> "CityEnvironment":
        return copy.deepcopy(self)


def load_environment(config_path: str | Path = "config.json") -> CityEnvironment:
    """Memuat konfigurasi peta dan parameter simulasi dari berkas JSON."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    depot_pos = tuple(data["depot"]["pos"])
    targets = [
        TargetPoint(
            id=item["id"],
            name=item["name"],
            pos=tuple(item["pos"]),
            urgency=float(item["urgency"]),
            traffic=float(item["traffic"]),
        )
        for item in data["targets"]
    ]

    return CityEnvironment(
        grid=data["grid"],
        depot=(depot_pos[0], depot_pos[1]),
        depot_name=data["depot"].get("name", "Depo Utama"),
        targets=targets,
        return_to_depot=bool(data.get("return_to_depot", True)),
        fuzzy_weight=float(data.get("fuzzy_weight", 1.5)),
        default_algorithm=str(data.get("default_algorithm", "A*")),
        ga_params=dict(data.get("ga_params", {})),
        project_title=str(
            data.get(
                "project_title",
                "Simulasi Rute Kurir Pengantar Paket Cerdas",
            )
        ),
    )
