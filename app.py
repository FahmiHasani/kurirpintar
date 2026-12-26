"""
Aplikasi Web (Streamlit) - Simulasi Rute Kurir Pengantar Paket Cerdas.
Memakai modul yang sama dengan versi desktop: A*, BFS, Greedy, Logika Fuzzy, dan GA.

Jalankan lokal :  streamlit run app.py
Deploy online  :  Streamlit Community Cloud (share.streamlit.io) -> pilih repo ini, file utama app.py
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from environment import TERRAIN_LABELS, load_environment  # noqa: E402
from fuzzy_logic import FuzzyPrioritySystem  # noqa: E402
from pathfinding import SEARCH_ALGORITHMS, run_search, verify_with_networkx  # noqa: E402
from simulator import run_simulation  # noqa: E402

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
CMAP = ListedColormap(["#2b2d42", "#edf2f4", "#ffd166", "#ef476f"])
VAL_MAP = {0: 0, 1: 1, 3: 2, 5: 3}
CAT_COLORS = {"Tinggi": "#d90429", "Sedang": "#f77f00", "Rendah": "#2a9d8f"}
PRESET_B = {
    "P1": (95, 95), "P2": (95, 90), "P3": (10, 10), "P4": (95, 90),
    "P5": (50, 50), "P6": (10, 10), "P7": (15, 15), "P8": (15, 15),
}

st.set_page_config(page_title="Kurir Paket Cerdas", page_icon="🚚", layout="wide")


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
@st.cache_data
def base_config():
    env = load_environment(CONFIG_PATH)
    return env


BASE = base_config()


def init_state():
    if "grid" not in st.session_state:
        st.session_state.grid = copy.deepcopy(BASE.grid)
    for t in BASE.targets:
        st.session_state.setdefault(f"u_{t.id}", int(t.urgency))
        st.session_state.setdefault(f"k_{t.id}", int(t.traffic))


def preset_a():
    for t in BASE.targets:
        st.session_state[f"u_{t.id}"] = int(t.urgency)
        st.session_state[f"k_{t.id}"] = int(t.traffic)


def preset_b():
    for tid, (u, k) in PRESET_B.items():
        st.session_state[f"u_{tid}"] = u
        st.session_state[f"k_{tid}"] = k


def reset_map():
    st.session_state.grid = copy.deepcopy(BASE.grid)


def edit_cell():
    r, c = int(st.session_state.edit_r), int(st.session_state.edit_c)
    val = int(st.session_state.edit_val.split(" ")[0])
    protected = [BASE.depot] + [t.pos for t in BASE.targets]
    if val == 0 and (r, c) in protected:
        st.session_state.edit_msg = "Depo dan titik tujuan tidak boleh dijadikan gedung."
        return
    st.session_state.grid[r][c] = val
    st.session_state.edit_msg = f"Sel ({r}, {c}) diubah menjadi {TERRAIN_LABELS[val]}."


def build_env(fuzzy_weight: float):
    env = BASE.clone()
    env.grid = copy.deepcopy(st.session_state.grid)
    env.fuzzy_weight = fuzzy_weight
    for t in env.targets:
        t.urgency = float(st.session_state[f"u_{t.id}"])
        t.traffic = float(st.session_state[f"k_{t.id}"])
    return env


# ---------------------------------------------------------------------------
# Visualisasi
# ---------------------------------------------------------------------------
def draw_map(env, out=None, path=None, courier=None, title="", figsize=(7, 6.4), path_color="#118ab2"):
    fig, ax = plt.subplots(figsize=figsize)
    mapped = np.array([[VAL_MAP[v] for v in row] for row in env.grid])
    ax.imshow(mapped, cmap=CMAP, vmin=0, vmax=3)
    ax.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linewidth=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xticks(range(0, env.cols, 2))
    ax.set_yticks(range(0, env.rows, 2))
    ax.tick_params(labelsize=7)

    pts = path if path is not None else (out.full_path if out else None)
    if pts:
        ax.plot([p[1] for p in pts], [p[0] for p in pts], color=path_color, lw=2.5, alpha=0.9, zorder=3)

    ax.scatter(env.depot[1], env.depot[0], marker="*", s=260, c="#06d6a0", edgecolors="black", zorder=5)
    ax.text(env.depot[1] + 0.6, env.depot[0] - 0.6, "DEPO", fontsize=7, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.85), zorder=6)

    ranks = {tid: i + 1 for i, tid in enumerate(out.ordered_target_ids)} if out else {}
    for i, t in enumerate(env.targets):
        color = CAT_COLORS.get(out.priority_categories[i], "#073b4c") if out else "#073b4c"
        ax.scatter(t.pos[1], t.pos[0], s=120, c=color, edgecolors="white", linewidths=1.4, zorder=5)
        label = f"{t.id} #{ranks[t.id]}" if t.id in ranks else t.id
        ax.text(t.pos[1], t.pos[0] + 0.72, label, ha="center", fontsize=7, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec=color, alpha=0.9), zorder=6)

    if courier is not None:
        ax.plot(courier[1], courier[0], "o", ms=12, color="#ff006e", mec="yellow", mew=2, zorder=10)

    ax.legend(handles=[
        Patch(facecolor="#2b2d42", label="Gedung"),
        Patch(facecolor="#edf2f4", edgecolor="gray", label="Lancar (1)"),
        Patch(facecolor="#ffd166", label="Macet (3)"),
        Patch(facecolor="#ef476f", label="Banjir (5)"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=7, frameon=False)
    if title:
        ax.set_title(title, fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
init_state()
sb = st.sidebar
sb.title("🚚 Pengaturan")

algo = sb.radio("Algoritma pencarian jalur", list(SEARCH_ALGORITHMS.keys()), horizontal=True)

sb.subheader("Masukan fuzzy per paket")
c1, c2 = sb.columns(2)
c1.button("Preset A (default)", on_click=preset_a, width="stretch")
c2.button("Preset B (dibalik)", on_click=preset_b, width="stretch")
for t in BASE.targets:
    with sb.expander(f"{t.id} — {t.name}"):
        st.slider("Urgensi pengiriman", 0, 100, key=f"u_{t.id}")
        st.slider("Kepadatan lalu lintas", 0, 100, key=f"k_{t.id}")

sb.subheader("Genetic Algorithm")
pop = sb.slider("Ukuran populasi", 10, 200, int(BASE.ga_params.get("population_size", 100)), 10)
gen = sb.slider("Jumlah generasi", 10, 300, int(BASE.ga_params.get("generations", 150)), 10)
mut = sb.slider("Peluang mutasi", 0.0, 1.0, float(BASE.ga_params.get("mutation_rate", 0.25)), 0.05)
seed = sb.number_input("Seed", 0, 99999, int(BASE.ga_params.get("seed", 42)))
fw = sb.slider("Bobot penalti fuzzy (w)", 0.0, 10.0, float(BASE.fuzzy_weight), 0.5)
use_bf = sb.checkbox("Bandingkan dengan brute force (8!)", value=True)

with sb.expander("✏️ Edit peta (rintangan / biaya jalan)"):
    e1, e2 = st.columns(2)
    e1.number_input("Baris", 0, BASE.rows - 1, 5, key="edit_r")
    e2.number_input("Kolom", 0, BASE.cols - 1, 5, key="edit_c")
    st.selectbox("Jenis sel", [f"{k} - {v}" for k, v in TERRAIN_LABELS.items()], index=0, key="edit_val")
    b1, b2 = st.columns(2)
    b1.button("Ubah sel", on_click=edit_cell, width="stretch")
    b2.button("Reset peta", on_click=reset_map, width="stretch")
    if st.session_state.get("edit_msg"):
        st.caption(st.session_state.edit_msg)

# ---------------------------------------------------------------------------
# Jalankan sistem terpadu
# ---------------------------------------------------------------------------
env = build_env(fw)
ga_override = {"population_size": pop, "generations": gen, "mutation_rate": mut, "seed": int(seed)}
try:
    out = run_simulation(env, algorithm=algo, ga_override=ga_override, with_brute_force=use_bf)
except Exception as exc:  # misal tujuan terkurung rintangan
    st.error(f"Simulasi gagal: {exc}")
    st.stop()

st.title("Simulasi Rute Kurir Pengantar Paket Cerdas")
st.caption("Tugas Besar Praktikum Kecerdasan Buatan — A*, BFS, Greedy Best-First Search, Logika Fuzzy, dan Genetic Algorithm")

if out.total_route_cost == float("inf"):
    st.error("Ada tujuan yang tidak dapat dijangkau. Buka kembali jalan yang tertutup atau tekan Reset peta.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🗺️ Simulasi", "🔍 Perbandingan Pencarian", "🌫️ Logika Fuzzy", "🧬 Genetic Algorithm", "ℹ️ Tentang"]
)

# ---- Tab 1: Simulasi ----
with tab1:
    left, right = st.columns([1.25, 1])
    with left:
        map_slot = st.empty()
        fig0 = draw_map(env, out, title=f"{algo} + GA | DEPO → {' → '.join(out.ordered_target_ids)} → DEPO")
        map_slot.pyplot(fig0)
        plt.close(fig0)
        if st.button("▶️ Animasikan pergerakan kurir"):
            path = out.full_path
            for i in range(0, len(path), 2):
                fig = draw_map(env, out, courier=path[i], title=f"Langkah {i}/{len(path) - 1}")
                map_slot.pyplot(fig)
                plt.close(fig)
                time.sleep(0.03)
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total langkah", out.total_steps)
        m2.metric("Total biaya jalan", f"{out.total_route_cost:.0f}")
        m3.metric("Simpul diperiksa", out.total_nodes_explored)
        m4, m5, m6 = st.columns(3)
        m4.metric("Penalti fuzzy", f"{out.ga_result.fuzzy_penalty:.1f}")
        m5.metric("Objektif GA", f"{out.ga_result.best_objective:.1f}")
        m6.metric("Waktu GA", f"{out.ga_result.execution_time_ms:.0f} ms")
        (st.success if out.nx_all_valid else st.warning)(out.nx_summary)
        st.markdown("**Urutan kunjungan:** DEPO → " + " → ".join(out.ordered_target_ids) + " → DEPO")

        rows = []
        for i, t in enumerate(env.targets):
            rows.append({
                "Paket": t.id, "Posisi": str(t.pos), "Urgensi": int(t.urgency), "Kepadatan": int(t.traffic),
                "Prioritas fuzzy": round(out.priorities[i], 2), "Kategori": out.priority_categories[i],
                "Urutan": out.ordered_target_ids.index(t.id) + 1,
            })
        st.dataframe(pd.DataFrame(rows).sort_values("Urutan"), hide_index=True, width="stretch")

    with st.expander("Detail tiap segmen perjalanan"):
        names = ["DEPO"] + out.ordered_target_ids + (["DEPO"] if env.return_to_depot else [])
        seg = [{
            "Segmen": f"{names[i]} → {names[i + 1]}", "Langkah": leg.steps, "Biaya": leg.total_cost,
            "Simpul diperiksa": leg.nodes_explored, "Waktu (ms)": round(leg.execution_time_ms, 4),
        } for i, leg in enumerate(out.legs)]
        st.dataframe(pd.DataFrame(seg), hide_index=True, width="stretch")

# ---- Tab 2: Perbandingan algoritma ----
with tab2:
    points = {"DEPO": env.depot, **{t.id: t.pos for t in env.targets}}
    s1, s2 = st.columns(2)
    a = s1.selectbox("Titik awal", list(points), index=1)
    b = s2.selectbox("Titik tujuan", list(points), index=8)
    if a == b:
        st.info("Pilih dua titik yang berbeda.")
    else:
        cols = st.columns(3)
        rows = []
        colors = {"A*": "#118ab2", "BFS": "#e63946", "Greedy": "#8338ec"}
        for col, name in zip(cols, SEARCH_ALGORITHMS):
            times = []
            for _ in range(10):
                res = run_search(env, points[a], points[b], name)
                times.append(res.execution_time_ms)
            ok, msg = verify_with_networkx(env, res)
            rows.append({"Algoritma": name, "Langkah": res.steps, "Biaya": res.total_cost,
                         "Simpul diperiksa": res.nodes_explored, "Waktu rata-rata 10x (ms)": round(np.mean(times), 4),
                         "Verifikasi NetworkX": "OK" if ok else msg})
            fig = draw_map(env, path=res.path, figsize=(4.6, 4.4), path_color=colors[name],
                           title=f"{name}: {res.steps} langkah, biaya {res.total_cost:.0f}")
            col.pyplot(fig)
            plt.close(fig)
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch")
        best = df["Biaya"].min()
        worse = df[df["Biaya"] > best]
        if len(worse):
            st.info("Algoritma dengan biaya lebih besar dari optimum: " +
                    ", ".join(f"{r.Algoritma} ({r.Biaya:.0f} vs {best:.0f})" for r in worse.itertuples()) +
                    ". BFS hanya meminimalkan jumlah langkah, sedangkan Greedy hanya mengikuti heuristik jarak.")
        else:
            st.info("Untuk pasangan ini ketiga algoritma menghasilkan biaya yang sama.")

# ---- Tab 3: Fuzzy ----
with tab3:
    fz = FuzzyPrioritySystem()
    f1, f2 = st.columns([1.2, 1])
    with f1:
        fig = fz.plot_membership_functions()
        st.pyplot(fig)
        plt.close(fig)
    with f2:
        st.subheader("Kalkulator prioritas")
        u = st.slider("Urgensi", 0, 100, 70, key="calc_u")
        k = st.slider("Kepadatan", 0, 100, 60, key="calc_k")
        score, det = fz.evaluate(u, k)
        st.metric("Skor prioritas", f"{score:.2f}", fz.label_category(score))
        st.write("Derajat keanggotaan urgensi:", {kk: round(v, 2) for kk, v in det["urgency"].items()})
        st.write("Derajat keanggotaan kepadatan:", {kk: round(v, 2) for kk, v in det["traffic"].items()})
        st.subheader("9 aturan fuzzy")
        st.table(pd.DataFrame(
            [["Rendah", "Rendah", "Sedang"], ["Rendah", "Sedang", "Tinggi"], ["Sedang", "Tinggi", "Tinggi"]],
            index=["Urgensi Rendah", "Urgensi Sedang", "Urgensi Tinggi"],
            columns=["Sepi", "Normal", "Padat"],
        ))

# ---- Tab 4: GA ----
with tab4:
    g1, g2 = st.columns([1.3, 1])
    with g1:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(out.ga_result.history_best, label="Terbaik", lw=2)
        ax.plot(out.ga_result.history_avg, label="Rata-rata populasi", lw=1.4, alpha=0.8)
        if out.brute_force_result:
            ax.axhline(out.brute_force_result.best_objective, color="red", ls="--", label="Optimum brute force")
        ax.set_xlabel("Generasi")
        ax.set_ylabel("Nilai objektif (lebih kecil lebih baik)")
        ax.set_title("Kurva konvergensi GA", fontweight="bold")
        ax.grid(ls="--", alpha=0.4)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with g2:
        st.markdown(
            "- **Kromosom:** permutasi 8 paket\n"
            "- **Objektif:** biaya rute + w · Σ (prioritas/100)² · biaya kumulatif saat tiba\n"
            "- **Seleksi:** tournament (k = 3)\n"
            "- **Crossover:** Order Crossover (OX1)\n"
            "- **Mutasi:** swap / inversion\n"
            "- **Elitism:** 2 individu terbaik"
        )
        if out.brute_force_result:
            bf = out.brute_force_result
            gap = (out.ga_result.best_objective - bf.best_objective) / bf.best_objective * 100
            st.dataframe(pd.DataFrame([
                {"Metode": "GA", "Urutan": " → ".join(out.ordered_target_ids),
                 "Objektif": out.ga_result.best_objective, "Waktu (ms)": round(out.ga_result.execution_time_ms, 1)},
                {"Metode": "Brute force", "Urutan": " → ".join(env.targets[i].id for i in bf.best_order),
                 "Objektif": bf.best_objective, "Waktu (ms)": round(bf.execution_time_ms, 1)},
            ]), hide_index=True, width="stretch")
            (st.success if gap < 1e-9 else st.warning)(f"Selisih GA terhadap optimum: {gap:.2f}%")

# ---- Tab 5: Tentang ----
with tab5:
    st.markdown(f"""
**Tema:** kurir berangkat dari depo, mengantar 8 paket di kota berbentuk grid {env.rows}×{env.cols}, lalu kembali ke depo.

**Alur sistem:**
1. Logika fuzzy (Mamdani) mengubah *urgensi* dan *kepadatan lalu lintas* menjadi skor prioritas.
2. Algoritma pencarian (A*, BFS, atau Greedy) menghitung jalur dan biaya antar semua titik (matriks 9×9).
3. Genetic Algorithm mencari urutan kunjungan dengan biaya jalan + penalti keterlambatan paket prioritas paling kecil.
4. Jalur diverifikasi dengan NetworkX lalu divisualisasikan.

**Biaya jalan:** lancar = 1, macet = 3, rusak/banjir = 5, gedung tidak bisa dilewati.
Heuristik A* = jarak Manhattan × biaya langkah minimum (1), sehingga *admissible*.

Dibuat oleh **Fahmi Nuril Hasani (101102400024, CE-07-02)** — Teknik Komputer, Telkom University Surabaya.
""")
