import random, copy
from dataclasses import dataclass
from typing import List, Dict
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ── Parametros del algoritmo ──────────────────────────────────────────────────
POPULATION_SIZE = 50
GENERATIONS     = 20
MUTATION_RATE   = 0.35
ELITISM         = 1
TOURNAMENT_K    = 2

# ── Componentes disponibles ───────────────────────────────────────────────────
@dataclass
class Component:
    id: int
    category: str
    name: str
    performance: int   # 0-100, rendimiento general
    gaming: int        # 0-100, rendimiento en juegos
    price: float       # USD

def build_pool() -> List[Component]:
    parts = []
    pid = 1

    cpus = [
        ("Intel Core i3-12100",      52, 50,  120),
        ("Intel Core i5-12400",      65, 65,  180),
        ("Intel Core i5-13600K",     78, 80,  280),
        ("Intel Core i7-13700K",     88, 88,  380),
        ("Intel Core i9-13900K",     96, 95,  550),
        ("AMD Ryzen 5 5600",         63, 68,  150),
        ("AMD Ryzen 5 7600X",        76, 79,  250),
        ("AMD Ryzen 7 5800X",        82, 83,  220),
        ("AMD Ryzen 7 7700X",        87, 87,  340),
        ("AMD Ryzen 9 7950X",        97, 92,  680),
    ]
    for name, perf, gam, price in cpus:
        parts.append(Component(pid, "CPU", name, perf, gam, price)); pid += 1

    gpus = [
        ("NVIDIA GTX 1660 Super",    55, 62,  200),
        ("NVIDIA RTX 3060",          68, 74,  300),
        ("NVIDIA RTX 3070",          80, 83,  450),
        ("NVIDIA RTX 3080",          90, 92,  600),
        ("NVIDIA RTX 4070",          88, 90,  580),
        ("NVIDIA RTX 4080",          95, 96,  900),
        ("NVIDIA RTX 4090",          99, 99, 1600),
        ("AMD RX 6600",              60, 65,  220),
        ("AMD RX 6700 XT",           74, 78,  350),
        ("AMD RX 7900 XTX",          93, 94,  950),
    ]
    for name, perf, gam, price in gpus:
        parts.append(Component(pid, "GPU", name, perf, gam, price)); pid += 1

    rams = [
        ("8GB DDR4 3200MHz",         40, 38,   35),
        ("16GB DDR4 3200MHz",        60, 58,   55),
        ("32GB DDR4 3600MHz",        72, 68,   90),
        ("16GB DDR5 5200MHz",        68, 70,   80),
        ("32GB DDR5 5600MHz",        82, 80,  140),
        ("64GB DDR5 6000MHz",        90, 85,  260),
    ]
    for name, perf, gam, price in rams:
        parts.append(Component(pid, "RAM", name, perf, gam, price)); pid += 1

    storages = [
        ("SSD SATA 500GB",           50, 50,   45),
        ("SSD SATA 1TB",             55, 55,   70),
        ("SSD NVMe 1TB Gen3",        72, 70,   90),
        ("SSD NVMe 1TB Gen4",        85, 82,  130),
        ("SSD NVMe 2TB Gen4",        88, 85,  220),
        ("SSD NVMe 2TB Gen5",        95, 90,  380),
    ]
    for name, perf, gam, price in storages:
        parts.append(Component(pid, "STO", name, perf, gam, price)); pid += 1

    mobos = [
        ("Placa B450M (AMD)",        55, 55,   80),
        ("Placa B550 (AMD)",         65, 65,  120),
        ("Placa X570 (AMD)",         78, 78,  200),
        ("Placa B660 (Intel)",       60, 60,   90),
        ("Placa Z690 (Intel)",       75, 75,  180),
        ("Placa Z790 (Intel)",       85, 85,  280),
    ]
    for name, perf, gam, price in mobos:
        parts.append(Component(pid, "MOBO", name, perf, gam, price)); pid += 1

    psus = [
        ("PSU 550W 80+ Bronze",      55, 55,   55),
        ("PSU 650W 80+ Gold",        68, 68,   85),
        ("PSU 750W 80+ Gold",        78, 78,  110),
        ("PSU 850W 80+ Platinum",    88, 88,  150),
        ("PSU 1000W 80+ Titanium",   95, 95,  220),
    ]
    for name, perf, gam, price in psus:
        parts.append(Component(pid, "PSU", name, perf, gam, price)); pid += 1

    coolers = [
        ("Cooler stock",             40, 40,    0),
        ("Cooler aire 120mm",        60, 60,   25),
        ("Cooler aire 240mm",        72, 72,   50),
        ("Liquid AIO 240mm",         85, 85,   90),
        ("Liquid AIO 360mm",         95, 95,  140),
    ]
    for name, perf, gam, price in coolers:
        parts.append(Component(pid, "COOL", name, perf, gam, price)); pid += 1

    return parts

CATEGORIES = ["CPU", "GPU", "RAM", "STO", "MOBO", "PSU", "COOL"]

# ── Fitness ───────────────────────────────────────────────────────────────────
def build_cost(config: Dict[str, Component]) -> float:
    return sum(c.price for c in config.values())

def fitness(config: Dict[str, Component], budget: float) -> float:
    cost = build_cost(config)
    penalty = max(0.0, cost - budget) * 80.0

    # Rendimiento general: promedio ponderado
    perf = (
            config["CPU"].performance  * 0.25 +
            config["GPU"].performance  * 0.30 +
            config["RAM"].performance  * 0.15 +
            config["STO"].performance  * 0.10 +
            config["MOBO"].performance * 0.08 +
            config["PSU"].performance  * 0.07 +
            config["COOL"].performance * 0.05
    )

    # Bonus de equilibrio: penaliza si CPU y GPU estan muy desbalanceados
    balance_bonus = max(0.0, 10.0 - abs(config["CPU"].performance - config["GPU"].performance) * 0.2)

    return perf + balance_bonus - penalty

# ── Poblacion inicial ─────────────────────────────────────────────────────────
def random_config(pool: List[Component], budget: float) -> Dict[str, Component]:
    config = {}
    for cat in CATEGORIES:
        candidates = [p for p in pool if p.category == cat]
        affordable = [p for p in candidates if p.price <= budget * 0.6]
        config[cat] = random.choice(affordable if affordable else candidates)
    config = repair(config, pool, budget)
    return config

def repair(config: Dict[str, Component], pool: List[Component], budget: float) -> Dict[str, Component]:
    tries = 0
    while build_cost(config) > budget and tries < 300:
        most_exp_cat = max(CATEGORIES, key=lambda c: config[c].price)
        current_price = config[most_exp_cat].price
        cheaper = [p for p in pool if p.category == most_exp_cat and p.price < current_price]
        if not cheaper:
            break
        config[most_exp_cat] = random.choice(cheaper)
        tries += 1
    return config

# ── Operadores geneticos ──────────────────────────────────────────────────────
def tournament(population, fits):
    ids = random.sample(range(len(population)), TOURNAMENT_K)
    best = max(ids, key=lambda i: fits[i])
    return copy.deepcopy(population[best])

def crossover(pa, pb, pool, budget):
    child = {}
    origin = {}
    for cat in CATEGORIES:
        pick = random.choice([0, 1])
        chosen = pa[cat] if pick == 0 else pb[cat]
        child[cat] = chosen
        origin[cat] = "A" if pick == 0 else "B"
    child = repair(child, pool, budget)
    return child, origin

def mutate(config, origin, pool, budget):
    config = copy.deepcopy(config)
    origin = origin.copy()
    muts = 0
    if random.random() > MUTATION_RATE:
        return config, origin, 0
    cat = random.choice(CATEGORIES)
    candidates = [p for p in pool if p.category == cat and p.id != config[cat].id]
    if candidates:
        config[cat] = random.choice(candidates)
        origin[cat] = "MUT"
        muts += 1
    config = repair(config, pool, budget)
    return config, origin, muts

# ── Visualizacion ─────────────────────────────────────────────────────────────
CAT_LABELS = {
    "CPU":  "Procesador",
    "GPU":  "Tarjeta grafica",
    "RAM":  "Memoria RAM",
    "STO":  "Almacenamiento",
    "MOBO": "Placa madre",
    "PSU":  "Fuente de poder",
    "COOL": "Enfriamiento",
}
CAT_ICONS = {
    "CPU": "CPU", "GPU": "GPU", "RAM": "RAM",
    "STO": "STO", "MOBO": "MB", "PSU": "PSU", "COOL": "CLR",
}
CAT_COLORS = {
    "CPU":  "#4A90D9",
    "GPU":  "#E05C5C",
    "RAM":  "#5CBF7A",
    "STO":  "#F5A623",
    "MOBO": "#9B59B6",
    "PSU":  "#1ABC9C",
    "COOL": "#E67E22",
}
ORIGIN_COLORS = {"A": "#ddeeff", "B": "#fff0dd", "MUT": "#ffdddd", "I": "#f5f5f5", "": "#fafafa"}
BADGE_COLORS  = {"A": "#2980b9", "B": "#e67e22", "MUT": "#e74c3c", "I": "#95a5a6"}

def try_maximize(fig):
    try:
        mngr = plt.get_current_fig_manager()
        try: mngr.window.showMaximized(); return
        except: pass
        try: mngr.window.state('zoomed'); return
        except: pass
        try: mngr.full_screen_toggle()
        except: pass
    except: pass

def _draw_components(ax, config, origin, prev_config, top_y=0.91, row_h=0.108, gap=0.008):
    """Dibuja las 7 filas de componentes en el eje dado."""
    for i, cat in enumerate(CATEGORIES):
        comp     = config[cat]
        org      = origin.get(cat, '')
        prev     = prev_config.get(cat) if prev_config else None
        changed  = prev is not None and prev.id != comp.id
        face     = ORIGIN_COLORS.get(org, '#fafafa')

        y0 = top_y - i * (row_h + gap)
        y1 = y0 - row_h

        # Fondo de la fila
        lw = 2.2 if org == 'MUT' else 0.8
        ec = '#e74c3c' if org == 'MUT' else CAT_COLORS[cat]
        ax.add_patch(plt.Rectangle((0.01, y1), 0.98, row_h,
                                   facecolor=face, edgecolor=ec,
                                   linewidth=lw, zorder=2))

        # Pastilla de categoria (izquierda)
        ax.add_patch(plt.Rectangle((0.01, y1), 0.09, row_h,
                                   facecolor=CAT_COLORS[cat], zorder=3))
        ax.text(0.055, y1 + row_h/2, CAT_ICONS[cat],
                ha='center', va='center', fontsize=7.5, fontweight='bold',
                color='white', zorder=4)

        mid_y = y1 + row_h * 0.62
        bot_y = y1 + row_h * 0.22

        # Nombre (linea superior)
        ax.text(0.11, mid_y, comp.name,
                ha='left', va='center', fontsize=9, fontweight='bold',
                color='#1a1a2e', zorder=4)

        # Stats en linea inferior (mas pequenos, separados)
        ax.text(0.11, bot_y,
                f"Rendimiento: {comp.performance}/100",
                ha='left', va='center', fontsize=7.5, color='#555', zorder=4)
        ax.text(0.38, bot_y,
                f"Gaming: {comp.gaming}/100",
                ha='left', va='center', fontsize=7.5, color='#555', zorder=4)
        ax.text(0.57, bot_y,
                f"Precio: ${comp.price}",
                ha='left', va='center', fontsize=7.5, color='#555', zorder=4)

        # Barra de rendimiento
        bar_x, bar_y, bar_w, bar_h2 = 0.72, y1 + row_h*0.35, 0.18, 0.022
        ax.add_patch(plt.Rectangle((bar_x, bar_y), bar_w, bar_h2,
                                   facecolor='#e0e0e0', zorder=3))
        ax.add_patch(plt.Rectangle((bar_x, bar_y), bar_w * comp.performance / 100, bar_h2,
                                   facecolor=CAT_COLORS[cat], zorder=4))
        ax.text(bar_x + bar_w + 0.01, bar_y + bar_h2/2,
                f"{comp.performance}",
                ha='left', va='center', fontsize=7, color='#333', zorder=5)

        # Badge origen
        if org:
            bc = BADGE_COLORS.get(org, '#888')
            ax.text(0.975, y1 + row_h/2, org,
                    ha='center', va='center', fontsize=7.5, fontweight='bold',
                    color='white',
                    bbox=dict(facecolor=bc, edgecolor='none',
                              boxstyle='round,pad=0.25'),
                    zorder=5)

def _draw_side_panel(ax, pa_config, pb_config, gen, last_cross, last_mut):
    """Panel lateral con padres y leyenda."""
    ax.set_facecolor('#f8f9fb')
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor='#f8f9fb',
                               edgecolor='#dde3ec', linewidth=1))

    y = 0.97
    def section(title, col):
        nonlocal y
        ax.add_patch(plt.Rectangle((0.02, y-0.04), 0.96, 0.038,
                                   facecolor=col, zorder=2))
        ax.text(0.5, y-0.021, title, ha='center', va='center',
                fontsize=8.5, fontweight='bold', color='white', zorder=3)
        y -= 0.048

    def row(label, val):
        nonlocal y
        ax.text(0.04, y, label, ha='left', va='top',
                fontsize=7.5, color='#777', fontweight='bold')
        ax.text(0.04, y-0.022, val, ha='left', va='top',
                fontsize=8, color='#1a1a2e', family='monospace')
        y -= 0.046

    def spacer(h=0.012):
        nonlocal y; y -= h

    # Padre A
    section("PADRE  A", "#2980b9")
    if pa_config:
        for cat in CATEGORIES:
            row(CAT_LABELS[cat], pa_config[cat].name)
    else:
        ax.text(0.04, y, "  generacion inicial", ha='left', va='top',
                fontsize=8, color='#aaa'); y -= 0.04
    spacer()

    # Padre B
    section("PADRE  B", "#e67e22")
    if pb_config:
        for cat in CATEGORIES:
            row(CAT_LABELS[cat], pb_config[cat].name)
    else:
        ax.text(0.04, y, "  generacion inicial", ha='left', va='top',
                fontsize=8, color='#aaa'); y -= 0.04
    spacer()

    # Leyenda
    section("LEYENDA", "#555e6e")
    for badge, desc, col in [
        ("A",   "Componente del Padre A", "#2980b9"),
        ("B",   "Componente del Padre B", "#e67e22"),
        ("MUT", "Mutacion aleatoria",     "#e74c3c"),
        ("I",   "Generacion inicial",     "#95a5a6"),
    ]:
        ax.text(0.04, y, badge,
                ha='left', va='top', fontsize=8, fontweight='bold',
                color='white',
                bbox=dict(facecolor=col, edgecolor='none', boxstyle='round,pad=0.25'))
        ax.text(0.16, y-0.003, desc, ha='left', va='top',
                fontsize=8, color='#333')
        y -= 0.042
    spacer()

    # Stats de generacion
    section("ESTADISTICAS", "#34495e")
    ax.text(0.04, y,
            f"Cruces:     {last_cross}\nMutaciones: {last_mut}",
            ha='left', va='top', fontsize=8.5, family='monospace', color='#1a1a2e')

def draw(ax_main, ax_chart, ax_side,
         config, origin, gen, fit_val, cost, budget,
         best_history, pa_config, pb_config, last_cross, last_mut, prev_config):
    ax_main.clear(); ax_chart.clear(); ax_side.clear()
    ax_main.axis('off'); ax_side.axis('off')
    ax_main.set_xlim(0, 1); ax_main.set_ylim(0, 1)
    ax_main.set_facecolor('#f4f7fb')

    # Banner superior
    pct = cost / budget * 100
    budget_col = '#27ae60' if cost <= budget else '#e74c3c'
    ax_main.add_patch(plt.Rectangle((0, 0.935), 1, 0.065,
                                    facecolor='#1a1a2e', zorder=1))
    ax_main.text(0.5, 0.968,
                 f"PC Gamer Optimo  —  Generacion {gen} / {GENERATIONS}",
                 ha='center', va='center', fontsize=12, fontweight='bold',
                 color='white', zorder=2)
    ax_main.text(0.88, 0.945,
                 f"Fitness: {fit_val:.1f}",
                 ha='left', va='center', fontsize=9, color='#aad4ff', zorder=2)

    # Barra de presupuesto debajo del banner
    ax_main.add_patch(plt.Rectangle((0, 0.918), 1, 0.018,
                                    facecolor='#2c3e50', zorder=1))
    ax_main.add_patch(plt.Rectangle((0, 0.918), min(pct / 100, 1), 0.018,
                                    facecolor=budget_col, zorder=2))
    ax_main.text(0.5, 0.927,
                 f"Presupuesto:  ${cost:.0f} / ${budget:.0f}  ({pct:.0f}%)",
                 ha='center', va='center', fontsize=7.5, fontweight='bold',
                 color='white', zorder=3)

    # Componentes
    _draw_components(ax_main, config, origin, prev_config,
                     top_y=0.912, row_h=0.112, gap=0.006)

    # Panel lateral
    ax_side.set_xlim(0, 1); ax_side.set_ylim(0, 1)
    _draw_side_panel(ax_side, pa_config, pb_config, gen, last_cross, last_mut)

    # Grafica de evolucion
    if len(best_history) > 1:
        gens = range(1, len(best_history)+1)
        ax_chart.plot(gens, best_history, color='#4A90D9',
                      linewidth=2, marker='o', markersize=4)
        ax_chart.fill_between(gens, best_history,
                              min(best_history), alpha=0.15, color='#4A90D9')
        ax_chart.set_facecolor('#eef4ff')
        ax_chart.set_xlabel("Generacion", fontsize=8)
        ax_chart.set_ylabel("Fitness", fontsize=8)
        ax_chart.set_title("Evolucion del fitness", fontsize=9)
        ax_chart.tick_params(labelsize=7)
        ax_chart.grid(True, linestyle='--', alpha=0.4)
    else:
        ax_chart.set_facecolor('#eef4ff')
        ax_chart.text(0.5, 0.5, "Esperando datos...",
                      ha='center', va='center', fontsize=9, color='#aaa')

# ── Main ──────────────────────────────────────────────────────────────────────
def run():
    while True:
        try:
            budget = float(input("Ingresa tu presupuesto en USD: $"))
            if budget <= 0:
                print("El presupuesto debe ser mayor a 0.")
                continue
            break
        except ValueError:
            print("Por favor ingresa un numero valido.")

    print(f"\nBuscando el mejor PC Gamer con presupuesto de ${budget:.0f}...")
    print("Presiona cualquier tecla o haz click para avanzar generacion.\n")

    pool = build_pool()
    population = [random_config(pool, budget) for _ in range(POPULATION_SIZE)]
    origins    = [{cat: "I" for cat in CATEGORIES} for _ in range(POPULATION_SIZE)]
    parents    = [(None, None)] * POPULATION_SIZE

    plt.ion()
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor('#f4f7fb')
    try_maximize(fig)

    # Layout: componentes (izq grande) | grafica evolucion (izq abajo) | panel lateral (der)
    gs = gridspec.GridSpec(2, 2,
                           width_ratios=[2.4, 1],
                           height_ratios=[4.5, 1],
                           hspace=0.08, wspace=0.06)
    ax_main  = fig.add_subplot(gs[0, 0])
    ax_chart = fig.add_subplot(gs[1, 0])
    ax_side  = fig.add_subplot(gs[:, 1])

    best_history = []
    prev_config  = None
    last_cross   = 0
    last_mut     = 0

    for gen in range(1, GENERATIONS + 1):
        fits = [fitness(cfg, budget) for cfg in population]
        best_idx = int(np.argmax(fits))
        best_cfg = population[best_idx]
        best_org = origins[best_idx]
        pa_cfg, pb_cfg = parents[best_idx]
        best_history.append(fits[best_idx])

        draw(ax_main, ax_chart, ax_side,
             best_cfg, best_org, gen,
             fits[best_idx], build_cost(best_cfg), budget,
             best_history, pa_cfg, pb_cfg, last_cross, last_mut, prev_config)
        plt.pause(0.001)
        fig.canvas.manager.set_window_title("Algoritmo Genetico - PC Gamer")
        plt.waitforbuttonpress(timeout=-1)

        # Nueva generacion
        new_pop = []; new_org = []; new_par = []
        cross_count = 0; mut_count = 0

        order = sorted(range(len(population)), key=lambda i: fits[i], reverse=True)
        for e in order[:ELITISM]:
            new_pop.append(copy.deepcopy(population[e]))
            new_org.append(origins[e].copy())
            new_par.append(parents[e])

        while len(new_pop) < POPULATION_SIZE:
            pa = tournament(population, fits)
            pb = tournament(population, fits)
            child, org = crossover(pa, pb, pool, budget)
            cross_count += 1
            child, org, muts = mutate(child, org, pool, budget)
            mut_count += muts
            new_pop.append(child)
            new_org.append(org)
            new_par.append((copy.deepcopy(pa), copy.deepcopy(pb)))

        last_cross  = cross_count
        last_mut    = mut_count
        prev_config = best_cfg
        population  = new_pop
        origins     = new_org
        parents     = new_par

    # ── Resultado final ────────────────────────────────────────────────────────
    fits = [fitness(cfg, budget) for cfg in population]
    best_idx = int(np.argmax(fits))
    best_cfg = population[best_idx]
    pa_final, pb_final = parents[best_idx]

    plt.ioff()
    fig2 = plt.figure(figsize=(16, 9))
    fig2.patch.set_facecolor('#f4f7fb')
    try_maximize(fig2)

    gs2 = gridspec.GridSpec(2, 2,
                            width_ratios=[2.4, 1],
                            height_ratios=[4.5, 1],
                            hspace=0.08, wspace=0.06)
    ax_res   = fig2.add_subplot(gs2[0, 0])
    ax_plot  = fig2.add_subplot(gs2[1, 0])
    ax_side2 = fig2.add_subplot(gs2[:, 1])

    draw(ax_res, ax_plot, ax_side2,
         best_cfg, {cat: "" for cat in CATEGORIES}, GENERATIONS,
         fits[best_idx], build_cost(best_cfg), budget,
         best_history, pa_final, pb_final, last_cross, last_mut, None)

    # Sobreescribir titulo del banner
    ax_res.texts[0].set_text(f"Mejor PC Gamer encontrado  —  Presupuesto: ${budget:.0f}")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run()