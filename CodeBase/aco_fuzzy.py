import os
import time
import math
import random
import numpy as np
import csv
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

# ============================================================================
# bpp_aco.py  --  ACO para BPP-1D (ejecucion unica autocontenida)
#
# No usa argumentos de linea de comandos ni orquestador. Edita la CONFIGURACION
# de abajo y corre el archivo una sola vez:
#
#     py .\bpp_aco.py
#
# El script recorre TODAS las instancias listadas, con todas las semillas y en
# ambos modos (base/fuzzy), y escribe un CSV con el esquema de 10 columnas
# compatible con resultados_maestros.csv (de los algoritmos en Rust).
# ============================================================================

# ----------------------------------------------------------------------------
# CONFIGURACION  (edita aqui)
# ----------------------------------------------------------------------------
INSTANCES_DIR  = "instancias clásicas"            # carpeta donde estan las instancias
INSTANCES_LIST = "instances.txt"         # archivo con los nombres de instancia (1 por linea)
OUTPUT_CSV     = "resultados_aco.csv"     # archivo de salida

SEEDS = [1, 2, 3]                         # semillas (repeticiones)
RUN_BASE  = True                          # correr modo base
RUN_FUZZY = True                          # correr modo fuzzy

TARGET_EVALUATIONS = 2000                # presupuesto bajo, por equidad con los demas
BETA_BASE = 5.0                           # beta fijo en modo base
BETA_MIN  = 2.0                           # extremos del mapeo difuso de beta
BETA_MAX  = 10.0

WRITE_HEADER = True                       # escribir linea de encabezado en el CSV

# ----------------------------------------------------------------------------
# Sistema difuso replicado de fuzzy.rs (funciones puras; mismos numeros).
# Verificado: ejemplo (wbar=0.40, r=0.30) -> theta = 0.5209.
# ----------------------------------------------------------------------------
def _trapezoid(x, a, b, c, d):
    if abs(b - a) < 1e-12:
        asc = 1.0 if x >= a else 0.0
    else:
        asc = (x - a) / (b - a)
    if abs(d - c) < 1e-12:
        desc = 1.0 if x <= d else 0.0
    else:
        desc = (d - x) / (d - c)
    return max(0.0, min(min(asc, 1.0), desc))

def _tri(x, a, b, c):
    return _trapezoid(x, a, b, b, c)

def _wbar_terms(x):
    return (_trapezoid(x, 0.0, 0.0, 0.15, 0.30),
            _tri(x, 0.15, 0.30, 0.50),
            _trapezoid(x, 0.30, 0.50, 1.0, 1.0))

def _r_terms(x):
    return (_trapezoid(x, 0.0, 0.0, 0.20, 0.40),
            _tri(x, 0.20, 0.45, 0.70),
            _trapezoid(x, 0.50, 0.75, 1.0, 1.0))

def _theta_terms(x):
    return (_tri(x, 0.0, 0.0, 0.40),
            _tri(x, 0.30, 0.50, 0.70),
            _tri(x, 0.60, 1.0, 1.0))

# Reglas (idx_r, idx_wbar) -> idx_salida   (0=bajo, 1=medio, 2=alto)
_RULES = [
    (0, 0, 2), (0, 1, 2), (0, 2, 1),
    (1, 0, 1), (1, 1, 2), (1, 2, 0),
    (2, 0, 1), (2, 1, 1), (2, 2, 0),
]

def infer_theta(wbar, r, samples=101):
    w = _wbar_terms(wbar)
    rr = _r_terms(r)
    h = [0.0, 0.0, 0.0]
    for ri, wi, out in _RULES:
        act = min(w[wi], rr[ri])
        if act > h[out]:
            h[out] = act
    if sum(h) <= 1e-12:
        return 0.5
    num = den = 0.0
    for k in range(samples):
        t = k / (samples - 1)
        tt = _theta_terms(t)
        agg = max(min(h[0], tt[0]), min(h[1], tt[1]), min(h[2], tt[2]))
        num += t * agg
        den += agg
    return 0.5 if abs(den) < 1e-12 else num / den

def instance_features(weights, capacity):
    if not weights or capacity <= 0:
        return 0.0, 0.0
    n = len(weights)
    wbar = (sum(weights) / n) / capacity
    r = (max(weights) - min(weights)) / capacity
    return wbar, r

def map_beta(theta, bmin, bmax):
    return bmin + theta * (bmax - bmin)

# ============================================================================
# Estructuras y nucleo ACO  (sin cambios respecto a tu version)
# ============================================================================

@dataclass
class ACOConfig:
    num_ants: int = 0
    beta: float = 2
    rho: float = 0.95
    k_fitness: int = 2
    p_best: float = 0.05
    gamma: int = 0
    target_evaluations: int = 100000
    max_iter: int = 0

class Bin:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.items = []
        self.current_weight = 0
    def add_item(self, item_weight: int):
        self.items.append(item_weight)
        self.current_weight += item_weight
    def get_remaining_capacity(self) -> int:
        return self.capacity - self.current_weight

def read_instance(filepath: str) -> Tuple[int, int, List[int]]:
    with open(filepath, 'r') as file:
        lines = [line.strip() for line in file if line.strip()]
    capacity = int(float(lines[3]))
    optimal_solution = int(float(lines[5]))
    weights = [int(float(w)) for w in lines[7:]]
    return capacity, optimal_solution, weights

class BPP_ACO:
    def __init__(self, items: List[int], capacity: int, config: ACOConfig):
        self.items = sorted(items, reverse=True)
        self.capacity = capacity
        self.config = config
        n = len(self.items)
        self.num_ants = config.num_ants if config.num_ants > 0 else n
        self.gamma = config.gamma if config.gamma > 0 else max(1, math.ceil(500 / n))
        self.max_iter = (config.max_iter if config.max_iter > 0
                         else max(1, math.ceil(config.target_evaluations / self.num_ants)))
        self.unique_sizes = sorted(set(self.items))
        self.size_to_idx = {size: idx for idx, size in enumerate(self.unique_sizes)}
        num_unique = len(self.unique_sizes)
        self._sizes = np.array(self.unique_sizes, dtype=np.float64)
        self._eta_pow = (self._sizes / self.capacity) ** self.config.beta
        counts = np.zeros(num_unique, dtype=np.int64)
        for w in self.items:
            counts[self.size_to_idx[w]] += 1
        self._init_counts = counts
        self.tau_0 = 1.0 / (1.0 - self.config.rho)
        self.tau_matrix = np.full((num_unique, num_unique), self.tau_0)
        avg = n / 2.0
        pbest_root = self.config.p_best ** (1.0 / n)
        denom = (avg - 1.0) * pbest_root
        if denom > 0:
            self.tau_min = (self.tau_0 * (1.0 - pbest_root)) / denom
        else:
            self.tau_min = self.tau_0 * 1e-3

    def calculate_fitness(self, solution: List[Bin]) -> float:
        N = len(solution)
        if N == 0:
            return 0.0
        sum_fill = sum((b.current_weight / self.capacity) ** self.config.k_fitness for b in solution)
        return sum_fill / N

    def build_solution(self) -> List[Bin]:
        C = self.capacity
        sizes = self._sizes
        eta_pow = self._eta_pow
        tau = self.tau_matrix
        num_unique = len(self.unique_sizes)
        remaining = self._init_counts.copy()
        total_remaining = int(remaining.sum())
        solution = []
        current_bin = Bin(C)
        tau_sum = np.zeros(num_unique)
        bin_len = 0

        while total_remaining > 0:
            rem_cap = current_bin.get_remaining_capacity()
            fits = (sizes <= rem_cap + 1e-9) & (remaining > 0)
            if not fits.any():
                solution.append(current_bin)
                current_bin = Bin(C)
                tau_sum = np.zeros(num_unique)
                bin_len = 0
                continue
            if bin_len == 0:
                tau_b = np.ones(num_unique)
            else:
                tau_b = tau_sum / bin_len
            scores = remaining * tau_b * eta_pow
            scores = np.where(fits, scores, 0.0)
            total = scores.sum()
            if total <= 0:
                idxs = np.where(fits)[0]
                choice = int(np.random.choice(idxs))
            else:
                probs = scores / total
                choice = int(np.random.choice(num_unique, p=probs))
            size = self.unique_sizes[choice]
            current_bin.add_item(size)
            remaining[choice] -= 1
            total_remaining -= 1
            tau_sum += tau[choice]
            bin_len += 1

        if current_bin.items:
            solution.append(current_bin)
        return solution

    def run(self, target_bins: Optional[int] = None):
        start_time = time.time()
        global_best_solution = None
        global_best_fitness = -1.0
        best_found_at_iteration = 0

        for iteration in range(self.max_iter):
            iteration_best_solution = None
            iteration_best_fitness = -1.0

            for _ in range(self.num_ants):
                solution = self.build_solution()
                fitness = self.calculate_fitness(solution)
                if fitness > iteration_best_fitness:
                    iteration_best_fitness = fitness
                    iteration_best_solution = solution

            if iteration_best_fitness > global_best_fitness:
                global_best_fitness = iteration_best_fitness
                global_best_solution = iteration_best_solution
                best_found_at_iteration = iteration + 1

            if target_bins is not None and global_best_solution is not None \
               and len(global_best_solution) <= target_bins:
                break

            if (iteration + 1) % self.gamma == 0:
                s_best = global_best_solution
                f_best = global_best_fitness
            else:
                s_best = iteration_best_solution
                f_best = iteration_best_fitness

            self.tau_matrix *= self.config.rho

            for bin in s_best:
                size_counts = {}
                for item in bin.items:
                    size_counts[item] = size_counts.get(item, 0) + 1
                unique_items_in_bin = list(size_counts.keys())
                for i in range(len(unique_items_in_bin)):
                    for j in range(i, len(unique_items_in_bin)):
                        item_a = unique_items_in_bin[i]
                        item_b = unique_items_in_bin[j]
                        idx_a = self.size_to_idx[item_a]
                        idx_b = self.size_to_idx[item_b]
                        if item_a == item_b:
                            cnt = size_counts[item_a]
                            if cnt > 1:
                                m = cnt * (cnt - 1) // 2
                                self.tau_matrix[idx_a, idx_b] += m * f_best
                        else:
                            a = size_counts[item_a]
                            b = size_counts[item_b]
                            m = a * b
                            deposit = m * f_best
                            self.tau_matrix[idx_a, idx_b] += deposit
                            self.tau_matrix[idx_b, idx_a] += deposit

            np.clip(self.tau_matrix, a_min=self.tau_min, a_max=None, out=self.tau_matrix)

        exec_time = time.time() - start_time
        metrics = {
            "Total_Bins": len(global_best_solution),
            "Fitness": round(global_best_fitness, 6),
            "Execution_Time_sec": round(exec_time, 4),
            "Beta": self.config.beta,
        }
        return global_best_solution, global_best_fitness, metrics

# ============================================================================
# Una corrida -> dict con las 10 columnas del contrato
# ============================================================================

def run_one(instancia: str, semilla: int, fuzzy_on: bool) -> Optional[dict]:
    filepath = os.path.join(INSTANCES_DIR, instancia)
    if not os.path.exists(filepath):
        print(f"[OMITIDA] no existe: {filepath}")
        return None

    capacity, opt_in_file, weights = read_instance(filepath)

    np.random.seed(semilla)
    random.seed(semilla)

    if fuzzy_on:
        wbar, r = instance_features(weights, capacity)
        theta = infer_theta(wbar, r)
        beta = map_beta(theta, BETA_MIN, BETA_MAX)
        modo = "fuzzy"
        params = f"theta={theta:.4f};beta={beta:.4f}"
    else:
        beta = BETA_BASE
        modo = "base"
        params = f"beta={beta:.1f}"

    config = ACOConfig(
        beta=beta, rho=0.95, k_fitness=2, p_best=0.05,
        target_evaluations=TARGET_EVALUATIONS,
    )
    aco = BPP_ACO(items=weights, capacity=capacity, config=config)
    solution, fitness, metrics = aco.run(target_bins=opt_in_file)

    contenedores = metrics["Total_Bins"]
    gap = contenedores - opt_in_file

    return {
        "algoritmo": "aco",
        "instancia": instancia,
        "semilla": semilla,
        "modo": modo,
        "parametros": params,
        "contenedores": contenedores,
        "fitness": f"{fitness:.6f}",
        "optimo_conocido": opt_in_file,
        "gap": gap,
        "tiempo_s": f"{metrics['Execution_Time_sec']:.4f}",
    }

# ============================================================================
# Ejecucion unica: recorre instancias x semillas x modos y escribe el CSV
# ============================================================================

def main():
    with open(INSTANCES_LIST, "r") as f:
        instancias = [ln.strip() for ln in f
                      if ln.strip() and not ln.startswith("#")]

    modos = []
    if RUN_BASE:
        modos.append(False)
    if RUN_FUZZY:
        modos.append(True)

    total = len(instancias) * len(SEEDS) * len(modos)
    etiqueta_modos = ("base " if RUN_BASE else "") + ("fuzzy" if RUN_FUZZY else "")
    print(f"Instancias: {len(instancias)} | Semillas: {SEEDS} | Modos: {etiqueta_modos}")
    print(f"Corridas previstas: {total} | Presupuesto ACO: {TARGET_EVALUATIONS}\n")

    cols = ["algoritmo", "instancia", "semilla", "modo", "parametros",
            "contenedores", "fitness", "optimo_conocido", "gap", "tiempo_s"]

    filas = []
    hechas = 0
    for instancia in instancias:
        for fuzzy_on in modos:
            for semilla in SEEDS:
                row = run_one(instancia, semilla, fuzzy_on)
                hechas += 1
                if row is not None:
                    filas.append(row)
                    modo = "fuzzy" if fuzzy_on else "base"
                    print(f"  ({hechas}/{total}) {instancia} | {modo} | "
                          f"seed {semilla} | bins {row['contenedores']} "
                          f"(opt {row['optimo_conocido']}) | {row['tiempo_s']}s")

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        if WRITE_HEADER:
            writer.writeheader()
        for row in filas:
            writer.writerow(row)

    print(f"\nListo. {len(filas)} corridas escritas en {OUTPUT_CSV}")
    if WRITE_HEADER:
        print("Nota: el CSV incluye encabezado. Si lo concatenas con "
              "resultados_maestros.csv, omite la primera linea para no duplicarlo.")


if __name__ == "__main__":
    main()