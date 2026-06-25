// ============================================================================
// simulated_annealing.rs
//
// SA con vecindario swap/transfer (transferir singleton primero), criterio de
// Metropolis sobre el fitness normalizado y enfriamiento adaptativo por tasa
// de aceptacion. El difuso interviene SOLO la construccion inicial.
//
// Reconstruido de tu simulated_annealing.rs, con RNG sembrado (reproducible)
// para poder reutilizarlo desde GRASP y el GA.
// ============================================================================

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::time::Instant;

use crate::{
    construct, fitness, fuzzy, is_better, swap, transfer, AlgoOutput, Data, Individual, EPSILON,
};

const T0: f64 = 10.0;
const INTENTOS_POR_TEMP: usize = 50;

pub fn run_sa(instance: &Data, instancia: &str, seed: u64, fuzzy_on: bool) -> AlgoOutput {
    let start = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);

    let (threshold, params) = if fuzzy_on {
        let theta = crate::theta_de_instancia(instance);
        (
            Some(fuzzy::fill_threshold(theta, instance.bin_capacity)),
            format!("theta={:.4}", theta),
        )
    } else {
        (None, "base".to_string())
    };

    let sol0 = construct(instance, &mut rng, threshold);
    let max_niveles = 600;
    let best = simulated_annealing(instance, sol0, max_niveles, &mut rng).0;

    let contenedores = best.items.len();
    let fit = fitness(&best, instance);

    AlgoOutput {
        algoritmo: "sa".into(),
        instancia: instancia.into(),
        semilla: seed,
        modo: if fuzzy_on { "fuzzy" } else { "base" }.into(),
        parametros: params,
        contenedores,
        fitness: fit,
        optimo_conocido: instance.best_solution,
        gap: contenedores as f64 - instance.best_solution,
        tiempo_s: start.elapsed().as_secs_f64(),
    }
}

/// Nucleo de SA reutilizable. Devuelve (mejor_solucion, movimientos_aceptados).
/// Recibe el rng sembrado para ser reproducible y componible (GRASP/GA).
pub fn simulated_annealing(
    instance: &Data,
    mut sol: Individual,
    max_niveles: usize,
    rng: &mut StdRng,
) -> (Individual, usize) {
    let mut t = T0;
    let mut fit = fitness(&sol, instance);
    let mut best = sol.clone();
    let mut movimientos = 0usize;

    for _ in 0..max_niveles {
        let mut aceptados = 0usize;
        for _ in 0..INTENTOS_POR_TEMP {
            if sol.items.len() < 2 {
                break;
            }
            let mut cand = sol.clone();
            let movido = try_transfer_singleton(&mut cand, instance, rng)
                || try_random_swap(&mut cand, instance, rng);
            if !movido {
                continue;
            }
            let fit2 = fitness(&cand, instance);
            let mejor_obj = is_better(&cand, &sol, instance);
            let aceptar = if mejor_obj || fit2 >= fit {
                true
            } else {
                let p = ((fit2 - fit) / t.max(1e-12)).exp();
                rng.gen_range(0.0..1.0) < p
            };
            if aceptar {
                sol = cand;
                fit = fit2;
                aceptados += 1;
                movimientos += 1;
                if is_better(&sol, &best, instance) {
                    best = sol.clone();
                }
            }
        }
        temp_update(INTENTOS_POR_TEMP, aceptados, &mut t);
    }

    (best, movimientos)
}

fn try_transfer_singleton(sol: &mut Individual, instance: &Data, rng: &mut StdRng) -> bool {
    let mut singles: Vec<usize> = sol
        .items
        .iter()
        .enumerate()
        .filter_map(|(i, b)| if b.len() == 1 { Some(i) } else { None })
        .collect();
    singles.shuffle(rng);
    for i in singles {
        if i >= sol.items.len() || sol.items[i].len() != 1 {
            continue;
        }
        let w = instance.weights[sol.items[i][0]];
        let mut destinos: Vec<usize> = (0..sol.items.len())
            .filter(|&j| j != i && sol.bin_fullness[j] + w <= instance.bin_capacity + EPSILON)
            .collect();
        destinos.shuffle(rng);
        if let Some(&j) = destinos.first() {
            return transfer(sol, instance, i, j, 0);
        }
    }
    false
}

fn try_random_swap(sol: &mut Individual, instance: &Data, rng: &mut StdRng) -> bool {
    if sol.items.len() < 2 {
        return false;
    }
    let intentos = sol.items.len() * 2 + 10;
    for _ in 0..intentos {
        let i = rng.gen_range(0..sol.items.len());
        let j = rng.gen_range(0..sol.items.len());
        if i == j || sol.items[i].is_empty() || sol.items[j].is_empty() {
            continue;
        }
        let r = rng.gen_range(0..sol.items[i].len());
        let s = rng.gen_range(0..sol.items[j].len());
        if swap(sol, instance, i, j, r, s) {
            return true;
        }
    }
    false
}

fn temp_update(intentos: usize, aceptados: usize, t: &mut f64) {
    if intentos == 0 {
        return;
    }
    let sr = aceptados as f64 / intentos as f64;
    if sr > 0.96 {
        *t /= 2.0;
    } else if sr > 0.15 {
        *t *= 0.95;
    } else {
        *t *= 0.8;
    }
    if *t < 1e-12 {
        *t = 1e-12;
    }
}
