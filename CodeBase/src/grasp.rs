// ============================================================================
// grasp.rs
//
// GRASP: construccion voraz aleatorizada (RCL) + SA como busqueda local.
// El difuso modula la VORACIDAD alpha:  alpha(theta) = (1 - theta) * alpha_max.
//
// Reconstruido de tu grasp.rs, con SA reproducible (rng sembrado).
// ============================================================================

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::time::Instant;

use crate::simulated_annealing::simulated_annealing;
use crate::{fitness, fuzzy, insert_item, is_better, AlgoOutput, Data, Individual, EPSILON};

const ITERACIONES: usize = 100;
const SA_NIVELES: usize = 200;

pub fn run_grasp(
    instance: &Data,
    instancia: &str,
    seed: u64,
    alpha_base: f64,
    fuzzy_on: bool,
) -> AlgoOutput {
    let start = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);

    let (alpha, params) = if fuzzy_on {
        let theta = crate::theta_de_instancia(instance);
        let a = fuzzy::map_alpha(theta, alpha_base.max(0.5)); // alpha_max = max(base,0.5)
        (a, format!("theta={:.4};alpha={:.4}", theta, a))
    } else {
        (alpha_base, format!("alpha={:.4}", alpha_base))
    };

    let mut mejor: Option<Individual> = None;
    for _ in 0..ITERACIONES {
        let sol = greedy_randomized_construction(instance, &mut rng, alpha);
        let (refinada, _) = simulated_annealing(instance, sol, SA_NIVELES, &mut rng);
        if mejor.as_ref().map_or(true, |m| is_better(&refinada, m, instance)) {
            mejor = Some(refinada);
        }
    }

    let best = mejor.unwrap_or_default();
    let contenedores = best.items.len();
    let fit = fitness(&best, instance);

    AlgoOutput {
        algoritmo: "grasp".into(),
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

/// Construccion voraz aleatorizada con RCL por costo incremental.
/// El costo de un item es el espacio que DESPERDICIA en su mejor ajuste actual
/// (menor desperdicio = mejor); la RCL toma los de menor costo segun alpha.
pub fn greedy_randomized_construction(
    instance: &Data,
    rng: &mut StdRng,
    alpha: f64,
) -> Individual {
    let mut sol = Individual::default();
    let mut restantes: Vec<usize> = (0..instance.number_items).collect();
    restantes.shuffle(rng);
    let c = instance.bin_capacity;

    while !restantes.is_empty() {
        // costo = desperdicio del mejor bin donde cabe; si no cabe en ninguno,
        // costo = capacidad - peso (abriria un bin nuevo).
        let costos: Vec<f64> = restantes
            .iter()
            .map(|&it| {
                let w = instance.weights[it];
                let mut mejor_resto = c - w; // abrir bin nuevo
                for i in 0..sol.bin_fullness.len() {
                    let nuevo = sol.bin_fullness[i] + w;
                    if nuevo <= c + EPSILON {
                        let resto = c - nuevo;
                        if resto < mejor_resto {
                            mejor_resto = resto;
                        }
                    }
                }
                mejor_resto
            })
            .collect();

        let cmin = costos.iter().cloned().fold(f64::INFINITY, f64::min);
        let cmax = costos.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let umbral = cmin + alpha * (cmax - cmin);

        let rcl: Vec<usize> = (0..restantes.len())
            .filter(|&k| costos[k] <= umbral + EPSILON)
            .collect();

        let &k = rcl.choose(rng).unwrap();
        let it = restantes[k];
        let w = instance.weights[it];
        insert_item(&mut sol, it, w, c, None); // First-Fit dentro de la construccion
        restantes.remove(k);
    }

    sol
}
