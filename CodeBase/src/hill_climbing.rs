// ============================================================================
// hill_climbing.rs
//
// Multiarranque + busqueda local por reubicacion (best/first-improvement).
// El difuso interviene SOLO la construccion inicial (umbral theta*C).
//
// Reconstruido a partir de tu implementacion (rbf + search_in_neighborhood_delta1),
// unificando fitness y movimientos con lib.rs.
// ============================================================================

use rand::rngs::StdRng;
use rand::SeedableRng;
use std::time::Instant;

use crate::{
    construct, fitness, fuzzy, is_better, AlgoOutput, Data, Individual, EPSILON,
};

const N_ARRANQUES: usize = 10;
const MAX_PASADAS: usize = 1000;

pub fn run_hc(instance: &Data, instancia: &str, seed: u64, fuzzy_on: bool) -> AlgoOutput {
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

    // Multiarranque
    let mut mejor: Option<Individual> = None;
    for _ in 0..N_ARRANQUES {
        let mut sol = construct(instance, &mut rng, threshold);
        local_search_relocate(&mut sol, instance);
        if mejor.as_ref().map_or(true, |m| is_better(&sol, m, instance)) {
            mejor = Some(sol);
        }
        // Corte si ya alcanzamos el optimo conocido
        if let Some(m) = &mejor {
            if m.items.len() <= instance.best_solution as usize {
                break;
            }
        }
    }

    let best = mejor.unwrap_or_default();
    let contenedores = best.items.len();
    let fit = fitness(&best, instance);

    AlgoOutput {
        algoritmo: "hc".into(),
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

/// Busqueda local por reubicacion. First-improvement con dos prioridades:
///   1. cualquier movimiento que VACIE un contenedor (reduce N) se acepta;
///   2. en otro caso, se acepta si aumenta la suma de cuadrados de llenado.
/// Ambas son coherentes con el criterio lexicografico de is_better.
fn local_search_relocate(sol: &mut Individual, instance: &Data) {
    let c = instance.bin_capacity;
    let mut pasadas = 0;
    loop {
        if pasadas >= MAX_PASADAS {
            break;
        }
        pasadas += 1;
        let mut movido = false;

        'scan: for i in 0..sol.items.len() {
            let mut r = 0;
            while r < sol.items[i].len() {
                let item = sol.items[i][r];
                let w = instance.weights[item];
                let a = sol.bin_fullness[i];
                let vacia_bin = sol.items[i].len() == 1;

                for j in 0..sol.items.len() {
                    if i == j {
                        continue;
                    }
                    let b = sol.bin_fullness[j];
                    if b + w > c + EPSILON {
                        continue;
                    }
                    // ganancia (no normalizada) de mover el item de i a j
                    let gain = 2.0 * w * (b - a + w);
                    let aceptar = vacia_bin || gain > EPSILON;
                    if aceptar {
                        // aplicar
                        sol.items[i].remove(r);
                        sol.items[j].push(item);
                        sol.bin_fullness[i] -= w;
                        sol.bin_fullness[j] += w;
                        if sol.items[i].is_empty() {
                            sol.items.remove(i);
                            sol.bin_fullness.remove(i);
                        }
                        movido = true;
                        break 'scan;
                    }
                }
                r += 1;
            }
        }

        if !movido {
            break;
        }
    }
}
