// ============================================================================
// genetico.rs
//
// Algoritmo genetico de agrupamiento (grouping GA) para BPP-1D, con elite
// sembrado por GRASP. El difuso modula la INTENSIDAD de reconstruccion de la
// mutacion ruina-y-reconstruye:  nb' = ceil((1 + theta) * nb).
//
// NOTA: reconstruccion en el espiritu de tu GA (no se disponia del codigo
// completo de los operadores). Sustituye crossover/mutation por los tuyos si
// quieres reproducir exactamente tu version GGA-CGT.
// ============================================================================

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::time::Instant;

use crate::grasp::greedy_randomized_construction;
use crate::simulated_annealing::simulated_annealing;
use crate::{
    construct, fitness, fuzzy, insert_item, is_better, AlgoOutput, Data, Individual, EPSILON,
};

const POBLACION: usize = 30;
const GENERACIONES: usize = 120;
const P_CRUZA: f64 = 0.8;
const P_MUTA: f64 = 0.3;
const NB_BASE: usize = 2; // contenedores a destruir en la mutacion base

pub fn run_ga(instance: &Data, instancia: &str, seed: u64, fuzzy_on: bool) -> AlgoOutput {
    let start = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);

    let (factor_nb, threshold, params) = if fuzzy_on {
        let theta = crate::theta_de_instancia(instance);
        (
            fuzzy::map_nb_factor(theta),
            Some(fuzzy::fill_threshold(theta, instance.bin_capacity)),
            format!("theta={:.4};nb_factor={:.3}", theta, fuzzy::map_nb_factor(theta)),
        )
    } else {
        (1.0, None, "base".to_string())
    };

    // Poblacion inicial
    let mut pop: Vec<Individual> = (0..POBLACION)
        .map(|_| construct(instance, &mut rng, threshold))
        .collect();

    // Elite sembrado por GRASP (como en tu version)
    let elite_seed = greedy_randomized_construction(instance, &mut rng, 0.3);
    let (elite_seed, _) = simulated_annealing(instance, elite_seed, 150, &mut rng);
    pop[0] = elite_seed;

    // Mantener al mejor en pop[0]
    ordenar_por_calidad(&mut pop, instance);

    for _ in 0..GENERACIONES {
        let mut nueva: Vec<Individual> = Vec::with_capacity(POBLACION);
        nueva.push(pop[0].clone()); // elitismo

        while nueva.len() < POBLACION {
            let p1 = seleccion_torneo(&pop, instance, &mut rng);
            let p2 = seleccion_torneo(&pop, instance, &mut rng);

            let mut hijo = if rng.gen_range(0.0..1.0) < P_CRUZA {
                cruza_grupos(&pop[p1], &pop[p2], instance, &mut rng, threshold)
            } else {
                pop[p1].clone()
            };

            if rng.gen_range(0.0..1.0) < P_MUTA {
                let nb = ((NB_BASE as f64) * factor_nb).ceil() as usize;
                mutacion_ruina_reconstruye(&mut hijo, instance, nb, &mut rng, threshold);
            }

            nueva.push(hijo);
        }

        pop = nueva;
        ordenar_por_calidad(&mut pop, instance);
    }

    let best = pop[0].clone();
    let contenedores = best.items.len();
    let fit = fitness(&best, instance);

    AlgoOutput {
        algoritmo: "ga".into(),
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

fn ordenar_por_calidad(pop: &mut [Individual], instance: &Data) {
    pop.sort_by(|a, b| {
        if is_better(a, b, instance) {
            std::cmp::Ordering::Less
        } else if is_better(b, a, instance) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
}

fn seleccion_torneo(pop: &[Individual], instance: &Data, rng: &mut StdRng) -> usize {
    let a = rng.gen_range(0..pop.len());
    let b = rng.gen_range(0..pop.len());
    if is_better(&pop[a], &pop[b], instance) {
        a
    } else {
        b
    }
}

/// Cruza por grupos: copia algunos contenedores "buenos" de p1, luego inyecta
/// contenedores de p2 que no solapen, y reinserta los items faltantes.
fn cruza_grupos(
    p1: &Individual,
    p2: &Individual,
    instance: &Data,
    rng: &mut StdRng,
    threshold: Option<f64>,
) -> Individual {
    let c = instance.bin_capacity;
    let mut hijo = Individual::default();
    let mut asignado = vec![false; instance.number_items];

    // Tomar la mitad de los bins mas llenos de p1
    let mut orden1: Vec<usize> = (0..p1.items.len()).collect();
    orden1.sort_by(|&i, &j| p1.bin_fullness[j].partial_cmp(&p1.bin_fullness[i]).unwrap());
    let toma1 = p1.items.len() / 2;
    for &bi in orden1.iter().take(toma1) {
        if p1.items[bi].iter().any(|&it| asignado[it]) {
            continue;
        }
        for &it in &p1.items[bi] {
            asignado[it] = true;
        }
        hijo.items.push(p1.items[bi].clone());
        hijo.bin_fullness.push(p1.bin_fullness[bi]);
    }

    // Inyectar bins de p2 que no solapen con lo ya asignado
    for bi in 0..p2.items.len() {
        if p2.items[bi].iter().any(|&it| asignado[it]) {
            continue;
        }
        for &it in &p2.items[bi] {
            asignado[it] = true;
        }
        hijo.items.push(p2.items[bi].clone());
        hijo.bin_fullness.push(p2.bin_fullness[bi]);
    }

    // Reinsertar items faltantes
    let mut faltantes: Vec<usize> = (0..instance.number_items).filter(|&it| !asignado[it]).collect();
    faltantes.shuffle(rng);
    for it in faltantes {
        insert_item(&mut hijo, it, instance.weights[it], c, threshold);
    }

    hijo
}

/// Mutacion ruina-y-reconstruye: elimina nb contenedores al azar y reinserta
/// sus items. nb se acota a los contenedores disponibles.
fn mutacion_ruina_reconstruye(
    sol: &mut Individual,
    instance: &Data,
    nb: usize,
    rng: &mut StdRng,
    threshold: Option<f64>,
) {
    if sol.items.len() <= 1 {
        return;
    }
    let nb = nb.max(1).min(sol.items.len().saturating_sub(1));
    let c = instance.bin_capacity;

    let mut indices: Vec<usize> = (0..sol.items.len()).collect();
    indices.shuffle(rng);
    let destruir: Vec<usize> = indices.into_iter().take(nb).collect();

    // Recolectar items liberados y eliminar bins (de mayor a menor indice)
    let mut liberados: Vec<usize> = Vec::new();
    let mut destruir_ord = destruir.clone();
    destruir_ord.sort_unstable_by(|a, b| b.cmp(a));
    for bi in destruir_ord {
        liberados.extend(sol.items[bi].iter().copied());
        sol.items.remove(bi);
        sol.bin_fullness.remove(bi);
    }

    liberados.shuffle(rng);
    for it in liberados {
        insert_item(sol, it, instance.weights[it], c, threshold);
    }
    let _ = EPSILON;
}
