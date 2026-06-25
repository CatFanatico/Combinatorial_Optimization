// ============================================================================
// lib.rs  --  Tipos y utilidades comunes a los 4 algoritmos
//
// Decisiones de unificacion (para que los algoritmos sean comparables):
//   - fitness = (1/N) * sum (fill_b / C)^2     (Falkenauer normalizado)
//   - criterio de calidad lexicografico: menos contenedores, luego mas fitness
//   - movimientos swap/transfer con tolerancia EPSILON, devuelven bool
//   - construccion parametrizable: First-Fit (base) o Best-Fit sesgado (fuzzy)
// ============================================================================

pub mod fuzzy;
pub mod hill_climbing;
pub mod simulated_annealing;
pub mod grasp;
pub mod genetico;

use std::fs::File;
use std::io::{self, BufRead, BufReader};

pub const EPSILON: f64 = 1e-6;

#[derive(Clone, Debug)]
pub struct Data {
    pub number_items: usize,
    pub bin_capacity: f64,
    pub best_solution: f64, // optimo conocido (numero de contenedores)
    pub weights: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct Individual {
    pub bin_fullness: Vec<f64>,
    pub items: Vec<Vec<usize>>,
}

// ----------------------------------------------------------------------------
// Contrato de salida comun. Cada corrida produce uno de estos; main lo
// convierte en una linea CSV con 10 columnas.
// ----------------------------------------------------------------------------
pub struct AlgoOutput {
    pub algoritmo: String,
    pub instancia: String,
    pub semilla: u64,
    pub modo: String, // "base" | "fuzzy"
    pub parametros: String,
    pub contenedores: usize,
    pub fitness: f64,
    pub optimo_conocido: f64,
    pub gap: f64,
    pub tiempo_s: f64,
}

impl AlgoOutput {
    pub fn header() -> &'static str {
        "algoritmo,instancia,semilla,modo,parametros,contenedores,fitness,optimo_conocido,gap,tiempo_s"
    }
    pub fn to_csv_line(&self) -> String {
        format!(
            "{},{},{},{},{},{},{:.6},{},{},{:.4}",
            self.algoritmo,
            self.instancia,
            self.semilla,
            self.modo,
            self.parametros,
            self.contenedores,
            self.fitness,
            self.optimo_conocido,
            self.gap,
            self.tiempo_s
        )
    }
}

// ----------------------------------------------------------------------------
// Carga de instancia (mismo formato que tus archivos: lineas alternadas con
// encabezados que se ignoran).
// ----------------------------------------------------------------------------
pub fn load_data(file_path: &str, total_accumulated_weight: &mut f64) -> io::Result<Data> {
    let file = File::open(file_path)?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();

    reader.read_line(&mut line)?;
    line.clear();
    reader.read_line(&mut line)?;
    let number_items: usize = line.trim().parse().expect("number_items invalido");
    line.clear();
    reader.read_line(&mut line)?;
    line.clear();
    reader.read_line(&mut line)?;
    let bin_capacity: f64 = line.trim().parse().expect("bin_capacity invalida");
    line.clear();
    reader.read_line(&mut line)?;
    line.clear();
    reader.read_line(&mut line)?;
    let best_solution: f64 = line.trim().parse().expect("best_solution invalido");
    line.clear();
    reader.read_line(&mut line)?;
    line.clear();

    let mut weights: Vec<f64> = Vec::with_capacity(number_items);
    for _ in 0..number_items {
        line.clear();
        reader.read_line(&mut line)?;
        let w: f64 = line.trim().parse().expect("peso invalido");
        weights.push(w);
        *total_accumulated_weight += w;
    }

    Ok(Data {
        number_items,
        bin_capacity,
        best_solution,
        weights,
    })
}

// ----------------------------------------------------------------------------
// Fitness y comparacion
// ----------------------------------------------------------------------------
pub fn fitness(sol: &Individual, instance: &Data) -> f64 {
    let n = sol.bin_fullness.len();
    if n == 0 {
        return 0.0;
    }
    let mut s = 0.0;
    for f in &sol.bin_fullness {
        s += (f / instance.bin_capacity).powi(2);
    }
    s / n as f64
}

/// Lexicografico: menos contenedores es mejor; a igualdad, mayor fitness.
pub fn is_better(candidate: &Individual, best: &Individual, instance: &Data) -> bool {
    if candidate.items.is_empty() {
        return false;
    }
    if best.items.is_empty() {
        return true;
    }
    if candidate.items.len() != best.items.len() {
        return candidate.items.len() < best.items.len();
    }
    fitness(candidate, instance) > fitness(best, instance)
}

// ----------------------------------------------------------------------------
// Movimientos (devuelven true si se aplicaron)
// ----------------------------------------------------------------------------
pub fn swap(sol: &mut Individual, instance: &Data, i: usize, j: usize, r: usize, s: usize) -> bool {
    if i == j {
        return false;
    }
    let a = sol.items[i][r];
    let b = sol.items[j][s];
    let wa = instance.weights[a];
    let wb = instance.weights[b];
    let nfi = sol.bin_fullness[i] - wa + wb;
    let nfj = sol.bin_fullness[j] - wb + wa;
    if nfi > instance.bin_capacity + EPSILON || nfj > instance.bin_capacity + EPSILON {
        return false;
    }
    sol.items[i][r] = b;
    sol.items[j][s] = a;
    sol.bin_fullness[i] = nfi;
    sol.bin_fullness[j] = nfj;
    true
}

/// Transfiere el item en posicion r del bin i al bin j. Si i queda vacio, se elimina.
pub fn transfer(sol: &mut Individual, instance: &Data, i: usize, j: usize, r: usize) -> bool {
    if i == j || i >= sol.items.len() || j >= sol.items.len() || r >= sol.items[i].len() {
        return false;
    }
    let item = sol.items[i][r];
    let w = instance.weights[item];
    if sol.bin_fullness[j] + w > instance.bin_capacity + EPSILON {
        return false;
    }
    sol.items[i].remove(r);
    sol.items[j].push(item);
    sol.bin_fullness[i] -= w;
    sol.bin_fullness[j] += w;
    if sol.items[i].is_empty() {
        sol.items.remove(i);
        sol.bin_fullness.remove(i);
    }
    true
}

// ----------------------------------------------------------------------------
// Construccion parametrizable.
//   threshold = None        -> First-Fit (modo base)
//   threshold = Some(theta*C)-> Best-Fit sesgado a superar el umbral (modo fuzzy)
// ----------------------------------------------------------------------------
pub fn insert_item(sol: &mut Individual, item: usize, w: f64, capacity: f64, threshold: Option<f64>) {
    match threshold {
        None => {
            for i in 0..sol.bin_fullness.len() {
                if sol.bin_fullness[i] + w <= capacity + EPSILON {
                    sol.items[i].push(item);
                    sol.bin_fullness[i] += w;
                    return;
                }
            }
            sol.items.push(vec![item]);
            sol.bin_fullness.push(w);
        }
        Some(th) => {
            let mut best: Option<usize> = None;
            let mut best_resto = f64::INFINITY;
            let mut best_sobre = false;
            for i in 0..sol.bin_fullness.len() {
                let nuevo = sol.bin_fullness[i] + w;
                if nuevo <= capacity + EPSILON {
                    let resto = capacity - nuevo;
                    let sobre = nuevo >= th;
                    let mejor = match (sobre, best_sobre) {
                        (true, false) => true,
                        (true, true) => resto < best_resto,
                        (false, false) => resto < best_resto,
                        (false, true) => false,
                    };
                    if mejor {
                        best = Some(i);
                        best_resto = resto;
                        best_sobre = sobre;
                    }
                }
            }
            match best {
                Some(i) => {
                    sol.items[i].push(item);
                    sol.bin_fullness[i] += w;
                }
                None => {
                    sol.items.push(vec![item]);
                    sol.bin_fullness.push(w);
                }
            }
        }
    }
}

use rand::rngs::StdRng;
use rand::seq::SliceRandom;

/// Construye una solucion completa con orden aleatorio (segun rng).
pub fn construct(instance: &Data, rng: &mut StdRng, threshold: Option<f64>) -> Individual {
    let mut items: Vec<usize> = (0..instance.number_items).collect();
    items.shuffle(rng);
    let mut sol = Individual::default();
    for &it in &items {
        insert_item(&mut sol, it, instance.weights[it], instance.bin_capacity, threshold);
    }
    sol
}

/// Verifica factibilidad (util para depurar; el main puede invocarla).
pub fn validate(sol: &Individual, instance: &Data) -> Result<(), String> {
    if sol.items.len() != sol.bin_fullness.len() {
        return Err("items y bin_fullness difieren en longitud".into());
    }
    let mut visto = vec![false; instance.number_items];
    let mut count = 0;
    for (bi, bin) in sol.items.iter().enumerate() {
        if bin.is_empty() {
            return Err(format!("contenedor {} vacio", bi));
        }
        let real: f64 = bin.iter().map(|&x| instance.weights[x]).sum();
        if real > instance.bin_capacity + EPSILON {
            return Err(format!("contenedor {} excede capacidad", bi));
        }
        if (sol.bin_fullness[bi] - real).abs() > 1e-3 {
            return Err(format!("llenado registrado != real en bin {}", bi));
        }
        for &it in bin {
            if visto[it] {
                return Err(format!("item {} duplicado", it));
            }
            visto[it] = true;
            count += 1;
        }
    }
    if count != instance.number_items {
        return Err(format!("faltan items: {} de {}", count, instance.number_items));
    }
    Ok(())
}

/// Auxiliar: (wbar, r) -> theta, para los algoritmos en modo fuzzy.
pub fn theta_de_instancia(instance: &Data) -> f64 {
    let (wbar, r) = fuzzy::instance_features(&instance.weights, instance.bin_capacity);
    fuzzy::infer_theta(wbar, r, 101)
}
