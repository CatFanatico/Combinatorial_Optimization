// ============================================================================
// main.rs  --  Corredor de experimentos
//
// Recorre las instancias listadas en instances.txt (carpeta unica INSTANCES_DIR),
// para cada semilla y cada modo (base/fuzzy) corre los 4 algoritmos de Rust,
// y escribe:
//   - resultados_maestros.csv : una fila por corrida (contrato de 10 columnas)
//   - resumen_consola         : gap medio por algoritmo/modo en stdout
//
// El analisis estadistico fino y las graficas los hace analisis.py leyendo el
// CSV maestro. ACO (Python) se corre por separado y se concatena su CSV.
//
//   cargo build --release
//   ./target/release/bpp_fuzzy
// ============================================================================

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};

use bpp_fuzzy::genetico::run_ga;
use bpp_fuzzy::grasp::run_grasp;
use bpp_fuzzy::hill_climbing::run_hc;
use bpp_fuzzy::simulated_annealing::run_sa;
use bpp_fuzzy::{load_data, validate, AlgoOutput, Data};

const INSTANCES_DIR: &str = "instancias clásicas";
const INSTANCES_LIST: &str = "instances.txt";
const OUTPUT_CSV: &str = "resultados_maestros.csv";

const SEEDS: &[u64] = &[1, 2, 3];
const MODOS: &[bool] = &[false, true]; // false=base, true=fuzzy
const GRASP_ALPHA: f64 = 0.3;

fn main() {
    // Leer lista de instancias
    let f = File::open(INSTANCES_LIST).expect("no se pudo abrir instances.txt");
    let instancias: Vec<String> = BufReader::new(f)
        .lines()
        .filter_map(|l| l.ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
        .collect();

    println!(
        "Instancias: {} | Semillas: {:?} | Modos: base/fuzzy",
        instancias.len(),
        SEEDS
    );

    let mut filas: Vec<AlgoOutput> = Vec::new();

    for nombre in &instancias {
        let ruta = format!("{}/{}", INSTANCES_DIR, nombre);
        let mut peso_total = 0.0;
        let instance: Data = match load_data(&ruta, &mut peso_total) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[OMITIDA] {}: {}", ruta, e);
                continue;
            }
        };

        for &fuzzy_on in MODOS {
            for &seed in SEEDS {
                let corridas = vec![
                    run_hc(&instance, nombre, seed, fuzzy_on),
                    run_sa(&instance, nombre, seed, fuzzy_on),
                    run_grasp(&instance, nombre, seed, GRASP_ALPHA, fuzzy_on),
                    run_ga(&instance, nombre, seed, fuzzy_on),
                ];
                for out in corridas {
                    let modo = if fuzzy_on { "fuzzy" } else { "base" };
                    println!(
                        "{} | {} | {} | seed {} | bins {} (opt {})",
                        nombre, out.algoritmo, modo, seed, out.contenedores, instance.best_solution
                    );
                    filas.push(out);
                }
            }
        }
    }

    // Escribir CSV maestro
    let mut out = File::create(OUTPUT_CSV).expect("no se pudo crear el CSV");
    writeln!(out, "{}", AlgoOutput::header()).unwrap();
    for fila in &filas {
        writeln!(out, "{}", fila.to_csv_line()).unwrap();
    }
    println!("\nEscrito {} ({} filas)", OUTPUT_CSV, filas.len());

    resumen_consola(&filas);
    let _ = validate; // disponible para depuracion si se requiere
}

/// Resumen rapido en consola: gap medio por (algoritmo, modo).
fn resumen_consola(filas: &[AlgoOutput]) {
    // clave: (algoritmo, modo) -> (suma_gap, n)
    let mut acc: BTreeMap<(String, String), (f64, usize)> = BTreeMap::new();
    for f in filas {
        let e = acc.entry((f.algoritmo.clone(), f.modo.clone())).or_insert((0.0, 0));
        e.0 += f.gap;
        e.1 += 1;
    }
    println!("\n--- Gap medio por algoritmo y modo ---");
    println!("{:<8} {:<6} {:>10} {:>6}", "alg", "modo", "gap_medio", "n");
    for ((alg, modo), (suma, n)) in &acc {
        println!("{:<8} {:<6} {:>10.4} {:>6}", alg, modo, suma / *n as f64, n);
    }
}
