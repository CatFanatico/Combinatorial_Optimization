// ============================================================================
// fuzzy.rs  --  Sistema de reglas difuso tipo Mamdani con defuzificación
//               por centroide, para modular parámetros de los algoritmos
//               de BPP-1D según la dificultad de la instancia.
//
// Entradas:  wbar = (1/n) * sum(w_i) / C     (peso promedio normalizado)
//            r    = (w_max - w_min) / C       (rango normalizado)
// Salida:    theta in [0,1]                   (agresividad de compactación)
//
// Diseño deliberadamente compacto (primera aproximación):
//   - 3 términos por variable, 9 reglas.
//   - Conjunto "medio" de wbar centrado en 0.30 (zona de mayor dificultad
//     según Carmona-Arroyo et al.).
//   - Operadores Mamdani: AND = min, implicación = min (recorte),
//     agregación = max, defuzificación = centroide discreto.
//
// Las constantes de parametrización coinciden con las tablas del reporte.
// ============================================================================

/// Función de pertenencia trapezoidal mu(x; a,b,c,d).
/// Un triángulo es el caso particular b == c.
fn trapezoid(x: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    // Tramo ascendente
    let asc = if (b - a).abs() < 1e-12 {
        if x >= a { 1.0 } else { 0.0 }
    } else {
        (x - a) / (b - a)
    };
    // Tramo descendente
    let desc = if (d - c).abs() < 1e-12 {
        if x <= d { 1.0 } else { 0.0 }
    } else {
        (d - x) / (d - c)
    };
    asc.min(1.0).min(desc).max(0.0)
}

/// Triángulo mu(x; a,b,c) como trapecio degenerado.
fn triangle(x: f64, a: f64, b: f64, c: f64) -> f64 {
    trapezoid(x, a, b, b, c)
}

// --- Conjuntos de la entrada wbar (peso promedio normalizado) ---
fn wbar_bajo(x: f64) -> f64 { trapezoid(x, 0.0, 0.0, 0.15, 0.30) }
fn wbar_medio(x: f64) -> f64 { triangle(x, 0.15, 0.30, 0.50) }
fn wbar_alto(x: f64) -> f64 { trapezoid(x, 0.30, 0.50, 1.0, 1.0) }

// --- Conjuntos de la entrada r (rango normalizado) ---
fn r_bajo(x: f64) -> f64 { trapezoid(x, 0.0, 0.0, 0.20, 0.40) }
fn r_medio(x: f64) -> f64 { triangle(x, 0.20, 0.45, 0.70) }
fn r_alto(x: f64) -> f64 { trapezoid(x, 0.50, 0.75, 1.0, 1.0) }

// --- Conjuntos de la salida theta ---
fn theta_bajo(x: f64) -> f64 { triangle(x, 0.0, 0.0, 0.40) }
fn theta_medio(x: f64) -> f64 { triangle(x, 0.30, 0.50, 0.70) }
fn theta_alto(x: f64) -> f64 { triangle(x, 0.60, 1.0, 1.0) }

/// Identificador de los términos de salida.
#[derive(Clone, Copy)]
enum OutTerm { Bajo, Medio, Alto }

impl OutTerm {
    fn eval(self, x: f64) -> f64 {
        match self {
            OutTerm::Bajo => theta_bajo(x),
            OutTerm::Medio => theta_medio(x),
            OutTerm::Alto => theta_alto(x),
        }
    }
}

/// Base de reglas. Cada entrada es (mu_wbar_term, mu_r_term, salida).
/// Coincide con la Tabla de reglas del reporte:
///
///   r \ wbar | Bajo  Medio  Alto
///   ---------+-------------------
///   Bajo     | Alto  Alto   Medio
///   Medio    | Medio Alto   Bajo
///   Alto     | Medio Medio  Bajo
fn rule_base() -> Vec<(fn(f64) -> f64, fn(f64) -> f64, OutTerm)> {
    vec![
        (wbar_bajo,  r_bajo,  OutTerm::Alto),
        (wbar_medio, r_bajo,  OutTerm::Alto),
        (wbar_alto,  r_bajo,  OutTerm::Medio),
        (wbar_bajo,  r_medio, OutTerm::Medio),
        (wbar_medio, r_medio, OutTerm::Alto),
        (wbar_alto,  r_medio, OutTerm::Bajo),
        (wbar_bajo,  r_alto,  OutTerm::Medio),
        (wbar_medio, r_alto,  OutTerm::Medio),
        (wbar_alto,  r_alto,  OutTerm::Bajo),
    ]
}

/// Evalúa el sistema difuso completo y devuelve theta* in [0,1].
/// `samples` es el número de puntos de la malla del centroide (p.ej. 101).
pub fn infer_theta(wbar: f64, r: f64, samples: usize) -> f64 {
    let rules = rule_base();

    // 1) Activación de cada regla (AND = min) y agregación de alturas
    //    por término de salida (un mismo término puede activarse por
    //    varias reglas; se queda con la mayor activación).
    let mut h_bajo = 0.0_f64;
    let mut h_medio = 0.0_f64;
    let mut h_alto = 0.0_f64;

    for (mu_w, mu_r, out) in rules {
        let activation = mu_w(wbar).min(mu_r(r));
        match out {
            OutTerm::Bajo => h_bajo = h_bajo.max(activation),
            OutTerm::Medio => h_medio = h_medio.max(activation),
            OutTerm::Alto => h_alto = h_alto.max(activation),
        }
    }

    // Si ninguna regla se activó (entradas fuera de cobertura), devolver
    // un valor neutro de 0.5 para no romper el algoritmo que consume theta.
    if h_bajo + h_medio + h_alto <= 1e-12 {
        return 0.5;
    }

    // 2) Defuzificación por centroide sobre la malla.
    //    El conjunto agregado en cada punto es:
    //      mu(theta) = max( min(h_bajo,  theta_bajo(theta)),
    //                       min(h_medio, theta_medio(theta)),
    //                       min(h_alto,  theta_alto(theta)) )
    let n = samples.max(2);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for k in 0..n {
        let theta = k as f64 / (n as f64 - 1.0);
        let agg = (h_bajo.min(OutTerm::Bajo.eval(theta)))
            .max(h_medio.min(OutTerm::Medio.eval(theta)))
            .max(h_alto.min(OutTerm::Alto.eval(theta)));
        num += theta * agg;
        den += agg;
    }

    if den.abs() < 1e-12 {
        0.5
    } else {
        num / den
    }
}

/// Calcula (wbar, r) a partir de los pesos y la capacidad.
pub fn instance_features(weights: &[f64], capacity: f64) -> (f64, f64) {
    if weights.is_empty() || capacity <= 0.0 {
        return (0.0, 0.0);
    }
    let n = weights.len() as f64;
    let sum: f64 = weights.iter().sum();
    let wbar = (sum / n) / capacity;

    let wmax = weights.iter().cloned().fold(f64::MIN, f64::max);
    let wmin = weights.iter().cloned().fold(f64::MAX, f64::min);
    let r = (wmax - wmin) / capacity;

    (wbar, r)
}

// --- Mapeos de theta al parámetro de control de cada algoritmo ---
// (coinciden con la sección "Aplicación a algoritmos" del reporte)

/// GRASP: alpha(theta) = (1 - theta) * alpha_max.
/// theta alto => RCL estrecha => construcción más voraz.
pub fn map_alpha(theta: f64, alpha_max: f64) -> f64 {
    ((1.0 - theta) * alpha_max).clamp(0.0, 1.0)
}

/// ACO: beta(theta) = beta_min + theta * (beta_max - beta_min).
pub fn map_beta(theta: f64, beta_min: f64, beta_max: f64) -> f64 {
    beta_min + theta * (beta_max - beta_min)
}

/// GA: factor multiplicativo de intensidad de reconstrucción.
/// nb' = ceil( (1 + theta) * nb ).  Se acota fuera de esta función
/// para no exceder los contenedores incompletos disponibles.
pub fn map_nb_factor(theta: f64) -> f64 {
    1.0 + theta
}

/// Umbral de llenado objetivo para la construcción: theta * C.
/// Usado por HC y SA (construcción inicial) y por la reinserción del GA.
pub fn fill_threshold(theta: f64, capacity: f64) -> f64 {
    theta * capacity
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ejemplo_del_reporte() {
        // wbar=0.40, r=0.30 => theta* ~ 0.52 (verificado con malla fina)
        let theta = infer_theta(0.40, 0.30, 1001);
        assert!((theta - 0.52).abs() < 0.02, "theta = {}", theta);
    }

    #[test]
    fn theta_en_rango() {
        for &w in &[0.0, 0.1, 0.3, 0.5, 0.9] {
            for &r in &[0.0, 0.2, 0.5, 0.9] {
                let t = infer_theta(w, r, 101);
                assert!((0.0..=1.0).contains(&t), "theta fuera de rango: {}", t);
            }
        }
    }
}
