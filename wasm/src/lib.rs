// AIGRIM WASM training core ◆ deterministic MLP training
fn rng(seed: &mut u32) -> f64 {
    let mut s = *seed;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    *seed = s;
    s as f64 / 4294967296.0
}
pub fn train_moons(hidden: usize, samples: usize, epochs: usize, seed: u32) -> (f64, f64) {
    let mut s = if seed == 0 { 1 } else { seed };
    // moons dataset, same generator shape as JS tool
    let mut x = vec![0f64; samples * 2];
    let mut y = vec![0f64; samples];
    for i in 0..samples {
        let t = rng(&mut s) * std::f64::consts::PI;
        let c = i % 2;
        let (px, py) = if c == 1 {
            (1.0 - t.cos() + (rng(&mut s) - 0.5) * 0.15, 0.5 - t.sin() + (rng(&mut s) - 0.5) * 0.15)
        } else {
            (t.cos() + (rng(&mut s) - 0.5) * 0.15, t.sin() + (rng(&mut s) - 0.5) * 0.15)
        };
        x[i * 2] = px; x[i * 2 + 1] = py; y[i] = c as f64;
    }
    let mut w1 = vec![0f64; hidden * 2];
    for v in w1.iter_mut() { *v = (rng(&mut s) - 0.5) * 2.0; }
    let mut b1 = vec![0f64; hidden];
    let mut w2: Vec<f64> = (0..hidden).map(|_| (rng(&mut s) - 0.5) * 2.0).collect();
    let mut b2 = 0f64;
    let lr = 0.5;
    let mut h = vec![0f64; hidden];
    let mut loss = 0f64;
    for _ in 0..epochs {
        loss = 0.0;
        for n in 0..samples {
            let (x0, x1) = (x[n * 2], x[n * 2 + 1]);
            for i in 0..hidden { h[i] = (w1[i * 2] * x0 + w1[i * 2 + 1] * x1 + b1[i]).tanh(); }
            let mut o = b2;
            for i in 0..hidden { o += w2[i] * h[i]; }
            let p = 1.0 / (1.0 + (-o).exp());
            let d = p - y[n];
            loss += -(y[n] * (p + 1e-9).ln() + (1.0 - y[n]) * (1.0 - p + 1e-9).ln());
            for i in 0..hidden {
                let dh = d * w2[i] * (1.0 - h[i] * h[i]);
                w1[i * 2] -= lr * dh * x0;
                w1[i * 2 + 1] -= lr * dh * x1;
                b1[i] -= lr * dh;
                w2[i] -= lr * d * h[i];
            }
            b2 -= lr * d;
        }
    }
    let mut correct = 0;
    for n in 0..samples {
        let (x0, x1) = (x[n * 2], x[n * 2 + 1]);
        let mut o = b2;
        for i in 0..hidden { o += w2[i] * (w1[i * 2] * x0 + w1[i * 2 + 1] * x1 + b1[i]).tanh(); }
        let p = 1.0 / (1.0 + (-o).exp());
        if (p > 0.5) as i32 == y[n] as i32 { correct += 1; }
    }
    (loss / samples as f64, correct as f64 / samples as f64)
}
static mut RESULT: [f64; 2] = [0.0, 0.0];
#[no_mangle]
pub extern "C" fn train(hidden: usize, samples: usize, epochs: usize, seed: u32) -> *const f64 {
    let (loss, acc) = train_moons(hidden, samples, epochs, seed);
    unsafe { RESULT = [loss, acc]; RESULT.as_ptr() }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn moons_learns() {
        let (loss, acc) = train_moons(16, 200, 300, 42);
        assert!(acc > 0.9, "acc {acc} loss {loss}");
    }
}
