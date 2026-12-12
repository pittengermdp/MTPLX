//! Per-route streaming cost without a model (plan §7, phase 6): for each
//! streaming route, the time to the first frame carrying a token, and the
//! whole stream for 1 and for 256 tokens; `(total/256 - total/1) / 255` is
//! the route's cost per streamed token. The backend is the fake, so the
//! numbers are the server's own: HTTP, the prompt's encoding, the relay,
//! detokenizing and the SSE frames.
//!
//! ```text
//! cargo bench -p mtplx-server --bench routes
//! ```

#[path = "support/mod.rs"]
mod support;

use std::time::Duration;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

fn routes(c: &mut Criterion) {
    let Some(server) = support::start() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let mut buffer = Vec::with_capacity(4 << 20);
    for (route, path) in support::ROUTES {
        let bytes = server
            .post(path, &support::body(route, 256), &mut buffer)
            .bytes;
        eprintln!("{route}: {bytes} bytes for 256 tokens");
    }
    let mut group = c.benchmark_group("first_token");
    for (route, path) in support::ROUTES {
        let body = support::body(route, 1);
        group.bench_function(BenchmarkId::from_parameter(route), |b| {
            b.iter_custom(|iters| {
                (0..iters)
                    .map(|_| server.post(path, &body, &mut buffer).first_token)
                    .sum::<Duration>()
            });
        });
    }
    group.finish();
    for n in [1, 256] {
        let mut group = c.benchmark_group(format!("total/{n}"));
        for (route, path) in support::ROUTES {
            let body = support::body(route, n);
            group.bench_function(BenchmarkId::from_parameter(route), |b| {
                b.iter_custom(|iters| {
                    (0..iters)
                        .map(|_| server.post(path, &body, &mut buffer).total)
                        .sum::<Duration>()
                });
            });
        }
        group.finish();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(30)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    targets = routes
}
criterion_main!(benches);
