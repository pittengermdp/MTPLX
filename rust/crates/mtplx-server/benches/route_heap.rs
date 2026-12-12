//! Heap allocations per streamed token, per route (plan §7, phase 6), with
//! dhat counting every allocation in the process: the server's, the fake
//! backend's (one `Vec` push a token, amortized) and none of the client's
//! (it reads into a preallocated buffer). Each route streams 1 and then 257
//! tokens; the difference over 256 is the cost of one token.
//!
//! ```text
//! cargo bench -p mtplx-server --bench route_heap
//! ```

#[path = "support/mod.rs"]
mod support;

#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

/// Allocations and bytes for one request.
fn measure(
    server: &support::Server,
    (route, path): (&str, &str),
    n: usize,
    buffer: &mut Vec<u8>,
) -> (u64, u64) {
    let body = support::body(route, n);
    let before = dhat::HeapStats::get();
    let answer = server.post(path, &body, buffer);
    // The server's stream task may still be dropping its state.
    std::thread::sleep(std::time::Duration::from_millis(20));
    let after = dhat::HeapStats::get();
    assert!(answer.bytes > 0 && answer.total >= answer.first_token);
    (
        after.total_blocks - before.total_blocks,
        after.total_bytes - before.total_bytes,
    )
}

/// `(many - one) / 256`, the cost of one of 256 more tokens.
fn per_token_of(many: u64, one: u64) -> f64 {
    f64::from(u32::try_from(many.saturating_sub(one)).unwrap_or(u32::MAX)) / 256.0
}

fn main() {
    let _profiler = dhat::Profiler::builder().testing().build();
    let Some(server) = support::start() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let mut buffer = Vec::with_capacity(4 << 20);
    println!("route         allocs/request(1)  allocs/token  bytes/token");
    for (route, path) in support::ROUTES {
        // Warm: the first request fills caches (the template, the lazily
        // built tables) that later ones reuse.
        for _ in 0..3 {
            measure(&server, (route, path), 1, &mut buffer);
        }
        let runs = 5;
        let mut per_token = Vec::new();
        let mut bytes_per_token = Vec::new();
        let mut one = Vec::new();
        for _ in 0..runs {
            let (blocks_1, bytes_1) = measure(&server, (route, path), 1, &mut buffer);
            let (blocks_n, bytes_n) = measure(&server, (route, path), 257, &mut buffer);
            one.push(blocks_1);
            per_token.push(per_token_of(blocks_n, blocks_1));
            bytes_per_token.push(per_token_of(bytes_n, bytes_1));
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        one.sort_unstable();
        println!(
            "{route:<13} {:>17}  {:>12.1}  {:>11.0}",
            one[runs / 2],
            median(&mut per_token),
            median(&mut bytes_per_token)
        );
    }
}
