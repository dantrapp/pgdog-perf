use std::time::Instant;

use pgdog_vector::{Centroids, Vector};

#[test]
#[ignore]
fn bench_centroids_shard_1536d() {
    const NUM_CENTROIDS: usize = 256;
    const DIM: usize = 1536;
    const SHARDS: usize = 8;
    const PROBES: usize = 4;
    const QUERIES: usize = 500;

    let centroids_vec: Vec<Vector> = (0..NUM_CENTROIDS)
        .map(|c| {
            let vals: Vec<f32> = (0..DIM)
                .map(|d| (((c * 31 + d * 17) % 1000) as f32) * 0.001 - 0.5)
                .collect();
            Vector::from(vals)
        })
        .collect();
    let queries: Vec<Vector> = (0..QUERIES)
        .map(|q| {
            let vals: Vec<f32> = (0..DIM)
                .map(|d| (((q * 73 + d * 13 + 7) % 1000) as f32) * 0.001 - 0.5)
                .collect();
            Vector::from(vals)
        })
        .collect();
    let centroids = Centroids::from(&centroids_vec);

    let mut best_ms = f64::MAX;
    let mut checksum = 0usize;
    for _ in 0..5 {
        let t = Instant::now();
        let mut acc = 0usize;
        for q in &queries {
            let shards = centroids.shard(q, SHARDS, PROBES);
            for (k, s) in shards.iter().enumerate() {
                acc = acc.wrapping_add((*s + 1) * (k + 1));
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        checksum = acc;
        if ms < best_ms {
            best_ms = ms;
        }
    }

    eprintln!(
        "BENCH pgdog_vector::Centroids::shard (256x1536d, 500 queries, probes=4): best={:.2}ms (checksum={})",
        best_ms, checksum
    );
}
