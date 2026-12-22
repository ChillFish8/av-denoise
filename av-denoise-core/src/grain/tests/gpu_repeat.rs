use crate::grain::consts::AR_COEFFS;
use crate::grain::gpu_repeat::GpuSeedScorer;
use crate::grain::repeat::{CpuSeedScorer, SeedScorer};
use crate::grain::seeds::FGSE_SEEDS;
use crate::testing::test_gpu_client;

const SAMPLE_AR: [i32; AR_COEFFS] = [
    2, -7, 2, 15, 11, -4, 2, -10, 14, -5, -4, -12, 14, -6, 3, -2, 2, 81, 35, 5, 8, 6, -13, 88,
];

#[test]
fn gpu_seed_scorer_matches_cpu_seed_scorer_within_tolerance() {
    let client = test_gpu_client();
    let mut gpu = GpuSeedScorer::new(client).expect("GpuSeedScorer initializes");
    let mut cpu = CpuSeedScorer;
    let seeds = &FGSE_SEEDS[..32];

    for grain_scale_shift in [0u32, 1u32] {
        let gpu_scores = gpu
            .score_seeds(&SAMPLE_AR, 8, grain_scale_shift, seeds)
            .expect("GPU scoring succeeds");
        let cpu_scores = cpu
            .score_seeds(&SAMPLE_AR, 8, grain_scale_shift, seeds)
            .expect("CPU scoring succeeds");

        assert_eq!(gpu_scores.len(), cpu_scores.len());
        for (g, c) in gpu_scores.iter().zip(&cpu_scores) {
            assert_eq!(g.seed, c.seed);
            assert!(
                (g.tiling_score - c.tiling_score).abs() < 1e-3,
                "shift {grain_scale_shift} seed {} tiling GPU={} CPU={}",
                g.seed,
                g.tiling_score,
                c.tiling_score
            );
            assert!(
                (g.axis_streak_score - c.axis_streak_score).abs() < 1e-3,
                "shift {grain_scale_shift} seed {} streak GPU={} CPU={}",
                g.seed,
                g.axis_streak_score,
                c.axis_streak_score
            );
            assert!(
                (g.block_grid_score - c.block_grid_score).abs() < 1e-3,
                "shift {grain_scale_shift} seed {} grid GPU={} CPU={}",
                g.seed,
                g.block_grid_score,
                c.block_grid_score
            );
            assert!(
                (g.score - c.score).abs() < 1e-3,
                "shift {grain_scale_shift} seed {} composite GPU={} CPU={}",
                g.seed,
                g.score,
                c.score
            );
            assert_eq!(
                g.passed, c.passed,
                "shift {grain_scale_shift} seed {} pass mismatch",
                g.seed
            );
        }

        let mut gpu_rank: Vec<u16> = gpu_scores.iter().map(|s| s.seed).collect();
        let mut cpu_rank: Vec<u16> = cpu_scores.iter().map(|s| s.seed).collect();
        gpu_rank.sort_by(|a, b| {
            let sa = gpu_scores.iter().find(|s| s.seed == *a).unwrap().score;
            let sb = gpu_scores.iter().find(|s| s.seed == *b).unwrap().score;
            sa.total_cmp(&sb)
        });
        cpu_rank.sort_by(|a, b| {
            let sa = cpu_scores.iter().find(|s| s.seed == *a).unwrap().score;
            let sb = cpu_scores.iter().find(|s| s.seed == *b).unwrap().score;
            sa.total_cmp(&sb)
        });
        assert_eq!(
            gpu_rank, cpu_rank,
            "shift {grain_scale_shift} GPU and CPU seed rankings must match"
        );
    }
}
