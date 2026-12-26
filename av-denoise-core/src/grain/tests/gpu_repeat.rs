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
    // Exercise all 135 FGSE_SEEDS (8 full batches of 16 + 1 partial tail batch of 7).
    let seeds = &FGSE_SEEDS;

    for grain_scale_shift in [0u32, 1u32] {
        let gpu_scores = gpu
            .score_seeds(&SAMPLE_AR, 8, grain_scale_shift, seeds)
            .expect("GPU scoring succeeds");
        let cpu_scores = cpu
            .score_seeds(&SAMPLE_AR, 8, grain_scale_shift, seeds)
            .expect("CPU scoring succeeds");

        assert_eq!(gpu_scores.len(), FGSE_SEEDS.len());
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
                (g.marginal_banding_score - c.marginal_banding_score).abs() < 1e-9,
                "shift {grain_scale_shift} seed {} marginal_banding GPU={} CPU={}",
                g.seed,
                g.marginal_banding_score,
                c.marginal_banding_score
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

        // Verify top-1 seed matches and no pair separated by >= 1e-4 swaps order between f32 and f64.
        let mut gpu_idx: Vec<usize> = (0..seeds.len()).collect();
        let mut cpu_idx: Vec<usize> = (0..seeds.len()).collect();
        gpu_idx.sort_by(|&a, &b| gpu_scores[a].score.total_cmp(&gpu_scores[b].score));
        cpu_idx.sort_by(|&a, &b| cpu_scores[a].score.total_cmp(&cpu_scores[b].score));
        assert_eq!(
            gpu_scores[gpu_idx[0]].seed, cpu_scores[cpu_idx[0]].seed,
            "shift {grain_scale_shift} top-1 seed mismatch"
        );
        for i in 0..seeds.len() {
            for j in i + 1..seeds.len() {
                let cpu_diff = cpu_scores[j].score - cpu_scores[i].score;
                if cpu_diff.abs() >= 1e-4 {
                    let gpu_diff = gpu_scores[j].score - gpu_scores[i].score;
                    assert_eq!(
                        cpu_diff > 0.0,
                        gpu_diff > 0.0,
                        "shift {grain_scale_shift} rank inversion between seeds {} and {}: cpu_diff={cpu_diff}, gpu_diff={gpu_diff}",
                        seeds[i],
                        seeds[j]
                    );
                }
            }
        }
    }
}
