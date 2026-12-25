use super::harness::{
    CH,
    CW,
    HEIGHT,
    Rng,
    WIDTH,
    ar1_2d_field,
    build_clean_text_overlay_clip,
    cel_plate,
    flat_plate,
    held_sequence,
    high_texture_grad_rms,
    median,
    plane_mse_rect,
    quantize_planes,
    rel_err,
    richtex_chroma_plate,
    richtex_plate,
    run_scene,
    run_scene_with_outputs,
};

fn parallax_plate(frame: usize) -> Vec<f64> {
    let f = frame as f64;
    let bg = richtex_plate(2.0 * f, -f);
    let fg_cx = 120.0 + 4.0 * f;
    let fg_cy = 128.0;
    let mut out = bg;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let dx = x as f64 - fg_cx;
            let dy = y as f64 - fg_cy;
            if dx.abs() < 48.0 && dy.abs() < 42.0 {
                out[y * WIDTH + x] = 178.0;
            }
        }
    }
    out
}

#[test]
fn integer_and_subpixel_pan_parallax_and_held_anime_track_sigma() {
    let base_c = flat_plate(CW, CH, 128.0);
    let sigma = 10.0;

    // 1. Integer pan [4, -2] and [12, -5]
    for (idx, &(vx, vy)) in [(4.0, -2.0), (12.0, -5.0)].iter().enumerate() {
        let mut rng = Rng::new(700 + idx as u64);
        let clip: Vec<_> = (0..28)
            .map(|f| {
                let plate = richtex_plate(vx * f as f64, vy * f as f64);
                let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
                let y: Vec<f64> = plate.iter().zip(&g).map(|(&b, &n)| b + sigma * n).collect();
                quantize_planes(&y, &base_c, &base_c, false)
            })
            .collect();
        let res = run_scene(&clip, false);
        let est = res.settled_luma_sigma(6);
        assert!(
            rel_err(est, sigma).abs() <= 0.06,
            "integer pan ({vx},{vy}): est={est:.3} truth={sigma}"
        );
    }

    // 2. Sub-pixel pan [1.5, 0.5] on rich texture and cel
    for (name, is_cel, seed) in [("subpix_tex", false, 710_u64), ("subpix_cel", true, 711_u64)] {
        let mut rng = Rng::new(seed);
        let clip: Vec<_> = (0..28)
            .map(|f| {
                let plate = if is_cel {
                    cel_plate(1.5 * f as f64, 0.5 * f as f64)
                } else {
                    richtex_plate(1.5 * f as f64, 0.5 * f as f64)
                };
                let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
                let y: Vec<f64> = plate.iter().zip(&g).map(|(&b, &n)| b + sigma * n).collect();
                quantize_planes(&y, &base_c, &base_c, false)
            })
            .collect();
        let res = run_scene(&clip, false);
        let est = res.settled_luma_sigma(6);
        assert!(
            rel_err(est, sigma).abs() <= 0.06,
            "{name}: est={est:.3} truth={sigma}"
        );
    }

    // 3. 2-layer parallax + occlusion
    let mut rng_par = Rng::new(712);
    let par_clip: Vec<_> = (0..28)
        .map(|f| {
            let plate = parallax_plate(f);
            let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng_par);
            let y: Vec<f64> = plate.iter().zip(&g).map(|(&b, &n)| b + sigma * n).collect();
            quantize_planes(&y, &base_c, &base_c, false)
        })
        .collect();
    let par_res = run_scene(&par_clip, false);
    assert!(
        rel_err(par_res.settled_luma_sigma(6), sigma).abs() <= 0.06,
        "parallax est={:.3} truth={sigma}",
        par_res.settled_luma_sigma(6)
    );

    // 4. Held anime on 2s (cel steps every 2 frames) with fresh grain and held grain
    let mut rng_a1 = Rng::new(713);
    let anime_fresh: Vec<_> = (0..32)
        .map(|f| {
            let step = (f / 2) as f64;
            let plate = cel_plate(3.0 * step, -step);
            let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng_a1);
            let y: Vec<f64> = plate.iter().zip(&g).map(|(&b, &n)| b + sigma * n).collect();
            quantize_planes(&y, &base_c, &base_c, false)
        })
        .collect();
    let af_res = run_scene(&anime_fresh, false);
    assert!(
        rel_err(af_res.settled_luma_sigma(6), sigma).abs() <= 0.06,
        "anime_fresh est={:.3}",
        af_res.settled_luma_sigma(6)
    );
    assert!(af_res.settled_persistence(4, 0) < 0.08);

    let mut rng_a2 = Rng::new(714);
    let held_g = held_sequence(32, WIDTH, HEIGHT, 0.0, 2, &mut rng_a2);
    let anime_held: Vec<_> = (0..32)
        .map(|f| {
            let step = (f / 2) as f64;
            let plate = cel_plate(3.0 * step, -step);
            let y: Vec<f64> = plate
                .iter()
                .zip(&held_g[f])
                .map(|(&b, &n)| b + sigma * n)
                .collect();
            quantize_planes(&y, &base_c, &base_c, false)
        })
        .collect();
    let ah_res = run_scene(&anime_held, false);
    assert!(
        rel_err(ah_res.settled_luma_sigma(6), sigma).abs() <= 0.06,
        "anime_held est={:.3}",
        ah_res.settled_luma_sigma(6)
    );
    assert!((0.35..=0.65).contains(&ah_res.settled_persistence(4, 0)));
}

fn chaotic_frame(rng: &mut Rng) -> Vec<f64> {
    let ox = rng.uniform() * 190.0;
    let oy = rng.uniform() * 130.0;
    richtex_plate(ox, oy)
}

#[test]
fn anti_explosion_chaotic_motion_breakdown_stays_bounded() {
    let mut rng = Rng::new(801);
    let base_c = flat_plate(CW, CH, 128.0);
    let sigma = 3.0;
    let clip: Vec<_> = (0..28)
        .map(|_| {
            let plate = chaotic_frame(&mut rng);
            let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
            let y: Vec<f64> = plate.iter().zip(&g).map(|(&b, &n)| b + sigma * n).collect();
            quantize_planes(&y, &base_c, &base_c, false)
        })
        .collect();

    let res = run_scene(&clip, false);
    let max_est = res
        .rows
        .iter()
        .map(|r| r.strength.unwrap_or(0.0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_est <= 4.5,
        "chaotic breakdown exploded: max_est={max_est:.3} > 4.5"
    );
}

#[test]
fn anti_explosion_sudden_calm_to_chaotic_jump_clamps_to_baseline() {
    let mut rng = Rng::new(802);
    let base_c = flat_plate(CW, CH, 128.0);
    let calm_plate = cel_plate(0.0, 0.0);
    let sigma = 3.0;
    let calm_frames = 16;
    let jump_frames = 8;

    let mut clip = Vec::with_capacity(calm_frames + jump_frames);
    for frame in 0..(calm_frames + jump_frames) {
        let plate = if frame < calm_frames {
            calm_plate.clone()
        } else {
            chaotic_frame(&mut rng)
        };
        let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
        let y: Vec<f64> = plate.iter().zip(&g).map(|(&b, &n)| b + sigma * n).collect();
        clip.push(quantize_planes(&y, &base_c, &base_c, false));
    }

    let res = run_scene(&clip, false);
    let baseline = median(
        &res.rows[4..calm_frames]
            .iter()
            .map(|r| r.strength.unwrap_or(0.0))
            .collect::<Vec<_>>(),
    );
    let max_jump = res.rows[calm_frames..]
        .iter()
        .map(|r| r.strength.unwrap_or(0.0))
        .fold(0.0_f64, f64::max);

    assert!(
        max_jump <= 1.45 * baseline.max(sigma),
        "sudden jump exploded: max_jump={max_jump:.3}, baseline={baseline:.3}"
    );
}

#[test]
fn anti_explosion_high_sat_hue_clean_and_low_grain_stay_bounded() {
    let base_y = flat_plate(WIDTH, HEIGHT, 128.0);
    let mut u_plate = vec![128.0_f64; CW * CH];
    let mut v_plate = vec![128.0_f64; CW * CH];
    for y in 0..CH {
        for x in 0..CW {
            let (u, v) = match (x < CW / 2, y < CH / 2) {
                (true, true) => (54.0, 204.0),
                (false, true) => (204.0, 54.0),
                (true, false) => (64.0, 64.0),
                (false, false) => (196.0, 196.0),
            };
            u_plate[y * CW + x] = u;
            v_plate[y * CW + x] = v;
        }
    }

    // Clean (sigma = 0) -> <= 0.3c
    let clean_clip = vec![quantize_planes(&base_y, &u_plate, &v_plate, false); 24];
    let clean_res = run_scene(&clean_clip, false);
    let clean_max = clean_res
        .rows
        .iter()
        .map(|r| r.strength.unwrap_or(0.0))
        .fold(0.0_f64, f64::max);
    assert!(clean_max <= 0.3, "high-sat clean={clean_max:.3} > 0.3");

    // Low grain (sigma = 4c) -> max_pred <= 5.6c
    let mut rng = Rng::new(803);
    let noisy_clip: Vec<_> = (0..28)
        .map(|_| {
            let gy = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
            let y: Vec<f64> = base_y.iter().zip(&gy).map(|(&b, &n)| b + 4.0 * n).collect();
            quantize_planes(&y, &u_plate, &v_plate, false)
        })
        .collect();
    let noisy_res = run_scene(&noisy_clip, false);
    let noisy_max = noisy_res
        .rows
        .iter()
        .map(|r| r.strength.unwrap_or(0.0))
        .fold(0.0_f64, f64::max);
    assert!(noisy_max <= 5.6, "high-sat low-grain={noisy_max:.3} > 5.6");
}

#[test]
fn anti_explosion_clean_moving_fine_richtex_stays_near_zero() {
    let base_c = flat_plate(CW, CH, 128.0);
    let clip: Vec<_> = (0..28)
        .map(|f| {
            let plate = richtex_plate(3.0 * f as f64, -(f as f64));
            quantize_planes(&plate, &base_c, &base_c, false)
        })
        .collect();
    let res = run_scene(&clip, false);
    let est = res.settled_luma_sigma(6);
    assert!(est <= 0.4, "clean moving richtex est={est:.3} > 0.4");
}

#[test]
fn burned_in_clean_text_overlay_preserves_sigma_curve_and_stability() {
    let total_frames = 40usize;
    let (clip, clean_y_frames) = build_clean_text_overlay_clip(total_frames, 16, 804);
    let (res, outputs) = run_scene_with_outputs(&clip, false);
    assert_eq!(outputs.len(), total_frames, "captured all denoised frames");

    let pre_sigmas: Vec<f64> = (2..=7).map(|f| res.rows[f].strength.unwrap_or(0.0)).collect();
    let post_sigmas: Vec<f64> = (24..=37).map(|f| res.rows[f].strength.unwrap_or(0.0)).collect();
    let pre_sigma = median(&pre_sigmas);
    let post_sigma = median(&post_sigmas);
    assert!(
        post_sigma >= 4.0 && (post_sigma - pre_sigma).abs() / pre_sigma <= 0.15,
        "overlay collapsed sigma: pre={pre_sigma:.3}, post={post_sigma:.3}"
    );

    let knot0 = median(&(24..=37).map(|f| res.luma_curves[f][0]).collect::<Vec<_>>());
    let knot2 = median(&(24..=37).map(|f| res.luma_curves[f][2]).collect::<Vec<_>>());
    let knot4 = median(&(24..=37).map(|f| res.luma_curves[f][4]).collect::<Vec<_>>());
    assert!(
        (knot2 - 7.5).abs() / 7.5 <= 0.20,
        "midtone knot2={knot2:.3} drifted outside +/-20% of 7.5 (knot0={knot0:.3}, knot4={knot4:.3})"
    );
    assert!(
        knot2 >= 1.2 * knot0 && knot2 >= 1.2 * knot4,
        "luma curve collapsed flat: knot0={knot0:.3}, knot2={knot2:.3}, knot4={knot4:.3}"
    );

    let pre_sky_out: f64 = (2..=7)
        .map(|f| plane_mse_rect(&outputs[f].y, &clean_y_frames[f], WIDTH, 16, 368, 8, 64))
        .sum::<f64>()
        / 6.0;
    let post_sky_in: f64 = (24..=37)
        .map(|f| plane_mse_rect(&clip[f].y, &clean_y_frames[f], WIDTH, 16, 368, 8, 64))
        .sum::<f64>()
        / 14.0;
    let post_sky_out: f64 = (24..=37)
        .map(|f| plane_mse_rect(&outputs[f].y, &clean_y_frames[f], WIDTH, 16, 368, 8, 64))
        .sum::<f64>()
        / 14.0;
    assert!(
        post_sky_out <= 0.35 * post_sky_in,
        "blue-sky denoising backed off: out_mse={post_sky_out:.3}, in_mse={post_sky_in:.3}"
    );
    assert!(
        post_sky_out <= 1.5 * pre_sky_out,
        "blue-sky denoising degraded after overlay: post={post_sky_out:.3}, pre={pre_sky_out:.3}"
    );

    let mut max_rel_jump = 0.0_f64;
    for pair in post_sigmas.windows(2) {
        let jump = (pair[1] - pair[0]).abs() / pair[0].max(1.0e-6);
        max_rel_jump = max_rel_jump.max(jump);
    }
    let min_post = post_sigmas.iter().copied().fold(f64::INFINITY, f64::min);
    let max_post = post_sigmas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let spread = (max_post - min_post) / post_sigma.max(1.0e-6);
    assert!(
        max_rel_jump <= 0.08,
        "frame-to-frame pulsing too high: max_rel_jump={max_rel_jump:.3}, sigmas={post_sigmas:?}"
    );
    assert!(
        spread <= 0.12,
        "peak-to-trough spread too high: spread={spread:.3}, sigmas={post_sigmas:?}"
    );
}

#[test]
fn chroma_and_luma_motion_breakdown_preserves_sigma_and_texture() {
    let total_frames = 28usize;
    let mut rng = Rng::new(805);
    let y_sigma = 3.0_f64;
    let cb_sigma = 2.5_f64;
    let cr_sigma = 2.5_f64;

    let mut clip = Vec::with_capacity(total_frames);
    let mut clean_y_frames = Vec::with_capacity(total_frames);
    let mut clean_u_frames = Vec::with_capacity(total_frames);
    let mut clean_v_frames = Vec::with_capacity(total_frames);

    for _ in 0..total_frames {
        let ox = rng.uniform() * 190.0;
        let oy = rng.uniform() * 130.0;
        let clean_y = richtex_plate(ox, oy);
        let clean_u = richtex_chroma_plate(ox * 0.5, oy * 0.5, 0.0);
        let clean_v = richtex_chroma_plate(ox * 0.5, oy * 0.5, 1.7);

        let grain_y = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
        let grain_u = ar1_2d_field(CW, CH, 0.0, &mut rng);
        let grain_v = ar1_2d_field(CW, CH, 0.0, &mut rng);

        let noisy_y: Vec<f64> = clean_y
            .iter()
            .zip(&grain_y)
            .map(|(&base, &noise)| base + y_sigma * noise)
            .collect();
        let noisy_u: Vec<f64> = clean_u
            .iter()
            .zip(&grain_u)
            .map(|(&base, &noise)| base + cb_sigma * noise)
            .collect();
        let noisy_v: Vec<f64> = clean_v
            .iter()
            .zip(&grain_v)
            .map(|(&base, &noise)| base + cr_sigma * noise)
            .collect();

        clip.push(quantize_planes(&noisy_y, &noisy_u, &noisy_v, false));
        clean_y_frames.push(clean_y);
        clean_u_frames.push(clean_u);
        clean_v_frames.push(clean_v);
    }

    let (res, outputs) = run_scene_with_outputs(&clip, false);
    assert_eq!(outputs.len(), total_frames, "captured all denoised frames");

    let max_y = res
        .rows
        .iter()
        .map(|row| row.strength.unwrap_or(0.0))
        .fold(0.0_f64, f64::max);
    let max_cb = res
        .rows
        .iter()
        .map(|row| row.strength_cb.unwrap_or(0.0))
        .fold(0.0_f64, f64::max);
    let max_cr = res
        .rows
        .iter()
        .map(|row| row.strength_cr.unwrap_or(0.0))
        .fold(0.0_f64, f64::max);
    assert!(max_y <= 5.0, "luma sigma exploded: max_y={max_y:.3} > 5.0");
    assert!(max_cb <= 4.5, "Cb sigma exploded: max_cb={max_cb:.3} > 4.5");
    assert!(max_cr <= 4.5, "Cr sigma exploded: max_cr={max_cr:.3} > 4.5");

    let settled_y = res.settled_luma_sigma(4);
    let settled_cb = res.settled_cb_sigma(4);
    let settled_cr = res.settled_cr_sigma(4);
    assert!(settled_y >= 1.8, "luma sigma collapsed: {settled_y:.3} < 1.8");
    assert!(settled_cb >= 1.4, "Cb sigma collapsed: {settled_cb:.3} < 1.4");
    assert!(settled_cr >= 1.4, "Cr sigma collapsed: {settled_cr:.3} < 1.4");

    let mut in_mse = [0.0_f64; 3];
    let mut out_mse = [0.0_f64; 3];
    let mut grad_ratio_sum = [0.0_f64; 3];
    let steady_frames = 4..24;
    let steady_count = steady_frames.len() as f64;

    for frame in steady_frames {
        in_mse[0] += plane_mse_rect(
            &clip[frame].y,
            &clean_y_frames[frame],
            WIDTH,
            4,
            WIDTH - 4,
            4,
            HEIGHT - 4,
        );
        out_mse[0] += plane_mse_rect(
            &outputs[frame].y,
            &clean_y_frames[frame],
            WIDTH,
            4,
            WIDTH - 4,
            4,
            HEIGHT - 4,
        );
        in_mse[1] += plane_mse_rect(&clip[frame].u, &clean_u_frames[frame], CW, 4, CW - 4, 4, CH - 4);
        out_mse[1] += plane_mse_rect(
            &outputs[frame].u,
            &clean_u_frames[frame],
            CW,
            4,
            CW - 4,
            4,
            CH - 4,
        );
        in_mse[2] += plane_mse_rect(&clip[frame].v, &clean_v_frames[frame], CW, 4, CW - 4, 4, CH - 4);
        out_mse[2] += plane_mse_rect(
            &outputs[frame].v,
            &clean_v_frames[frame],
            CW,
            4,
            CW - 4,
            4,
            CH - 4,
        );

        let (out_gy, ref_gy) =
            high_texture_grad_rms(&outputs[frame].y, &clean_y_frames[frame], WIDTH, HEIGHT, 4, 6.0);
        let (out_gu, ref_gu) =
            high_texture_grad_rms(&outputs[frame].u, &clean_u_frames[frame], CW, CH, 4, 8.0);
        let (out_gv, ref_gv) =
            high_texture_grad_rms(&outputs[frame].v, &clean_v_frames[frame], CW, CH, 4, 8.0);
        grad_ratio_sum[0] += out_gy / ref_gy;
        grad_ratio_sum[1] += out_gu / ref_gu;
        grad_ratio_sum[2] += out_gv / ref_gv;
    }

    for (idx, plane_name) in ["Y", "Cb", "Cr"].iter().enumerate() {
        let in_avg = in_mse[idx] / steady_count;
        let out_avg = out_mse[idx] / steady_count;
        assert!(
            out_avg <= 1.25 * in_avg,
            "{plane_name} MSE degraded under chaotic motion: out={out_avg:.3}, in={in_avg:.3}"
        );

        let grad_ratio = grad_ratio_sum[idx] / steady_count;
        assert!(
            (0.72..=1.25).contains(&grad_ratio),
            "{plane_name} high-texture gradient RMS ratio {grad_ratio:.3} outside 0.72..=1.25"
        );
    }
}
