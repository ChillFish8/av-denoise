use std::collections::{BTreeSet, HashSet};

use av_gpu_client::tune::LaunchShape;

use crate::collab::constants::{
    ACCUM_SCALE,
    Centre,
    CollabVariant,
    SLIDING_BOX_SUB_FLOATS,
    SLIDING_BOX_TILE_PIXELS,
    STRIP_SHARED_QUAD_FLOATS,
    TRANSPOSE_STRIDE9_PINGPONG_FLOATS,
    Walk,
    dct_noise_profile,
    kaiser_window,
    weight_scale,
};
use crate::collab::entries::{
    CollabEntryKey,
    CollabKind,
    RadiusBucket,
    SearchType,
    collab_entry_shared_bytes,
};
use crate::collab::geometry::{ref_count, refs_along};
use crate::collab::grid_frames;
use crate::gpu::{GpuClient, WORD_BYTES, shader_index};
use crate::nl4d::nl4d_pool_ratio;
use crate::noise::{DerivedValues, GRAIN_AUTOCOV_WORDS, GRAIN_LAGS};
use crate::options::ChannelMode;
use crate::testing::test_gpu_client;
use crate::tune::sites::{
    CollabFilterSite,
    CollabInputs,
    CollabOutputs,
    CollabSearchSite,
    CollabShape,
    CollabSite,
    CollabValues,
    FilterCandidate,
    SearchOutputs,
    SearchVariant,
    tile_height,
    tile_width,
};
use crate::tune::tests::fixtures::hashed_ring;
use crate::tune::tests::probe::small_device_limits;
use crate::tune::{
    DecideLimits,
    DeviceClass,
    DeviceLimits,
    FidelityClass,
    Legality,
    PipelineProfile,
    SearchMode,
    SiteCandidate,
    VariantSite,
    choose,
    legal_candidates,
    priority_for,
    tune_site,
};

#[test]
fn collab_variant_names_round_trip_and_are_unique() {
    let mut seen = HashSet::new();

    for &variant in CollabVariant::ALL {
        let name = variant.name();
        let parsed = CollabVariant::from_name(name);
        assert_eq!(parsed, Some(variant), "{name}");
        assert!(seen.insert(name), "{name} names two variants");
    }

    assert_eq!(CollabVariant::baseline(), CollabVariant::BASELINE);
    assert_eq!(CollabVariant::ALL[0], CollabVariant::BASELINE);
    assert_eq!(CollabVariant::BASELINE.name(), "groups8_clipped");
}

#[test]
fn the_listed_variants_cross_every_dimension() {
    assert_eq!(CollabVariant::ALL.len(), 30);

    for groups in [8u32, 4, 16] {
        for walk in [Walk::Clipped, Walk::Uniform] {
            for centre in [Centre::Global, Centre::Tiled, Centre::Sliding] {
                for batched in [false, true] {
                    let variant = CollabVariant {
                        groups,
                        walk,
                        centre,
                        batched,
                    };
                    let listed = CollabVariant::ALL.contains(&variant);
                    let builds = !(centre == Centre::Sliding && batched);
                    assert_eq!(listed, builds, "{variant:?}");
                }
            }
        }
    }

    let everything = CollabVariant {
        groups: 16,
        walk: Walk::Uniform,
        centre: Centre::Tiled,
        batched: true,
    };
    assert_eq!(everything.name(), "groups16_uniform_tiled_batched");

    let sliding = CollabVariant {
        centre: Centre::Sliding,
        ..CollabVariant::BASELINE
    };
    assert_eq!(sliding.name(), "groups8_clipped_sliding");
}

#[test]
fn search_variant_inventory_includes_strip_shared_and_sliding_box() {
    assert_eq!(SearchVariant::ALL.len(), 22);

    let mut seen = HashSet::new();
    for &variant in SearchVariant::ALL {
        let name = variant.name();
        let parsed = SearchVariant::from_name(name);
        assert_eq!(parsed, Some(variant), "{name}");
        assert!(seen.insert(name), "{name} names two search variants");

        let expected_class = if matches!(
            variant.0.centre,
            Centre::SlidingBox
                | Centre::SlidingBoxWide
                | Centre::SlidingBoxWideW32
                | Centre::SlidingBoxWideW64
        ) {
            FidelityClass::Rounding
        } else {
            FidelityClass::Exact
        };
        assert_eq!(variant.fidelity().class(), expected_class, "{name}");
    }

    let clipped_strip = SearchVariant(CollabVariant {
        centre: Centre::StripShared,
        ..CollabVariant::BASELINE
    });
    let uniform_strip = SearchVariant(CollabVariant {
        walk: Walk::Uniform,
        centre: Centre::StripShared,
        ..CollabVariant::BASELINE
    });
    let clipped_box = SearchVariant(CollabVariant {
        centre: Centre::SlidingBox,
        ..CollabVariant::BASELINE
    });
    let uniform_box = SearchVariant(CollabVariant {
        walk: Walk::Uniform,
        centre: Centre::SlidingBox,
        ..CollabVariant::BASELINE
    });
    assert_eq!(clipped_strip.name(), "groups8_clipped_strip_shared");
    assert_eq!(uniform_strip.name(), "groups8_uniform_strip_shared");
    assert_eq!(clipped_box.name(), "groups8_clipped_sliding_box");
    assert_eq!(uniform_box.name(), "groups8_uniform_sliding_box");
    assert!(SearchVariant::ALL.contains(&clipped_strip));
    assert!(SearchVariant::ALL.contains(&uniform_strip));
    assert!(SearchVariant::ALL.contains(&clipped_box));
    assert!(SearchVariant::ALL.contains(&uniform_box));
    assert!(!CollabVariant::ALL.contains(&clipped_strip.0));
    assert!(!CollabVariant::ALL.contains(&uniform_strip.0));
    assert!(!CollabVariant::ALL.contains(&clipped_box.0));
    assert!(!CollabVariant::ALL.contains(&uniform_box.0));
}

#[test]
fn a_uniform_only_runtime_is_offered_half_the_variants() {
    let uniform_only_count = CollabVariant::ALL
        .iter()
        .filter(|variant| variant.runs_where(true))
        .count();

    assert_eq!(uniform_only_count, 15);
}

/// Parameters for building a synthetic rust-gpu collab tuning site.
struct SiteSpec {
    /// Frame width in pixels.
    width: u32,
    /// Frame height in pixels.
    height: u32,
    /// Channel mode (luma or chroma).
    mode: ChannelMode,
    /// Temporal radius in frames.
    radius: u32,
    /// Centre search half-width in pixels.
    spatial_radius: u32,
    /// Whether the search reads the f16 ring.
    f16_search: bool,
    /// Whether the filter runs pooled thresholding.
    pooled: bool,
    /// Whether luma grain matching is enabled.
    grain_matching: bool,
    /// Whether only the uniform walk is allowed.
    uniform_walk_only: bool,
}

impl SiteSpec {
    fn new(width: u32, height: u32, mode: ChannelMode, spatial_radius: u32) -> Self {
        Self {
            width,
            height,
            mode,
            radius: 1,
            spatial_radius,
            f16_search: false,
            pooled: false,
            grain_matching: false,
            uniform_walk_only: false,
        }
    }
}

fn make_gpu_collab_site(client: &GpuClient, spec: &SiteSpec) -> CollabSite {
    let channels = spec.mode.count();
    let slots = 2 * spec.radius + 1;
    let centre_slot = spec.radius;
    let pixels = (spec.width * spec.height) as usize;
    let frame_words = pixels * channels as usize;

    let ring_data = hashed_ring(spec.width, spec.height, channels, slots, 101);
    let ring = client.upload_read_only(&ring_data).expect("upload ring");
    let search_ring = if spec.f16_search {
        let half_data: Vec<half::f16> = ring_data.iter().copied().map(half::f16::from_f32).collect();
        let buffer = client.upload_read_only(&half_data).expect("upload search ring");
        Some(buffer)
    } else {
        None
    };

    let blksize = 16_u32;
    let blk_step = 8_u32;
    let blocks_x = spec.width.div_ceil(blk_step);
    let blocks_y = spec.height.div_ceil(blk_step);
    let blocks = (blocks_x * blocks_y) as usize;
    let neighbours = (2 * spec.radius) as usize;
    let mv_stride = (blocks * 2) as u32;
    let conf_stride = blocks as u32;

    let mv_data = vec![0_i32; neighbours * mv_stride as usize];
    let conf_data = vec![1.0_f32; neighbours * conf_stride as usize];
    let mut neighbour_slots_data = Vec::with_capacity(neighbours);
    for offset in 1..=spec.radius {
        neighbour_slots_data.push(centre_slot - offset);
        neighbour_slots_data.push(centre_slot + offset);
    }

    let mv_field = client.upload_read_only(&mv_data).expect("upload mv");
    let confidence = client.upload_read_only(&conf_data).expect("upload conf");
    let neighbour_slots = client
        .upload_read_only(&neighbour_slots_data)
        .expect("upload neighbour slots");

    let sigma = 0.04_f32;
    let profile = dct_noise_profile(1.0);
    let derived_values = DerivedValues {
        sigma: [sigma, sigma],
        weight_scale: weight_scale(sigma, &profile),
        ..DerivedValues::default()
    };
    let derived = derived_values.to_words();
    let noise = client.upload_read_only(&derived).expect("upload noise");

    let dct_profile = client.upload_read_only(&profile).expect("upload profile");
    let kaiser_taps = kaiser_window(2.0);
    let kaiser = client.upload_read_only(&kaiser_taps).expect("upload kaiser");

    let grain_autocov = if spec.grain_matching {
        let table = vec![0.0_f32; GRAIN_AUTOCOV_WORDS as usize];
        let buffer = client.upload_read_only(&table).expect("upload grain");
        Some(buffer)
    } else {
        None
    };

    let inputs = CollabInputs {
        ring,
        search_ring,
        mv_field,
        confidence,
        neighbour_slots,
        noise,
        noise_map: None,
        dct_profile,
        kaiser,
        grain_autocov,
    };

    let accum_len = slots as usize * frame_words;
    let wsum_len = slots as usize * pixels;
    let refs = ref_count(spec.width, spec.height);
    let accum = client.alloc(accum_len as u64 * WORD_BYTES).expect("alloc accum");
    let wsum = client.alloc(wsum_len as u64 * WORD_BYTES).expect("alloc wsum");
    let group_weight = client
        .alloc(refs as u64 * WORD_BYTES)
        .expect("alloc group weight");

    let outputs = CollabOutputs {
        accum,
        wsum,
        group_weight,
        accum_len,
        wsum_len,
        refs,
    };

    let collab_values = CollabValues {
        centre_slot,
        c_min: 0.25,
        lambda_ht: 2.7,
        accum_scale: ACCUM_SCALE,
        pool_ratio: nl4d_pool_ratio(spec.mode),
    };

    let shape = CollabShape {
        f16_search: spec.f16_search,
        radius: spec.radius,
        grid_frames: grid_frames(spec.radius),
        mv_stride,
        conf_stride,
        blk_step,
        blksize,
        blocks_x,
        blocks_y,
        width: spec.width,
        height: spec.height,
        channels,
        spatial_radius: spec.spatial_radius,
        refs_x: refs_along(spec.width),
        refs_y: refs_along(spec.height),
        pooled: spec.pooled,
        grain_matching: spec.grain_matching,
        uniform_walk_only: spec.uniform_walk_only,
        write_group_weight: true,
    };

    CollabSite::new(client.clone(), inputs, collab_values, shape, outputs).expect("valid collab site")
}

fn make_gpu_split_sites(fused: &CollabSite) -> (CollabSearchSite, CollabFilterSite) {
    let search_outputs =
        SearchOutputs::zeroed(&fused.client, fused.outputs.refs).expect("zeroed search outputs");
    let search = CollabSearchSite::new(
        fused.client.clone(),
        fused.inputs.clone(),
        fused.values,
        fused.shape,
        search_outputs.clone(),
    )
    .expect("valid search site");

    let filter = CollabFilterSite {
        client: fused.client.clone(),
        inputs: fused.inputs.clone(),
        members: search_outputs.members,
        values: fused.values,
        shape: fused.shape,
        outputs: fused.outputs.clone(),
    };

    (search, filter)
}

fn assert_all_legal_candidates_verify<S: VariantSite>(
    site: &S,
    limits: &DeviceLimits,
    legality: &Legality,
    label: &str,
) {
    let allowed = legal_candidates(site, limits, legality).expect("legal candidates");
    let baseline = site.baseline();
    let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
    site.launch(baseline, &baseline_outputs).expect("baseline launch");

    let candidate_outputs = site.scratch_outputs().expect("candidate scratch");
    for &candidate in &allowed {
        if candidate == baseline {
            continue;
        }

        site.clear_outputs(&candidate_outputs).expect("clear outputs");
        site.launch(candidate, &candidate_outputs)
            .expect("candidate launch");

        let verdict = site
            .verify_candidate(candidate, &baseline_outputs, &candidate_outputs)
            .expect("verify candidate");
        let name = candidate.name();
        assert!(verdict.passed(), "{label} {name}: {verdict:?}");
    }
}

#[test]
fn every_collab_variant_maps_to_an_emitted_entry() {
    let client = test_gpu_client();
    let indexed: BTreeSet<&str> = shader_index::ALL.iter().map(|entry| entry.name).collect();
    let mut fused_mapped = BTreeSet::new();
    let mut search_mapped = BTreeSet::new();
    let mut filter_mapped = BTreeSet::new();

    for mode in [ChannelMode::Luma, ChannelMode::Chroma] {
        for spatial_radius in [9_u32, 16] {
            for f16_search in [false, true] {
                let mut spec = SiteSpec::new(64, 48, mode, spatial_radius);
                spec.f16_search = f16_search;
                let fused = make_gpu_collab_site(&client, &spec);
                let (search, filter) = make_gpu_split_sites(&fused);

                for &variant in CollabVariant::ALL {
                    let excluded = mode == ChannelMode::Chroma
                        && !f16_search
                        && spatial_radius > 9
                        && variant.centre == Centre::Tiled
                        && variant.groups == 16;
                    if excluded {
                        continue;
                    }

                    let entry = fused.entry(variant);
                    assert!(
                        indexed.contains(entry.name),
                        "unindexed fused entry {}",
                        entry.name
                    );
                    assert_eq!(entry.needs_f16, f16_search, "{}", entry.name);
                    fused_mapped.insert(entry.name);
                }

                for &variant in SearchVariant::ALL {
                    let excluded = matches!(
                        variant.0.centre,
                        Centre::SlidingBoxWide
                            | Centre::SlidingBoxWideW32
                            | Centre::SlidingBoxWideW64
                            | Centre::SlidingBoxExact
                    ) && (spatial_radius > 9 || (mode == ChannelMode::Chroma && !f16_search));
                    if excluded {
                        continue;
                    }

                    let entry = search.entry(variant);
                    assert!(
                        indexed.contains(entry.name),
                        "unindexed search entry {}",
                        entry.name
                    );
                    assert_eq!(entry.needs_f16, f16_search, "{}", entry.name);
                    search_mapped.insert(entry.name);
                }

                for &candidate in FilterCandidate::ALL {
                    let entry = filter.entry(candidate);
                    assert!(
                        indexed.contains(entry.name),
                        "unindexed filter entry {}",
                        entry.name
                    );
                    assert!(!entry.needs_f16, "{}", entry.name);
                    filter_mapped.insert(entry.name);
                }
            }
        }
    }

    let fused_indexed: BTreeSet<&str> = indexed
        .iter()
        .copied()
        .filter(|name| name.starts_with("collab_fused_"))
        .collect();
    let search_indexed: BTreeSet<&str> = indexed
        .iter()
        .copied()
        .filter(|name| name.starts_with("collab_search_"))
        .collect();
    let filter_indexed: BTreeSet<&str> = indexed
        .iter()
        .copied()
        .filter(|name| name.starts_with("collab_filter_"))
        .collect();

    assert_eq!(fused_mapped, fused_indexed);
    assert_eq!(search_mapped, search_indexed);
    assert_eq!(filter_mapped, filter_indexed);
}

#[test]
fn tiled_g16_chroma_f32_is_illegal_above_radius_nine() {
    let client = test_gpu_client();
    let mut generous = small_device_limits();
    generous.max_shared_bytes = 64 * 1024;
    generous.f16_buffer = true;
    generous.f16_arithmetic = true;
    let legality = Legality::default();

    let tiled_g16_variants: Vec<CollabVariant> = CollabVariant::ALL
        .iter()
        .copied()
        .filter(|variant| variant.centre == Centre::Tiled && variant.groups == 16)
        .collect();
    assert_eq!(tiled_g16_variants.len(), 4);

    for spatial_radius in [10_u32, 16] {
        let spec = SiteSpec::new(64, 48, ChannelMode::Chroma, spatial_radius);
        let site = make_gpu_collab_site(&client, &spec);
        let fitted = legal_candidates(&site, &generous, &legality).expect("baseline fits");

        assert_eq!(fitted.len(), CollabVariant::ALL.len() - tiled_g16_variants.len());
        for &variant in &tiled_g16_variants {
            assert!(!site.legal(variant, &generous, &legality));
            assert!(!site.fits(variant, &generous, &legality));
            assert!(!fitted.contains(&variant));
        }
    }

    let r9_spec = SiteSpec::new(64, 48, ChannelMode::Chroma, 9);
    let r9_site = make_gpu_collab_site(&client, &r9_spec);
    for &variant in &tiled_g16_variants {
        assert!(r9_site.legal(variant, &generous, &legality));
    }

    let mut f16_r16_spec = SiteSpec::new(64, 48, ChannelMode::Chroma, 16);
    f16_r16_spec.f16_search = true;
    let f16_r16_site = make_gpu_collab_site(&client, &f16_r16_spec);
    for &variant in &tiled_g16_variants {
        assert!(f16_r16_site.legal(variant, &generous, &legality));
    }

    let luma_r16_spec = SiteSpec::new(64, 48, ChannelMode::Luma, 16);
    let luma_r16_site = make_gpu_collab_site(&client, &luma_r16_spec);
    for &variant in &tiled_g16_variants {
        assert!(luma_r16_site.legal(variant, &generous, &legality));
    }
}

#[test]
fn f16_candidates_drop_without_f16() {
    let client = test_gpu_client();
    let mut no_f16 = small_device_limits();
    no_f16.max_shared_bytes = 64 * 1024;
    no_f16.f16_buffer = false;
    no_f16.f16_arithmetic = false;

    let mut with_f16 = no_f16;
    with_f16.f16_buffer = true;
    with_f16.f16_arithmetic = true;
    let legality = Legality::default();

    let mut f16_spec = SiteSpec::new(64, 48, ChannelMode::Luma, 9);
    f16_spec.f16_search = true;
    let f16_fused = make_gpu_collab_site(&client, &f16_spec);
    let (f16_search, f16_filter) = make_gpu_split_sites(&f16_fused);

    for &variant in CollabVariant::ALL {
        assert!(!f16_fused.fits(variant, &no_f16, &legality));
        assert!(f16_fused.fits(variant, &with_f16, &legality));
    }
    assert!(legal_candidates(&f16_fused, &no_f16, &legality).is_err());

    for &variant in SearchVariant::ALL {
        assert!(!f16_search.fits(variant, &no_f16, &legality));
        let subgroup_ok = match variant.0.centre {
            Centre::SlidingBoxExact => with_f16.plane_size_min >= 16,
            Centre::SlidingBoxWideW32 => av_gpu_client::tune::supports_exact_subgroup(&with_f16, 32),
            Centre::SlidingBoxWideW64 => av_gpu_client::tune::supports_exact_subgroup(&with_f16, 64),
            _ => true,
        };
        assert_eq!(
            f16_search.fits(variant, &with_f16, &legality),
            subgroup_ok,
            "{variant:?}"
        );
    }
    assert!(legal_candidates(&f16_search, &no_f16, &legality).is_err());

    let filter_fitted = legal_candidates(&f16_filter, &no_f16, &legality).expect("filter uses f32");
    assert_eq!(filter_fitted.len(), FilterCandidate::ALL.len());

    let f32_spec = SiteSpec::new(64, 48, ChannelMode::Luma, 9);
    let f32_fused = make_gpu_collab_site(&client, &f32_spec);
    let f32_fitted = legal_candidates(&f32_fused, &no_f16, &legality).expect("f32 fits without f16");
    assert_eq!(f32_fitted.len(), CollabVariant::ALL.len());

    let profiles_without_f16 = PipelineProfile::gpu_profiles(&no_f16, &legality);
    let profiles_with_f16 = PipelineProfile::gpu_profiles(&with_f16, &legality);
    assert_eq!(
        profiles_without_f16,
        vec![PipelineProfile::Baseline, PipelineProfile::SplitSearch]
    );
    assert_eq!(
        profiles_with_f16,
        vec![
            PipelineProfile::Baseline,
            PipelineProfile::F32Search,
            PipelineProfile::SplitSearch,
        ]
    );
    assert!(!PipelineProfile::Baseline.uses_f16_search(&no_f16, &legality));
    assert!(PipelineProfile::Baseline.uses_f16_search(&with_f16, &legality));
    assert!(!PipelineProfile::F32Search.uses_f16_search(&with_f16, &legality));
}

#[test]
fn fit_uses_entry_shared_bytes() {
    let client = test_gpu_client();
    let spec = SiteSpec::new(64, 48, ChannelMode::Luma, 5);
    let fused = make_gpu_collab_site(&client, &spec);
    let (search, filter) = make_gpu_split_sites(&fused);
    let legality = Legality::default();

    let baseline = CollabVariant::BASELINE;
    let tiled_g8 = CollabVariant {
        centre: Centre::Tiled,
        ..baseline
    };
    let strip_g8 = SearchVariant(CollabVariant {
        centre: Centre::StripShared,
        ..baseline
    });
    let box_g8 = SearchVariant(CollabVariant {
        centre: Centre::SlidingBox,
        ..baseline
    });
    let expected_lds_transpose = (8 * TRANSPOSE_STRIDE9_PINGPONG_FLOATS) as usize * size_of::<f32>();
    let expected_strip_lds = STRIP_SHARED_QUAD_FLOATS as usize * size_of::<f32>();
    let expected_box_lds = (SLIDING_BOX_TILE_PIXELS + SLIDING_BOX_SUB_FLOATS) as usize * size_of::<f32>();
    let expected_grain_r9 = ((2 * 9 + 1) * GRAIN_LAGS) as usize * size_of::<f32>();
    let expected_tile_r9 = (tile_width(8, 9) * tile_height(9)) as usize * size_of::<f32>();
    let runtime_tile_r5 = (tile_width(8, 5) * tile_height(5)) as usize * size_of::<f32>();

    assert_eq!(fused.shared_bytes(baseline), expected_grain_r9);
    assert_eq!(fused.shared_bytes(tiled_g8), expected_tile_r9);
    assert_eq!(search.shared_bytes(SearchVariant(baseline)), expected_grain_r9);
    assert_eq!(search.shared_bytes(SearchVariant(tiled_g8)), expected_tile_r9);
    assert_eq!(search.shared_bytes(strip_g8), expected_strip_lds);
    assert_eq!(search.shared_bytes(box_g8), expected_box_lds);
    assert_eq!(filter.shared_bytes(FilterCandidate::Groups8), 0);
    assert_eq!(
        filter.shared_bytes(FilterCandidate::Groups8Lds),
        expected_lds_transpose
    );

    let key = CollabEntryKey {
        kind: CollabKind::Fused,
        groups: 8,
        channels: 1,
        search: SearchType::F32,
        tiled: true,
        bucket: Some(RadiusBucket::R9),
    };
    assert_eq!(fused.shared_bytes(tiled_g8), collab_entry_shared_bytes(key));

    let mut tight = small_device_limits();
    tight.max_shared_bytes = runtime_tile_r5 + 256;
    assert!(tight.max_shared_bytes < fused.shared_bytes(tiled_g8));
    assert!(fused.fits(baseline, &tight, &legality));
    assert!(!fused.fits(tiled_g8, &tight, &legality));

    let mut exact = small_device_limits();
    exact.max_shared_bytes = fused.shared_bytes(tiled_g8);
    assert!(fused.fits(tiled_g8, &exact, &legality));

    let uniform_legality = Legality {
        uniform_walk_only: true,
        ..Legality::default()
    };
    assert!(!fused.fits(baseline, &exact, &uniform_legality));
    let uniform_baseline = CollabVariant {
        walk: Walk::Uniform,
        ..baseline
    };
    assert!(fused.fits(uniform_baseline, &exact, &uniform_legality));
}

#[test]
fn rust_gpu_collab_candidates_rank_on_the_harness() {
    let client = test_gpu_client();
    let spec = SiteSpec::new(641, 359, ChannelMode::Luma, 9);
    let fused = make_gpu_collab_site(&client, &spec);
    let (search, filter) = make_gpu_split_sites(&fused);
    let device_limits = DeviceLimits::from_gpu_client(&client);
    let legality = Legality::default();

    assert_all_legal_candidates_verify(&fused, &device_limits, &legality, "collab_fused");
    assert_all_legal_candidates_verify(&search, &device_limits, &legality, "collab_search");

    let members = search.real_outputs();
    let search_baseline = search.baseline();
    search
        .launch(search_baseline, &members)
        .expect("populate members");
    assert_all_legal_candidates_verify(&filter, &device_limits, &legality, "collab_filter");

    let priority = priority_for(DeviceClass::Unknown, "vulkan");
    let decide_limits = DecideLimits::exhaustive();

    let fused_ranking =
        tune_site(&fused, priority, SearchMode::Families, &decide_limits).expect("tune fused");
    assert!(!fused_ranking.candidates.is_empty());
    for record in &fused_ranking.candidates {
        assert_eq!(record.fidelity, FidelityClass::Exact);
    }
    let fused_winner = choose(&fused_ranking.candidates, false).expect("fused winner");
    assert!(CollabVariant::from_name(&fused_winner.name).is_some());

    let search_ranking =
        tune_site(&search, priority, SearchMode::Families, &decide_limits).expect("tune search");
    assert!(!search_ranking.candidates.is_empty());
    for record in &search_ranking.candidates {
        let parsed = SearchVariant::from_name(&record.name).expect("known search variant");
        assert_eq!(record.fidelity, parsed.fidelity().class());
    }
    let search_winner = choose(&search_ranking.candidates, false).expect("search winner");
    assert!(SearchVariant::from_name(&search_winner.name).is_some());
    let deterministic_winner = choose(&search_ranking.candidates, true).expect("deterministic search winner");
    assert_eq!(deterministic_winner.fidelity, FidelityClass::Exact);

    let filter_ranking =
        tune_site(&filter, priority, SearchMode::Exhaustive, &decide_limits).expect("tune filter");
    let expected_filter = legal_candidates(&filter, &device_limits, &legality).expect("legal filter");
    let ranked_filter_names: BTreeSet<&str> = filter_ranking
        .candidates
        .iter()
        .map(|record| record.name.as_str())
        .collect();
    let expected_filter_names: BTreeSet<&str> =
        expected_filter.iter().map(|candidate| candidate.name()).collect();
    assert_eq!(ranked_filter_names, expected_filter_names);
    for record in &filter_ranking.candidates {
        assert_eq!(record.fidelity, FidelityClass::Exact);
    }
    let filter_winner = choose(&filter_ranking.candidates, false).expect("filter winner");
    assert!(FilterCandidate::from_name(&filter_winner.name).is_some());
}

#[test]
fn sliding_box_wide_legality_and_launch_shape() {
    let client = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&client);
    let legality = Legality::default();
    let variant = SearchVariant(CollabVariant {
        centre: Centre::SlidingBoxWide,
        ..CollabVariant::BASELINE
    });

    let luma_r9 = SiteSpec::new(64, 48, ChannelMode::Luma, 9);
    let luma_r9_fused = make_gpu_collab_site(&client, &luma_r9);
    let (luma_r9_search, _) = make_gpu_split_sites(&luma_r9_fused);
    assert!(luma_r9_search.legal(variant, &limits, &legality));
    assert_eq!(luma_r9_search.shape(variant), LaunchShape { x: 128, y: 1 });

    let luma_r12 = SiteSpec::new(64, 48, ChannelMode::Luma, 12);
    let luma_r12_fused = make_gpu_collab_site(&client, &luma_r12);
    let (luma_r12_search, _) = make_gpu_split_sites(&luma_r12_fused);
    assert!(!luma_r12_search.legal(variant, &limits, &legality));

    let chroma_f32_r9 = SiteSpec::new(64, 48, ChannelMode::Chroma, 9);
    let chroma_f32_fused = make_gpu_collab_site(&client, &chroma_f32_r9);
    let (chroma_f32_search, _) = make_gpu_split_sites(&chroma_f32_fused);
    assert!(!chroma_f32_search.legal(variant, &limits, &legality));

    if limits.supports_f16_search() {
        let mut luma_f16_r9 = SiteSpec::new(64, 48, ChannelMode::Luma, 9);
        luma_f16_r9.f16_search = true;
        let luma_f16_fused = make_gpu_collab_site(&client, &luma_f16_r9);
        let (luma_f16_search, _) = make_gpu_split_sites(&luma_f16_fused);
        assert!(luma_f16_search.legal(variant, &limits, &legality));

        let mut chroma_f16_r9 = SiteSpec::new(64, 48, ChannelMode::Chroma, 9);
        chroma_f16_r9.f16_search = true;
        let chroma_f16_fused = make_gpu_collab_site(&client, &chroma_f16_r9);
        let (chroma_f16_search, _) = make_gpu_split_sites(&chroma_f16_fused);
        assert!(chroma_f16_search.legal(variant, &limits, &legality));
    }
}

#[test]
fn sliding_box_exact_legality_fidelity_and_launch_shape() {
    let client = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&client);
    let legality = Legality::default();
    let variant = SearchVariant(CollabVariant {
        centre: Centre::SlidingBoxExact,
        ..CollabVariant::BASELINE
    });

    assert_eq!(variant.fidelity().class(), FidelityClass::Exact);

    let luma_r9 = SiteSpec::new(64, 48, ChannelMode::Luma, 9);
    let luma_r9_fused = make_gpu_collab_site(&client, &luma_r9);
    let (luma_r9_search, _) = make_gpu_split_sites(&luma_r9_fused);
    assert_eq!(
        luma_r9_search.legal(variant, &limits, &legality),
        limits.plane_size_min >= 16
    );
    assert_eq!(luma_r9_search.shape(variant), LaunchShape { x: 128, y: 1 });

    let mut narrow = limits;
    narrow.plane_size_min = 8;
    assert!(!luma_r9_search.legal(variant, &narrow, &legality));

    let luma_r12 = SiteSpec::new(64, 48, ChannelMode::Luma, 12);
    let luma_r12_fused = make_gpu_collab_site(&client, &luma_r12);
    let (luma_r12_search, _) = make_gpu_split_sites(&luma_r12_fused);
    assert!(!luma_r12_search.legal(variant, &limits, &legality));

    let chroma_f32_r9 = SiteSpec::new(64, 48, ChannelMode::Chroma, 9);
    let chroma_f32_fused = make_gpu_collab_site(&client, &chroma_f32_r9);
    let (chroma_f32_search, _) = make_gpu_split_sites(&chroma_f32_fused);
    assert!(!chroma_f32_search.legal(variant, &limits, &legality));

    if limits.supports_f16_search() && limits.plane_size_min >= 16 {
        let mut luma_f16_r9 = SiteSpec::new(64, 48, ChannelMode::Luma, 9);
        luma_f16_r9.f16_search = true;
        let luma_f16_fused = make_gpu_collab_site(&client, &luma_f16_r9);
        let (luma_f16_search, _) = make_gpu_split_sites(&luma_f16_fused);
        assert!(luma_f16_search.legal(variant, &limits, &legality));

        let mut chroma_f16_r9 = SiteSpec::new(64, 48, ChannelMode::Chroma, 9);
        chroma_f16_r9.f16_search = true;
        let chroma_f16_fused = make_gpu_collab_site(&client, &chroma_f16_r9);
        let (chroma_f16_search, _) = make_gpu_split_sites(&chroma_f16_fused);
        assert!(chroma_f16_search.legal(variant, &limits, &legality));
    }
}
