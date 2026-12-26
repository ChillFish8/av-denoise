use super::synthetic::{
    chroma_chunk,
    chroma_options,
    chunk_at,
    entries_starting_at,
    entry_count,
    table_chunk,
    table_text,
};
use crate::grain::chunk::GrainChunk;
use crate::grain::consts::{AR_COEFFS, CHUNK_FRAMES};
use crate::grain::segment::{FittedEntry, PlaneEntry, SceneGrain};
use crate::grain::table::{FitOptions, boundary_ticks, format_table};

const NTSC: (u64, u64) = (24_000, 1_001);
/// The frame count of [measured_scenes].
const MEASURED_FRAMES: usize = 6 * CHUNK_FRAMES as usize;
/// The first frame of each segment of [measured_scenes] and frame 100, mid-segment.
const PINNED_FRAMES: [u64; 5] = [0, 24, 72, 100, 120];

/// A scene whose chroma chunks repeat its luma tables, one-frame counts included, for both planes.
fn scene_with_chroma(first_frame: u64, chunks: Vec<GrainChunk>) -> SceneGrain {
    let chroma_chunks = chunks.iter().map(|chunk| chroma_chunk(chunk, chunk)).collect();

    SceneGrain {
        first_frame,
        chunks,
        chroma_chunks,
    }
}

/// Three scenes with drift, weaker one-frame grain, a thin chunk and a sparse scene, each with
/// chroma.
fn measured_scenes() -> Vec<SceneGrain> {
    let steady = chunk_at(2.0, 300, None);
    let drifted = chunk_at(2.9, 300, Some(1.2));
    let thin = table_chunk();
    let first_chunks = vec![steady, drifted, thin];
    let first = scene_with_chroma(0, first_chunks);

    let weak_frame = chunk_at(1.5, 300, Some(0.5));
    let full_frame = chunk_at(1.6, 300, None);
    let second_chunks = vec![weak_frame, full_frame];
    let second = scene_with_chroma(72, second_chunks);

    let sparse = table_chunk();
    let third = scene_with_chroma(120, vec![sparse]);

    vec![first, second, third]
}

/// The entries at [PINNED_FRAMES] of the table of [measured_scenes] with the default options.
const HEAD_TABLE: &str = "filmgrn1\n\
    E 0 208541 1 31192 1\n\
    \tp 3 8 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 116 64 116 128 116 192 116 255 116\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 2 1 1 3 1 1 3 2 2 3 2 2 4 3 1 2 3 2 2 2 4 1 3 106\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    E 9801458 10218541 1 12306 1\n\
    \tp 3 8 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 69 64 69 128 69 192 69 255 69\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 2 1 1 3 1 1 3 2 2 3 2 2 4 3 1 2 3 2 2 2 4 1 3 106\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    E 29821458 30238541 1 22157 1\n\
    \tp 3 8 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 60 64 60 128 60 192 60 255 60\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 2 1 1 3 1 1 3 2 2 3 2 2 4 3 1 2 3 2 2 2 4 1 3 106\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    E 41499792 41916874 1 9033 1\n\
    \tp 3 8 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 59 64 59 128 59 192 59 255 59\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 2 1 1 3 1 1 3 2 2 3 2 2 4 3 1 2 3 2 2 2 4 1 3 106\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    E 49841458 50258541 1 41822 1\n\
    \tp 3 8 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 61 64 61 128 61 192 61 255 61\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 2 1 1 3 1 1 3 2 2 3 2 2 4 3 1 2 3 2 2 2 4 1 3 106\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n";

/// The entries at [PINNED_FRAMES] of the table of [measured_scenes] with half the fine noise moved
/// out of the texture.
const HEAD_FINE_NOISE_TABLE: &str = "filmgrn1\n\
    E 0 208541 1 31192 1\n\
    \tp 3 7 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 108 64 108 128 108 192 108 255 108\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 1 0 0 2 0 0 2 1 1 2 1 1 2 2 1 1 2 1 1 0 3 1 -8 71\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    E 9801458 10218541 1 12306 1\n\
    \tp 3 7 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 65 64 65 128 65 192 65 255 65\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 1 0 0 2 0 0 2 1 1 2 1 1 2 2 1 1 2 1 1 0 3 1 -8 71\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    E 29821458 30238541 1 19351 1\n\
    \tp 3 7 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 56 64 56 128 56 192 56 255 56\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 1 0 0 2 0 0 2 1 1 2 1 1 2 2 1 1 2 1 1 0 3 1 -8 71\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    E 41499792 41916874 1 9033 1\n\
    \tp 3 7 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 55 64 55 128 55 192 55 255 55\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 1 0 0 2 0 0 2 1 1 2 1 1 2 2 1 1 2 1 1 0 3 1 -8 71\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    E 49841458 50258541 1 31628 1\n\
    \tp 3 7 0 11 0 1 128 192 256 128 192 256\n\
    \tsY 5  0 56 64 56 128 56 192 56 255 56\n\
    \tsCb 2 0 0 255 0\n\
    \tsCr 2 0 0 255 0\n\
    \tcY 1 0 0 2 0 0 2 1 1 2 1 1 2 2 1 1 2 1 1 0 3 1 -8 71\n\
    \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
    \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n";

fn entry(first_frame: u64, last_frame: u64, seed: u16) -> FittedEntry {
    let mut ar_coeffs = [0i32; AR_COEFFS];
    ar_coeffs[23] = 71;

    FittedEntry {
        first_frame,
        last_frame,
        seed,
        ar_coeffs,
        ar_shift: 7,
        grain_scale_shift: 0,
        scaling_shift: 11,
        points: vec![(24, 35), (120, 110)],
        chroma: None,
    }
}

fn entry_lines(text: &str) -> Vec<&str> {
    text.lines().filter(|line| line.starts_with('E')).collect()
}

/// The lines of `text` that start with the tab and `prefix`, without the tab.
fn lines_named<'a>(text: &'a str, prefix: &str) -> Vec<&'a str> {
    text.lines()
        .filter_map(|line| line.strip_prefix('\t'))
        .filter(|line| line.starts_with(prefix))
        .collect()
}

/// The point count of a scaling line such as `sCb 2 0 0 255 0`.
fn point_count(line: &str) -> usize {
    let count = line.split_whitespace().nth(1).expect("a point count");

    count.parse().expect("a whole number")
}

/// The scaling shift of each entry's `p` line.
fn scaling_shifts(text: &str) -> Vec<u32> {
    lines_named(text, "p ")
        .iter()
        .map(|line| {
            let word = line.split_whitespace().nth(4).expect("a scaling shift");

            word.parse().expect("a whole number")
        })
        .collect()
}

/// The `(x, value)` points of each `prefix` scaling line.
fn table_points(text: &str, prefix: &str) -> Vec<Vec<(u32, u32)>> {
    lines_named(text, prefix)
        .iter()
        .map(|line| {
            let numbers: Vec<u32> = line
                .split_whitespace()
                .skip(2)
                .map(|word| word.parse().expect("a whole number"))
                .collect();

            numbers.chunks(2).map(|pair| (pair[0], pair[1])).collect()
        })
        .collect()
}

#[test]
fn luma_tables_match_the_stored_table() {
    let scenes = measured_scenes();
    let default_options = FitOptions::default();
    let fine_noise_options = FitOptions::with_fine_noise(0.5);

    let table = table_text(&scenes, NTSC, &default_options);
    let fine_noise_table = table_text(&scenes, NTSC, &fine_noise_options);
    let head = entries_starting_at(&table, &PINNED_FRAMES, NTSC);
    let fine_noise_head = entries_starting_at(&fine_noise_table, &PINNED_FRAMES, NTSC);

    assert_eq!(entry_count(&table), MEASURED_FRAMES);
    assert_eq!(entry_count(&fine_noise_table), MEASURED_FRAMES);
    assert_eq!(head, HEAD_TABLE);
    assert_eq!(fine_noise_head, HEAD_FINE_NOISE_TABLE);
}

#[test]
fn chroma_on_entries_carry_both_planes() {
    let scenes = measured_scenes();
    let options = chroma_options();

    let table = table_text(&scenes, NTSC, &options);
    let entries = entry_lines(&table);

    assert_eq!(entries.len(), MEASURED_FRAMES);
    for prefix in ["sCb ", "sCr "] {
        let lines = lines_named(&table, prefix);
        assert_eq!(lines.len(), entries.len());
        for line in lines {
            let count = point_count(line);
            assert!((3..=10).contains(&count), "{line}");
        }
    }

    for prefix in ["cCb ", "cCr "] {
        let lines = lines_named(&table, prefix);
        assert_eq!(lines.len(), entries.len());
        for line in lines {
            assert!(line.ends_with(" 0"), "{line}");
            assert_eq!(line.split_whitespace().count(), 1 + AR_COEFFS + 1);
        }
    }
}

#[test]
fn chroma_entries_follow_luma_segments() {
    let scenes = measured_scenes();
    let off_options = FitOptions::default();
    let on_options = chroma_options();

    let off_table = table_text(&scenes, NTSC, &off_options);
    let on_table = table_text(&scenes, NTSC, &on_options);

    fn spans(text: &str) -> Vec<(&str, &str)> {
        entry_lines(text)
            .into_iter()
            .map(|line| {
                let mut words = line.split_whitespace();
                let _ = words.next();
                (words.next().expect("start"), words.next().expect("end"))
            })
            .collect()
    }

    assert_eq!(spans(&on_table), spans(&off_table));
}

#[test]
fn a_scene_without_any_chroma_data_zeros_both_planes() {
    let mut scenes = measured_scenes();
    for scene in &mut scenes {
        scene.chroma_chunks.clear();
    }

    let on_options = chroma_options();
    let off_options = FitOptions::default();
    let on_table = table_text(&scenes, NTSC, &on_options);
    let off_table = table_text(&scenes, NTSC, &off_options);

    for prefix in ["sCb ", "sCr "] {
        let lines = lines_named(&on_table, prefix);
        assert_eq!(lines.len(), MEASURED_FRAMES);
        assert!(
            lines.iter().all(|line| line.ends_with(" 2 0 0 255 0")),
            "{lines:?}"
        );
    }

    assert_eq!(on_table, off_table);
}

#[test]
fn the_luma_coefficient_of_chroma_is_zero() {
    let mut chroma_entry = entry(0, 23, 7391);
    let mut cb_coeffs = [0i32; AR_COEFFS];
    cb_coeffs[23] = 40;
    let cb = PlaneEntry {
        ar_coeffs: cb_coeffs,
        points: vec![(40, 20), (120, 60), (200, 30)],
    };
    let cr = PlaneEntry {
        ar_coeffs: [-3; AR_COEFFS],
        points: vec![(40, 10), (120, 30), (200, 15)],
    };
    chroma_entry.chroma = Some([cb, cr]);

    let text = format_table(&[chroma_entry], NTSC);
    let cb_lines = lines_named(&text, "sCb ");
    let cr_lines = lines_named(&text, "sCr ");
    let cb_coeff_lines = lines_named(&text, "cCb ");
    let cr_coeff_lines = lines_named(&text, "cCr ");

    assert_eq!(cb_lines, ["sCb 3 40 20 120 60 200 30"]);
    assert_eq!(cr_lines, ["sCr 3 40 10 120 30 200 15"]);
    assert_eq!(
        cb_coeff_lines,
        ["cCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 40 0"]
    );
    assert_eq!(
        cr_coeff_lines,
        ["cCr -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 0"]
    );
}

#[test]
fn boundaries_sit_half_a_frame_early() {
    let frame_0_ticks = boundary_ticks(0, NTSC);
    let frame_24_ticks = boundary_ticks(24, NTSC);
    let frame_1_ticks = boundary_ticks(1, NTSC);

    assert_eq!(frame_0_ticks, 0);
    assert_eq!(frame_24_ticks, 9_801_458);
    assert_eq!(frame_1_ticks, 208_542);
}

#[test]
fn entries_end_one_tick_before_the_next_start() {
    let entries = [entry(0, 23, 7391), entry(24, 47, 8628)];
    let text = format_table(&entries, NTSC);
    let starts = entry_lines(&text);

    assert_eq!(starts[0], "E 0 9801457 1 7391 1");
    assert!(starts[1].starts_with("E 9801458 "));
    assert!(starts[1].ends_with(" 1 8628 1"));
}

#[test]
fn the_last_entry_ends_half_a_frame_after_its_last_frame() {
    let entries = [entry(0, 23, 7391)];
    let text = format_table(&entries, NTSC);
    let first = text.lines().nth(1).expect("an entry line");

    assert_eq!(first, "E 0 9801458 1 7391 1");
}

#[test]
fn an_entry_has_the_exact_format() {
    let entries = [entry(0, 23, 7391)];
    let text = format_table(&entries, NTSC);
    let expected = "filmgrn1\n\
        E 0 9801458 1 7391 1\n\
        \tp 3 7 0 11 0 1 128 192 256 128 192 256\n\
        \tsY 2  24 35 120 110\n\
        \tsCb 2 0 0 255 0\n\
        \tsCr 2 0 0 255 0\n\
        \tcY 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 71\n\
        \tcCb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n\
        \tcCr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -128\n";

    assert_eq!(text, expected);
}

#[test]
fn a_gap_between_entries_is_left_empty() {
    let entries = [entry(0, 23, 7391), entry(48, 71, 8628)];
    let text = format_table(&entries, NTSC);
    let starts = entry_lines(&text);

    assert_eq!(starts[0], "E 0 9801458 1 7391 1");
    assert!(starts[1].starts_with("E 19811458 "));
}

#[test]
fn no_entries_writes_header_only() {
    let options = FitOptions::default();
    let text = table_text(&[], NTSC, &options);

    assert_eq!(text, "filmgrn1\n");
}

#[test]
fn reruns_are_byte_identical() {
    let first_entries = [entry(0, 23, 7391), entry(24, 47, 8628)];
    let second_entries = [entry(0, 23, 7391), entry(24, 47, 8628)];
    let first = format_table(&first_entries, NTSC);
    let second = format_table(&second_entries, NTSC);

    assert_eq!(first, second);
}

#[test]
fn scenes_are_sorted_before_fitting() {
    let later_chunk = chunk_at(2.0, 300, None);
    let earlier_chunk = chunk_at(2.0, 300, None);
    let later = SceneGrain {
        first_frame: 24,
        chunks: vec![later_chunk],
        chroma_chunks: Vec::new(),
    };
    let earlier = SceneGrain {
        first_frame: 0,
        chunks: vec![earlier_chunk],
        chroma_chunks: Vec::new(),
    };
    let scenes = vec![later, earlier];
    let options = FitOptions::default();

    let text = table_text(&scenes, NTSC, &options);
    let starts = entry_lines(&text);

    assert_eq!(starts.len(), 2 * CHUNK_FRAMES as usize);
    assert!(starts[0].starts_with("E 0 "));
    assert!(starts[CHUNK_FRAMES as usize].starts_with("E 9801458 "));
}

#[test]
fn the_strength_dial_halves_every_scaling_point() {
    let scenes = measured_scenes();
    let full_options = chroma_options();
    let half_options = chroma_options().with_strength(0.5);

    let full = table_text(&scenes, NTSC, &full_options);
    let half = table_text(&scenes, NTSC, &half_options);
    let full_shifts = scaling_shifts(&full);
    let half_shifts = scaling_shifts(&half);

    for prefix in ["sY ", "sCb ", "sCr "] {
        let full_planes = table_points(&full, prefix);
        let half_planes = table_points(&half, prefix);
        assert_eq!(full_planes.len(), half_planes.len());

        for (entry, (full_points, half_points)) in full_planes.iter().zip(&half_planes).enumerate() {
            assert_eq!(full_points.len(), half_points.len(), "{prefix} entry {entry}");

            let full_shift = full_shifts[entry] as i32;
            let half_shift = half_shifts[entry] as i32;
            let shift_gap = full_shift - half_shift;
            let shift_factor = 2f64.powi(shift_gap);
            let scale = 2.0 * shift_factor;

            for (&(full_x, full_value), &(half_x, half_value)) in full_points.iter().zip(half_points) {
                assert_eq!(full_x, half_x);

                let doubled = scale * half_value as f64;
                let gap = (doubled - full_value as f64).abs();
                assert!(
                    gap <= 2.0,
                    "{prefix} entry {entry}: {doubled} against {full_value}"
                );
            }
        }
    }
}

#[test]
fn strength_zero_writes_zero_scaling_values() {
    let scenes = measured_scenes();
    let full_options = chroma_options();
    let zero_options = chroma_options().with_strength(0.0);

    let full = table_text(&scenes, NTSC, &full_options);
    let zero = table_text(&scenes, NTSC, &zero_options);

    for prefix in ["sY ", "sCb ", "sCr "] {
        let full_planes = table_points(&full, prefix);
        let zero_planes = table_points(&zero, prefix);
        assert_eq!(full_planes.len(), zero_planes.len());

        for (full_points, zero_points) in full_planes.iter().zip(&zero_planes) {
            let full_xs: Vec<u32> = full_points.iter().map(|point| point.0).collect();
            let zero_xs: Vec<u32> = zero_points.iter().map(|point| point.0).collect();
            assert_eq!(full_xs, zero_xs, "{prefix}");

            assert!(zero_points.iter().all(|point| point.1 == 0), "{prefix}");
        }
    }
}

#[test]
fn a_strong_dial_lowers_the_shared_scaling_shift() {
    let scenes = measured_scenes();
    let full_options = chroma_options();
    let strong_options = chroma_options().with_strength(4.0);

    let full = table_text(&scenes, NTSC, &full_options);
    let strong = table_text(&scenes, NTSC, &strong_options);
    let full_shifts = scaling_shifts(&full);
    let strong_shifts = scaling_shifts(&strong);

    assert_eq!(full_shifts.len(), strong_shifts.len());

    for (full_shift, strong_shift) in full_shifts.iter().zip(&strong_shifts) {
        assert!(strong_shift <= full_shift, "{strong_shift} above {full_shift}");
    }

    let pairs = strong_shifts.iter().zip(&full_shifts);
    let lowered = pairs.filter(|(strong, full)| strong < full).count();
    assert!(lowered > 0);

    for prefix in ["sY ", "sCb ", "sCr "] {
        let planes = table_points(&strong, prefix);

        for (entry, points) in planes.iter().enumerate() {
            // At finer shifts (`> 8`), every point fits in 0..=255 without clipping.
            if strong_shifts[entry] == 8 {
                continue;
            }

            assert!(
                points.iter().all(|point| point.1 <= 255),
                "{prefix} entry {entry}"
            );
        }
    }
}

#[test]
fn build_table_clamps_the_strength() {
    let scenes = measured_scenes();
    let build = |strength: f64| {
        let options = chroma_options().with_strength(strength);

        table_text(&scenes, NTSC, &options)
    };

    assert_eq!(build(f64::NAN), build(1.0));
    assert_eq!(build(9.0), build(4.0));
    assert_eq!(build(-1.0), build(0.0));
}

#[test]
fn build_table_reads_a_bit_depth_past_1_to_16_as_no_rounding() {
    let scenes = measured_scenes();
    let unrounded_options = chroma_options();
    let unrounded = table_text(&scenes, NTSC, &unrounded_options);
    let build = |bit_depth: u32| {
        let options = chroma_options().with_bit_depth(bit_depth);

        table_text(&scenes, NTSC, &options)
    };

    assert_eq!(build(0), unrounded);
    assert_eq!(build(17), unrounded);
    assert_eq!(chroma_options().with_bit_depth(8).bit_depth, Some(8));
}

#[test]
fn the_default_options_keep_full_strength() {
    let default_options = FitOptions::default();
    let fine_noise_options = FitOptions::with_fine_noise(0.5);

    assert_eq!(default_options.strength, 1.0);
    assert_eq!(default_options.bit_depth, None);
    assert_eq!(fine_noise_options.strength, 1.0);
}

#[test]
fn format_table_emits_grain_scale_shift_in_p_line() {
    let mut shifted = entry(0, 23, 7391);
    shifted.grain_scale_shift = 2;

    let text = format_table(&[shifted], NTSC);
    let p_lines = lines_named(&text, "p ");
    assert_eq!(
        p_lines,
        ["p 3 7 2 11 0 1 128 192 256 128 192 256"],
        "p line must emit grain_scale_shift = 2"
    );
}

#[test]
fn single_chroma_plane_formats_absent_sibling_as_zeroed_with_minus_128_luma_coeff() {
    let mut single = entry(0, 23, 7391);
    single.chroma = Some([
        PlaneEntry {
            ar_coeffs: [1; AR_COEFFS],
            points: vec![(0, 24), (255, 24)],
        },
        PlaneEntry {
            ar_coeffs: [0; AR_COEFFS],
            points: vec![(0, 0), (255, 0)],
        },
    ]);

    let text = format_table(&[single], NTSC);
    assert_eq!(lines_named(&text, "sCb "), ["sCb 2 0 24 255 24"]);
    assert!(
        lines_named(&text, "cCb ")[0].ends_with(" 0"),
        "active Cb must end with luma coeff 0"
    );
    assert_eq!(lines_named(&text, "sCr "), ["sCr 2 0 0 255 0"]);
    assert!(
        lines_named(&text, "cCr ")[0].ends_with(" -128"),
        "absent Cr must end with luma coeff -128"
    );
}

#[test]
fn chroma_only_table_formats_sy_2_0_0_255_0_and_active_chroma() {
    use super::synthetic::{chroma_chunk, chunk_at, table_chunk};

    let luma = table_chunk();
    let cb = chunk_at(10.0, 300, Some(10.0));
    let cr = chunk_at(6.0, 300, Some(6.0));
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![luma],
        chroma_chunks: vec![chroma_chunk(&cb, &cr)],
    };

    let text = table_text(&[scene], NTSC, &chroma_options());
    let sy_lines = lines_named(&text, "sY ");
    assert!(!sy_lines.is_empty(), "chroma-only table must emit entries");
    assert!(
        sy_lines.iter().all(|line| *line == "sY 2  0 0 255 0"),
        "chroma-only luma line must be `sY 2  0 0 255 0`, got {sy_lines:?}"
    );
    assert!(
        lines_named(&text, "sCb ")
            .iter()
            .all(|line| *line != "sCb 2 0 0 255 0")
    );
    assert!(
        lines_named(&text, "sCr ")
            .iter()
            .all(|line| *line != "sCr 2 0 0 255 0")
    );
}

#[test]
fn head_tables_roundtrip_through_av1_fgs_parser() {
    let default_parsed = av1_fgs::GrainTable::parse(HEAD_TABLE).expect("HEAD_TABLE parses");
    assert_eq!(default_parsed.len(), PINNED_FRAMES.len());

    let first = &default_parsed.entries()[0];
    assert_eq!(first.start_ts, 0);
    assert_eq!(first.end_ts, 208_541);
    let first_params = first.params.as_ref().expect("entry 0 has params");
    assert_eq!(first_params.seed, 31_192);
    assert_eq!(first_params.ar_coeff_lag, 3);
    assert_eq!(first_params.ar_shift, 8);
    assert_eq!(first_params.grain_scale_shift, 0);
    assert_eq!(first_params.scaling_shift, 11);
    assert!(first_params.overlap_flag);
    assert_eq!(
        first_params.luma_points,
        vec![(0, 116), (64, 116), (128, 116), (192, 116), (255, 116)]
    );
    assert_eq!(first_params.luma_ar_coeffs.len(), 24);
    assert_eq!(first_params.luma_ar_coeffs[23], 106);
    assert!(
        first_params.chroma.is_none(),
        "luma-only HEAD_TABLE must normalize zeroed chroma sentinels to None"
    );

    let fine_parsed =
        av1_fgs::GrainTable::parse(HEAD_FINE_NOISE_TABLE).expect("HEAD_FINE_NOISE_TABLE parses");
    assert_eq!(fine_parsed.len(), PINNED_FRAMES.len());
    let fine_first = fine_parsed.entries()[0].params.as_ref().expect("fine entry 0");
    assert_eq!(fine_first.ar_shift, 7);
    assert_eq!(fine_first.luma_ar_coeffs[22], -8);
    assert_eq!(fine_first.luma_ar_coeffs[23], 71);
    assert!(fine_first.chroma.is_none());
}

#[test]
fn live_chroma_build_table_roundtrips_through_av1_fgs_cfr_mapping() {
    let scenes = measured_scenes();
    let options = chroma_options();
    let text = table_text(&scenes, NTSC, &options);

    let parsed = av1_fgs::GrainTable::parse(&text).expect("live chroma table parses");
    assert_eq!(parsed.len(), MEASURED_FRAMES);

    let grain_map = parsed
        .to_frame_grain_map_cfr(MEASURED_FRAMES as u64, NTSC)
        .expect("CFR mapping succeeds");
    assert_eq!(grain_map.len(), MEASURED_FRAMES);

    for frame_idx in 0..MEASURED_FRAMES {
        let mapped = grain_map
            .get(frame_idx as u64)
            .expect("every frame in MEASURED_FRAMES must match an entry");
        let entry_params = parsed.entries()[frame_idx]
            .params
            .as_ref()
            .expect("entry must have params");
        assert_eq!(mapped.seed, entry_params.seed, "frame {frame_idx} seed mismatch");
        let chroma = mapped.chroma.as_ref().expect("chroma must be active");
        assert!(!chroma.chroma_scaling_from_luma);
        assert!(
            chroma.cb_points.iter().any(|&(_, scale)| scale > 0),
            "frame {frame_idx} Cb must be active"
        );
        assert!(
            chroma.cr_points.iter().any(|&(_, scale)| scale > 0),
            "frame {frame_idx} Cr must be active"
        );
    }
}
