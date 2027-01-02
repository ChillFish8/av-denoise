use super::*;

#[test]
fn every_pattern_is_balanced_ramp_free_and_distinct() {
    let full = u64::MAX;
    for (index, &pattern) in PATTERNS.iter().enumerate() {
        let mut x_moment = 0.0;
        let mut y_moment = 0.0;
        for y in 0..CELL {
            for x in 0..CELL {
                let sign = pattern_sign(index, x, y);
                x_moment += sign * x as f64;
                y_moment += sign * y as f64;
            }
        }

        assert_eq!(pattern.count_ones(), 32, "pattern {index}");
        assert_eq!(x_moment, 0.0, "pattern {index}");
        assert_eq!(y_moment, 0.0, "pattern {index}");

        for &other in &PATTERNS[index + 1..] {
            assert_ne!(pattern, other);
            assert_ne!(pattern, other ^ full);
        }
    }
}

#[test]
fn every_pattern_ignores_curved_shading() {
    for index in 0..PATTERNS.len() {
        let mut x_curve = 0.0;
        let mut y_curve = 0.0;
        for y in 0..CELL {
            for x in 0..CELL {
                let sign = pattern_sign(index, x, y);
                x_curve += sign * (x * x) as f64;
                y_curve += sign * (y * y) as f64;
            }
        }

        assert_eq!(x_curve, 0.0, "pattern {index}");
        assert_eq!(y_curve, 0.0, "pattern {index}");
    }
}

pub(crate) fn check_projections_and_flags_match_the_mirror(project: ProjectRunner) {
    let grain = unit_grain(21);
    let frame = frame_of(&[(&grain, GRAIN)]);
    let high_cells = [(2, 3), (9, 9)];
    let low_cells = [(4, 4)];
    let edged_cells = [(0, 0), (5, 7), (15, 15)];
    let clipped_frame = with_pixels_set(&frame, &high_cells, 1.0);
    let source = with_pixels_set(&clipped_frame, &low_cells, 0.0);
    let denoised = edged_output(&edged_cells);
    let left_out = high_cells.len() + low_cells.len() + edged_cells.len();
    let slot = 4;
    let case = ProjectCase::luma(SQUARE, &source, &denoised, slot);

    let gpu_history = project(&case);

    let gpu_slot = slot_values(&gpu_history, slot);
    let expected = mirror_project(SIZE, SIZE, &source, &denoised, 0.0);
    let (expected_entries, _) = expected.as_chunks::<HISTORY_ENTRY_LEN>();
    let flagged = expected_entries
        .iter()
        .filter(|entry| entry[PROJECTIONS] == 1.0)
        .count();

    assert_eq!(flagged, CELLS - left_out);
    for (&actual, &wanted) in gpu_slot.iter().zip(&expected) {
        assert_close(actual as f64, wanted as f64, PROJECTION_SCALE);
    }
}

pub(crate) fn check_the_luma_gate_reads_the_denoised_output(project: ProjectRunner) {
    let dark_cells = [(1, 1), (8, 3)];
    let bright_cells = [(5, 12)];
    let dark_source_cell = (10, 10);
    let grain = unit_grain(23);
    let frame = frame_of(&[(&grain, GRAIN)]);
    let source = with_cells_filled(&frame, &[dark_source_cell], DARK_SOURCE);
    let flat = flat_output();
    let dark_output = with_cells_filled(&flat, &dark_cells, DARK_LUMA);
    let denoised = with_cells_filled(&dark_output, &bright_cells, BRIGHT_LUMA);
    let slot = 0;
    let case = ProjectCase::luma(SQUARE, &source, &denoised, slot);

    let gpu_history = project(&case);

    let gpu_slot = slot_values(&gpu_history, slot);
    let (gpu_entries, _) = gpu_slot.as_chunks::<HISTORY_ENTRY_LEN>();
    let expected = mirror_project(SIZE, SIZE, &source, &denoised, 0.0);
    let (expected_entries, _) = expected.as_chunks::<HISTORY_ENTRY_LEN>();
    let flag_at =
        |(cell_x, cell_y): (u32, u32)| gpu_entries[(cell_y * CELLS_X + cell_x) as usize][PROJECTIONS];
    let flagged = gpu_entries
        .iter()
        .filter(|entry| entry[PROJECTIONS] == 1.0)
        .count();
    let left_out = dark_cells.len() + bright_cells.len();

    assert_eq!(flagged, CELLS - left_out);
    assert!(dark_cells.iter().all(|&cell| flag_at(cell) == 0.0));
    assert!(bright_cells.iter().all(|&cell| flag_at(cell) == 0.0));
    assert_eq!(flag_at(dark_source_cell), 1.0);
    for (gpu_entry, expected_entry) in gpu_entries.iter().zip(expected_entries) {
        assert_eq!(gpu_entry[PROJECTIONS], expected_entry[PROJECTIONS]);
    }
}

pub(crate) fn check_sums_match_the_mirror_at_every_lag(project: ProjectRunner, persist: PersistRunner) {
    let frames = half_fixed_frames_on(WIDE, HISTORY_FRAMES);
    let first_slot = 5;
    let mut expected_slots = Vec::with_capacity(frames.len());
    let mut projected = Vec::with_capacity(frames.len());

    for (index, frame) in frames.iter().enumerate() {
        let edged_cells = [(index as u32, 2), (3, index as u32)];
        let denoised = edged_output_on(WIDE, &edged_cells);
        let slot = (first_slot + index as u32) % HISTORY_FRAMES;
        let expected = mirror_project(WIDE.width, WIDE.height, frame, &denoised, 0.0);
        expected_slots.push(expected);

        projected.push(ProjectFrame {
            source: frame.clone(),
            denoised,
            slot,
        });
    }

    let project_case = ProjectCase {
        plane: WIDE,
        channels: 1,
        channel: 0,
        luma_band: true,
        frames: projected,
    };
    let history = project(&project_case);

    // The sums land in the third of three frame records.
    let record_frame = 2;
    let now_slot = (first_slot + HISTORY_FRAMES - 1) % HISTORY_FRAMES;
    let record_offset = (record_frame * FRAME_RECORD_LEN) as u32;
    let persist_case = PersistCase {
        plane: WIDE,
        history,
        now_slot,
        lags: PERSISTENCE_LAGS as u32,
        record_offset,
        record_len: (record_frame + 1) * FRAME_RECORD_LEN,
    };

    let output = persist(&persist_case);

    let records: Vec<f64> = output.record.iter().map(|&value| value as f64).collect();
    let newest = expected_slots.last().expect("nine frames");

    for lag in 1..=PERSISTENCE_LAGS {
        let earlier = &expected_slots[expected_slots.len() - 1 - lag];
        let wanted = mirror_persist(newest, earlier);
        let [cells, auto_sum, cross_sum] = lag_sums(&records, record_frame, lag);

        assert!(wanted[0] > 0.0);
        assert_eq!(cells, wanted[0], "lag {lag}");
        assert_close(auto_sum, wanted[1], wanted[1]);
        assert_close(cross_sum, wanted[2], wanted[1]);
    }

    let earlier_records = &records[..record_offset as usize];
    let untouched = earlier_records.iter().all(|&value| value == 0.0);
    assert!(untouched);
}

#[test]
fn fresh_grain_on_every_frame_reads_as_moving() {
    let frames = fresh_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let row = &rows[MID_ROW];
    let persistence = persistence_of(row);
    assert!(persistence.iter().all(|&share| share < 0.05), "{persistence:?}");
}

#[test]
fn the_same_grain_on_every_frame_reads_as_static() {
    let frames = static_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let persistence = persistence_of(&rows[MID_ROW]);
    assert!(persistence.iter().all(|&share| share > 0.95), "{persistence:?}");
}

#[test]
fn grain_refreshed_every_three_frames_reads_as_slow() {
    let frames = held_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let means = mean_persistence(&rows);
    assert!((0.57..0.77).contains(&means[0]), "{means:?}");
    assert!((0.23..0.43).contains(&means[1]), "{means:?}");
    assert!(means[2..].iter().all(|&share| share < 0.05), "{means:?}");
}

#[test]
fn half_fixed_half_fresh_variance_reads_near_one_half() {
    let frames = half_fixed_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let persistence = persistence_of(&rows[MID_ROW]);
    let near_half = persistence.iter().all(|&share| (0.4..=0.6).contains(&share));
    assert!(near_half, "{persistence:?}");
}

#[test]
fn the_same_grain_shifted_by_three_pixels_reads_as_moving() {
    let frames = shifted_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let persistence = persistence_of(&rows[MID_ROW]);
    assert!(persistence[0] < 0.1, "{persistence:?}");
}

#[test]
fn a_static_ramp_under_grain_does_not_read_as_persistent() {
    let frames = ramp_frames(SCENE_FRAMES);
    let ramp_output = ramp();
    let outputs = vec![ramp_output; frames.len()];

    let chunks = chunks_with_outputs(&frames, &outputs);

    let rows = rows_from(chunks);
    let row = &rows[MID_ROW];
    let persistence = persistence_of(row);
    assert_eq!(row.cells as usize, 2 * CELLS);
    assert!(persistence[0] < 0.05, "{persistence:?}");
}

#[test]
fn a_cell_with_an_edge_in_either_denoised_frame_is_left_out() {
    let frames = static_frames(8);
    let first_edges = [(1, 1), (6, 2), (10, 12)];
    let second_edges = [(3, 3), (14, 0)];
    let flat = flat_output();
    let mut outputs = vec![flat; frames.len()];
    outputs[4] = edged_output(&first_edges);
    outputs[5] = edged_output(&second_edges);

    let chunks = chunks_with_outputs(&frames, &outputs);

    let records = all_records(&chunks);
    let lag_one_cells = lag_one_cells(&records);
    let all_cells = CELLS as f64;
    let first_count = first_edges.len() as f64;
    let second_count = second_edges.len() as f64;
    assert_eq!(lag_one_cells[3], all_cells);
    assert_eq!(lag_one_cells[4], all_cells - first_count);
    assert_eq!(lag_one_cells[5], all_cells - first_count - second_count);
    assert_eq!(lag_one_cells[6], all_cells - second_count);
    assert_eq!(lag_one_cells[7], all_cells);
}

#[test]
fn clipped_source_pixels_leave_the_cell_out() {
    let mut frames = static_frames(6);
    let high_cells = [(2, 2), (7, 11)];
    let low_cells = [(12, 4)];
    let high_frame = with_pixels_set(&frames[3], &high_cells, 1.0);
    frames[3] = with_pixels_set(&high_frame, &low_cells, 0.0);

    let chunks = chunks_of(&frames);

    let records = all_records(&chunks);
    let lag_one_cells = lag_one_cells(&records);
    let all_cells = CELLS as f64;
    let clipped = (high_cells.len() + low_cells.len()) as f64;
    assert_eq!(lag_one_cells[2], all_cells);
    assert_eq!(lag_one_cells[3], all_cells - clipped);
    assert_eq!(lag_one_cells[4], all_cells - clipped);
    assert_eq!(lag_one_cells[5], all_cells);
}

#[test]
fn eight_and_ten_bit_inputs_give_the_same_sums() {
    let frames = half_fixed_frames(10);
    let eight_bit = quantised(&frames, 255.0);
    let ten_bit = quantised(&frames, 1023.0);

    let eight_chunks = chunks_of(&eight_bit);
    let ten_chunks = chunks_of(&ten_bit);

    let eight_records = all_records(&eight_chunks);
    let ten_records = all_records(&ten_chunks);
    let last_frame = frames.len() - 1;
    for lag in 1..=PERSISTENCE_LAGS {
        let [eight_cells, eight_auto, eight_cross] = lag_sums(&eight_records, last_frame, lag);
        let [ten_cells, ten_auto, ten_cross] = lag_sums(&ten_records, last_frame, lag);

        assert_eq!(eight_cells, ten_cells);
        assert!((eight_auto / ten_auto - 1.0).abs() < 0.02, "lag {lag}");
        assert!((eight_cross - ten_cross).abs() < 0.02 * ten_auto, "lag {lag}");
    }
}

#[test]
fn the_first_frame_of_a_stream_records_nothing() {
    let frames = static_frames(3);

    let chunks = chunks_of(&frames);

    let first_record = &chunks[0].frame_records[..FRAME_RECORD_LEN];
    assert!(first_record.iter().all(|&value| value == 0.0));
}

#[test]
fn each_lag_starts_once_the_stream_is_long_enough() {
    let frames = static_frames(PERSISTENCE_LAGS as u32 + 2);

    let chunks = chunks_of(&frames);

    let records = all_records(&chunks);
    for lag in 1..=PERSISTENCE_LAGS {
        for frame in 0..lag {
            let sums = lag_sums(&records, frame, lag);
            assert_eq!(sums, [0.0; LAG_RECORD_LEN], "lag {lag}");
        }

        let [cells, auto_sum, cross_sum] = lag_sums(&records, lag, lag);
        assert_eq!(cells, CELLS as f64, "lag {lag}");
        assert!(auto_sum > 0.0);
        assert!((cross_sum / auto_sum - 1.0).abs() < 1e-3);
    }
}

#[test]
fn a_new_stream_never_compares_with_the_old_one() {
    let client = make_client();
    let geometry = geometry();
    let mut export = GrainExport::new(&client, geometry, LUMA_PASS, true).expect("export");
    let first_stream = static_frames(5);
    let second_stream = static_frames(3);
    let flat = flat_output();
    let outputs = vec![flat; first_stream.len()];

    measure_stream(&client, &mut export, &first_stream, &outputs);
    export.reset_stream();
    measure_stream(&client, &mut export, &second_stream, &outputs);

    let chunks = export.drain(&client).expect("drain");
    assert_eq!(chunks.len(), 2);

    let second_records = &chunks[1].frame_records;
    let first_record = &second_records[..FRAME_RECORD_LEN];
    let [lag_two_cells, _, _] = lag_sums(second_records, 2, 2);
    let lag_three = lag_sums(second_records, 2, 3);
    assert!(first_record.iter().all(|&value| value == 0.0));
    assert_eq!(lag_two_cells, CELLS as f64);
    assert_eq!(lag_three, [0.0; LAG_RECORD_LEN]);
}

#[test]
fn records_land_at_each_frames_offset_across_a_chunk_boundary() {
    let frames = static_frames(CHUNK_FRAMES + 2);

    let chunks = chunks_of(&frames);

    let lengths: Vec<usize> = chunks.iter().map(|chunk| chunk.frame_records.len()).collect();
    let chunk_records_len = CHUNK_FRAMES as usize * FRAME_RECORD_LEN;
    assert_eq!(lengths, vec![chunk_records_len, 2 * FRAME_RECORD_LEN]);

    let records = all_records(&chunks);
    for frame in 0..frames.len() {
        for lag in 1..=PERSISTENCE_LAGS {
            let [cells, _, _] = lag_sums(&records, frame, lag);
            let wanted = if lag <= frame { CELLS as f64 } else { 0.0 };
            assert_eq!(cells, wanted, "frame {frame} lag {lag}");
        }
    }
}
