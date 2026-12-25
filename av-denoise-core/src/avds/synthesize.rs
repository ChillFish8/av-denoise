use super::{AvdsFrame, AvdsGroup, AvdsMeta, PlanesMeasured, scenes_from_rows};
use crate::{
    ChromaLayout,
    CpuSeedScorer,
    FitOptions,
    FrameGrain,
    GrainTable,
    MAX_STRENGTH,
    SeedScorer,
    build_table_with_scorer,
    frame_rows,
};

/// The groups [av1_table] reads, for [read_avds_groups](crate::avds::read_avds_groups).
pub const AV1_TABLE_GROUPS: [AvdsGroup; 6] = [
    AvdsGroup::Table,
    AvdsGroup::Persistence,
    AvdsGroup::FrameSigma,
    AvdsGroup::FrameCalm,
    AvdsGroup::RemovedGrain,
    AvdsGroup::SpatialTable,
];

/// The groups [av1_table] reads with chroma grain on, for
/// [read_avds_groups](crate::avds::read_avds_groups).
pub const AV1_CHROMA_TABLE_GROUPS: [AvdsGroup; 10] = [
    AvdsGroup::Table,
    AvdsGroup::ChromaTable,
    AvdsGroup::Persistence,
    AvdsGroup::FrameSigma,
    AvdsGroup::ChromaSigma,
    AvdsGroup::FrameCalm,
    AvdsGroup::RemovedGrain,
    AvdsGroup::ChromaRemovedGrain,
    AvdsGroup::SpatialTable,
    AvdsGroup::ChromaSpatialTable,
];

/// The groups [report_rows] reads, for [read_avds_groups](crate::avds::read_avds_groups).
pub const REPORT_GROUPS: [AvdsGroup; 4] = [
    AvdsGroup::Persistence,
    AvdsGroup::ChromaPersistence,
    AvdsGroup::FrameSigma,
    AvdsGroup::ChromaSigma,
];

/// Why chroma grain cannot be written for the file, `None` when it can.
///
/// Chroma grain needs chroma measured on a 4:2:0 file, with chroma table and chroma sigma rows.
pub fn chroma_unavailable(meta: &AvdsMeta, rows: &[AvdsFrame]) -> Option<String> {
    if meta.planes_measured == PlanesMeasured::Luma {
        return Some("the run did not measure chroma".to_owned());
    }

    if meta.subsampling != ChromaLayout::Yuv420 {
        return Some("chroma grain needs 4:2:0 video".to_owned());
    }

    let has_chroma_table = rows.iter().any(|row| row.chroma_table.is_some());
    if !rows.is_empty() && !has_chroma_table {
        return Some("the file holds no chroma table measurements".to_owned());
    }

    let has_chroma_sigma = rows.iter().any(|row| row.chroma_sigma.is_some());
    if !rows.is_empty() && !has_chroma_sigma {
        return Some("the file holds no chroma sigma measurements".to_owned());
    }

    None
}

/// The AV1 film grain table the rows describe, with the grain mode of every frame.
///
/// Fails when the file's frame rate has a zero part, when the strength is not between 0 and 4,
/// when the bit depth in use is not between 1 and 16, when the fine noise share is not between 0
/// and 1, when the rows hold frames but none of them has the luma table measurements, when a
/// static range is reversed or past the end, or when chroma grain is on and [chroma_unavailable]
/// gives a reason.
pub fn av1_table(
    meta: &AvdsMeta,
    rows: Vec<AvdsFrame>,
    options: &FitOptions,
) -> Result<GrainTable, anyhow::Error> {
    av1_table_with_scorer(meta, rows, options, &mut CpuSeedScorer)
}

/// The AV1 film grain table the rows describe, using `scorer` for 512x512 FFT seed vetting.
pub fn av1_table_with_scorer(
    meta: &AvdsMeta,
    rows: Vec<AvdsFrame>,
    options: &FitOptions,
    scorer: &mut dyn SeedScorer,
) -> Result<GrainTable, anyhow::Error> {
    let (numerator, denominator) = meta.frame_rate;
    if numerator == 0 || denominator == 0 {
        anyhow::bail!("the grain data file's frame rate {numerator}/{denominator} is not valid");
    }

    let strength = options.strength;
    if !(0.0..=MAX_STRENGTH).contains(&strength) {
        anyhow::bail!("the grain strength {strength} is not between 0 and {MAX_STRENGTH}");
    }

    let bit_depth = options.bit_depth.or(meta.bit_depth);
    if let Some(depth) = bit_depth
        && !(1..=16).contains(&depth)
    {
        anyhow::bail!("the bit depth {depth} is not between 1 and 16");
    }

    let fine_noise = options.fine_noise;
    if !(0.0..=1.0).contains(&fine_noise) {
        anyhow::bail!("the fine noise share {fine_noise} is not between 0 and 1");
    }

    let has_table = rows.iter().any(|row| row.table.is_some());
    if !rows.is_empty() && !has_table {
        anyhow::bail!("the grain data file holds no luma table measurements");
    }

    if options.chroma {
        let unavailable = chroma_unavailable(meta, &rows);
        if let Some(reason) = unavailable {
            anyhow::bail!("chroma grain cannot be written, {reason}");
        }
    }

    let scenes = scenes_from_rows(rows);
    let depth_options = FitOptions {
        bit_depth,
        ..options.clone()
    };

    build_table_with_scorer(&scenes, meta.frame_rate, &depth_options, scorer)
}

/// The per-frame grain report the rows describe.
pub fn report_rows(rows: Vec<AvdsFrame>) -> Vec<FrameGrain> {
    let scenes = scenes_from_rows(rows);

    frame_rows(&scenes)
}
