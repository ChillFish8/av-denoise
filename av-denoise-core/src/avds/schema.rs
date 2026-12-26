use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder};
use parquet::schema::types::ColumnPath;

use crate::grain::consts::{
    AUTOCOV_LEN,
    CHROMA_LAGS,
    CHROMA_PLANES,
    CHROMA_RECORD_LEN,
    CHROMA_SIGMA_LEN,
    CURVE_KNOTS,
    FRAME_RECORD_LEN,
    FRAME_REMOVED_LEN,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    LAG_RECORD_LEN,
    LUMA_SIGMA_LEN,
    PERSISTENCE_LAGS,
    REMOVED_BIN_WORDS,
    REMOVED_BINS,
    STRENGTH_GROUPS,
};

pub(super) const FRAME_COLUMN: &str = "frame";
pub(super) const SCENE_COLUMN: &str = "scene";
pub(super) const FIRST_OF_SCENE_COLUMN: &str = "first_of_scene";

/// The name of a list column's values inside the Parquet schema.
const LIST_ITEM: &str = "item";
/// Frames per row group.
const ROW_GROUP_FRAMES: usize = 1024;
const ZSTD_LEVEL: i32 = 3;

/// A group of columns that is measured or not as a whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AvdsGroup {
    /// The luma table statistics, [AvdsFrame::table](crate::avds::AvdsFrame::table).
    Table,
    /// The chroma table statistics,
    /// [AvdsFrame::chroma_table](crate::avds::AvdsFrame::chroma_table).
    ChromaTable,
    /// The luma persistence sums, [AvdsFrame::persistence](crate::avds::AvdsFrame::persistence).
    Persistence,
    /// The chroma persistence sums,
    /// [AvdsFrame::chroma_persistence](crate::avds::AvdsFrame::chroma_persistence).
    ChromaPersistence,
    /// The luma frame sigma and 5-knot luma curve,
    /// [AvdsFrame::frame_sigma](crate::avds::AvdsFrame::frame_sigma).
    FrameSigma,
    /// The chroma frame sigmas and 5-knot Cb/Cr curves,
    /// [AvdsFrame::chroma_sigma](crate::avds::AvdsFrame::chroma_sigma).
    ChromaSigma,
    /// The luma frame motion calm weight,
    /// [AvdsFrame::frame_calm](crate::avds::AvdsFrame::frame_calm).
    FrameCalm,
    /// The luma smooth-cell removed-grain bin sums,
    /// [AvdsFrame::removed_grain](crate::avds::AvdsFrame::removed_grain).
    RemovedGrain,
    /// The chroma smooth-cell removed-grain bin sums,
    /// [AvdsFrame::chroma_removed_grain](crate::avds::AvdsFrame::chroma_removed_grain).
    ChromaRemovedGrain,
    /// The luma `16x16` spatial AR table statistics,
    /// [AvdsFrame::spatial_table](crate::avds::AvdsFrame::spatial_table).
    SpatialTable,
    /// The chroma `16x16` spatial AR table statistics,
    /// [AvdsFrame::chroma_spatial_table](crate::avds::AvdsFrame::chroma_spatial_table).
    ChromaSpatialTable,
}

/// How a column stores its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Value {
    Float,
    Double,
}

/// One measurement column of the file.
#[derive(Debug, Clone)]
pub(super) struct Column {
    pub name: String,
    pub group: AvdsGroup,
    pub value: Value,
    /// The positions in the group's values of each of the column's values, in order.
    pub indices: Vec<usize>,
    /// Whether the column is a fixed-size list rather than a single number.
    pub list: bool,
}

impl AvdsGroup {
    /// Every group, in file order.
    pub const ALL: [AvdsGroup; 11] = [
        AvdsGroup::Table,
        AvdsGroup::ChromaTable,
        AvdsGroup::Persistence,
        AvdsGroup::ChromaPersistence,
        AvdsGroup::FrameSigma,
        AvdsGroup::ChromaSigma,
        AvdsGroup::FrameCalm,
        AvdsGroup::RemovedGrain,
        AvdsGroup::ChromaRemovedGrain,
        AvdsGroup::SpatialTable,
        AvdsGroup::ChromaSpatialTable,
    ];

    /// Whether this group was added in `.avds` v2.1 and may be wholly absent in legacy v2.0 files.
    pub(super) fn is_optional_v2(self) -> bool {
        matches!(
            self,
            AvdsGroup::FrameCalm
                | AvdsGroup::RemovedGrain
                | AvdsGroup::ChromaRemovedGrain
                | AvdsGroup::SpatialTable
                | AvdsGroup::ChromaSpatialTable
        )
    }

    /// Values in one frame of the group.
    pub(super) fn len(self) -> usize {
        match self {
            AvdsGroup::Table | AvdsGroup::SpatialTable => FRAME_TABLE_LEN,
            AvdsGroup::ChromaTable | AvdsGroup::ChromaSpatialTable => CHROMA_PLANES * FRAME_TABLE_LEN,
            AvdsGroup::Persistence => FRAME_RECORD_LEN,
            AvdsGroup::ChromaPersistence => CHROMA_RECORD_LEN,
            AvdsGroup::FrameSigma => LUMA_SIGMA_LEN,
            AvdsGroup::ChromaSigma => CHROMA_SIGMA_LEN,
            AvdsGroup::FrameCalm => 1,
            AvdsGroup::RemovedGrain => FRAME_REMOVED_LEN,
            AvdsGroup::ChromaRemovedGrain => CHROMA_PLANES * FRAME_REMOVED_LEN,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            AvdsGroup::Table => "table statistics",
            AvdsGroup::ChromaTable => "chroma table statistics",
            AvdsGroup::Persistence => "persistence",
            AvdsGroup::ChromaPersistence => "chroma persistence",
            AvdsGroup::FrameSigma => "frame sigma",
            AvdsGroup::ChromaSigma => "chroma sigma",
            AvdsGroup::FrameCalm => "frame calm weight",
            AvdsGroup::RemovedGrain => "removed grain",
            AvdsGroup::ChromaRemovedGrain => "chroma removed grain",
            AvdsGroup::SpatialTable => "spatial table statistics",
            AvdsGroup::ChromaSpatialTable => "chroma spatial table statistics",
        }
    }
}

impl Column {
    fn new(name: impl Into<String>, group: AvdsGroup, value: Value, indices: Vec<usize>) -> Self {
        let name = name.into();
        let list = indices.len() > 1;

        Self {
            name,
            group,
            value,
            indices,
            list,
        }
    }

    /// A column of `len` values in a row from `start` of the group's values.
    fn span(name: impl Into<String>, group: AvdsGroup, value: Value, start: usize, len: usize) -> Self {
        let indices = (start..start + len).collect();

        Self::new(name, group, value, indices)
    }

    /// The Parquet path of the column's values, which sit under `list.item` in a list.
    pub(super) fn path(&self) -> ColumnPath {
        if !self.list {
            return ColumnPath::from(self.name.as_str());
        }

        let name = self.name.clone();
        let list = "list".to_owned();
        let item = LIST_ITEM.to_owned();
        let parts = vec![name, list, item];

        ColumnPath::new(parts)
    }

    pub(super) fn item_type(&self) -> DataType {
        match self.value {
            Value::Float => DataType::Float32,
            Value::Double => DataType::Float64,
        }
    }

    pub(super) fn data_type(&self) -> DataType {
        let item_type = self.item_type();
        if !self.list {
            return item_type;
        }

        let item = list_item(item_type);
        let size = self.indices.len() as i32;

        DataType::FixedSizeList(item, size)
    }
}

/// The non-null field of a list column's values.
pub(super) fn list_item(item_type: DataType) -> Arc<Field> {
    let field = Field::new(LIST_ITEM, item_type, false);

    Arc::new(field)
}

/// Every measurement column, grouped and in file order.
pub(super) fn columns() -> Vec<Column> {
    let mut columns = table_columns();
    columns.extend(chroma_table_columns());
    columns.extend(persistence_columns());
    columns.extend(chroma_persistence_columns());
    columns.extend(frame_sigma_columns());
    columns.extend(chroma_sigma_columns());
    columns.extend(frame_calm_columns());
    columns.extend(removed_grain_columns());
    columns.extend(chroma_removed_grain_columns());
    columns.extend(spatial_table_columns());
    columns.extend(chroma_spatial_table_columns());

    columns
}

/// The table columns of luma.
fn table_columns() -> Vec<Column> {
    table_plane_columns(AvdsGroup::Table, "table", 0)
}

/// The table columns of Cb then Cr.
fn chroma_table_columns() -> Vec<Column> {
    let planes = ["cb", "cr"];
    let mut columns = Vec::new();
    for (plane_index, plane) in planes.into_iter().enumerate() {
        let prefix = format!("chroma_table_{plane}");
        let plane_columns =
            table_plane_columns(AvdsGroup::ChromaTable, &prefix, plane_index * FRAME_TABLE_LEN);
        columns.extend(plane_columns);
    }

    columns
}

/// Each strength group's lag sums and pixel count.
///
/// The plane's table starts `table_start` values into the group's values.
fn table_plane_columns(group: AvdsGroup, prefix: &str, table_start: usize) -> Vec<Column> {
    let mut lag_sums = Vec::with_capacity(STRENGTH_GROUPS * LAG_COUNT);
    let mut pixels = Vec::with_capacity(STRENGTH_GROUPS);
    for strength_group in 0..STRENGTH_GROUPS {
        let record_start = table_start + strength_group * AUTOCOV_LEN;
        lag_sums.extend(record_start..record_start + LAG_COUNT);
        pixels.push(record_start + LAG_COUNT);
    }

    let lag_sums_name = format!("{prefix}_lag_sums");
    let pixels_name = format!("{prefix}_pixels");

    let lag_sums = Column::new(lag_sums_name, group, Value::Float, lag_sums);
    let pixels = Column::new(pixels_name, group, Value::Float, pixels);

    vec![lag_sums, pixels]
}

/// Each lag's cell count, auto sum and cross sum, as lists over the lags.
fn persistence_columns() -> Vec<Column> {
    let parts = ["cells", "auto", "cross"];

    let mut columns = Vec::with_capacity(parts.len());
    for (part_index, part) in parts.into_iter().enumerate() {
        let indices = (0..PERSISTENCE_LAGS)
            .map(|lag_index| lag_index * LAG_RECORD_LEN + part_index)
            .collect();
        let name = format!("persistence_{part}");
        let column = Column::new(name, AvdsGroup::Persistence, Value::Double, indices);
        columns.push(column);
    }

    columns
}

/// The lag-1 cell count, auto sum and cross sum of Cb and of Cr.
fn chroma_persistence_columns() -> Vec<Column> {
    let planes = ["cb", "cr"];
    let parts = ["cells", "auto", "cross"];
    let plane_len = CHROMA_LAGS * LAG_RECORD_LEN;

    let mut columns = Vec::with_capacity(planes.len() * parts.len());
    for (plane_index, plane) in planes.into_iter().enumerate() {
        for (part_index, part) in parts.into_iter().enumerate() {
            let name = format!("persistence_{plane}_{part}");
            let start = plane_index * plane_len + part_index;
            let column = Column::span(name, AvdsGroup::ChromaPersistence, Value::Double, start, 1);
            columns.push(column);
        }
    }

    columns
}

/// The luma frame sigma and 5-knot luma curve.
fn frame_sigma_columns() -> Vec<Column> {
    let sigma = Column::span("frame_sigma", AvdsGroup::FrameSigma, Value::Float, 0, 1);
    let curve = Column::span("luma_curve", AvdsGroup::FrameSigma, Value::Float, 1, CURVE_KNOTS);

    vec![sigma, curve]
}

/// The Cb/Cr frame sigmas and their 5-knot curves.
fn chroma_sigma_columns() -> Vec<Column> {
    let sigma = Column::span(
        "chroma_sigma",
        AvdsGroup::ChromaSigma,
        Value::Float,
        0,
        CHROMA_PLANES,
    );
    let cb_curve = Column::span(
        "cb_curve",
        AvdsGroup::ChromaSigma,
        Value::Float,
        CHROMA_PLANES,
        CURVE_KNOTS,
    );
    let cr_curve = Column::span(
        "cr_curve",
        AvdsGroup::ChromaSigma,
        Value::Float,
        CHROMA_PLANES + CURVE_KNOTS,
        CURVE_KNOTS,
    );

    vec![sigma, cb_curve, cr_curve]
}

/// The per-frame motion calm weight.
fn frame_calm_columns() -> Vec<Column> {
    vec![Column::span(
        "frame_calm",
        AvdsGroup::FrameCalm,
        Value::Float,
        0,
        1,
    )]
}

/// Smooth-cell removed-grain bin sums for one plane.
fn removed_plane_columns(group: AvdsGroup, prefix: &str, plane_start: usize) -> Vec<Column> {
    let parts = ["count", "sum", "sum_sq"];
    let mut columns = Vec::with_capacity(parts.len());
    for (part_index, part) in parts.into_iter().enumerate() {
        let indices = (0..REMOVED_BINS)
            .map(|bin| plane_start + bin * REMOVED_BIN_WORDS + part_index)
            .collect();
        let name = format!("{prefix}_{part}");
        columns.push(Column::new(name, group, Value::Float, indices));
    }

    columns
}

/// Smooth-cell removed-grain columns of luma.
fn removed_grain_columns() -> Vec<Column> {
    removed_plane_columns(AvdsGroup::RemovedGrain, "removed_grain", 0)
}

/// Smooth-cell removed-grain columns of Cb then Cr.
fn chroma_removed_grain_columns() -> Vec<Column> {
    let planes = ["cb", "cr"];
    let mut columns = Vec::new();
    for (plane_index, plane) in planes.into_iter().enumerate() {
        let prefix = format!("chroma_removed_grain_{plane}");
        let plane_columns = removed_plane_columns(
            AvdsGroup::ChromaRemovedGrain,
            &prefix,
            plane_index * FRAME_REMOVED_LEN,
        );
        columns.extend(plane_columns);
    }

    columns
}

/// The `16x16` spatial AR table columns of luma.
fn spatial_table_columns() -> Vec<Column> {
    table_plane_columns(AvdsGroup::SpatialTable, "spatial_table", 0)
}

/// The `16x16` spatial AR table columns of Cb then Cr.
fn chroma_spatial_table_columns() -> Vec<Column> {
    let planes = ["cb", "cr"];
    let mut columns = Vec::new();
    for (plane_index, plane) in planes.into_iter().enumerate() {
        let prefix = format!("chroma_spatial_table_{plane}");
        let plane_columns = table_plane_columns(
            AvdsGroup::ChromaSpatialTable,
            &prefix,
            plane_index * FRAME_TABLE_LEN,
        );
        columns.extend(plane_columns);
    }

    columns
}

/// The Arrow schema of the identity columns followed by `columns`.
pub(super) fn arrow_schema(columns: &[Column]) -> Schema {
    let frame = Field::new(FRAME_COLUMN, DataType::UInt64, false);
    let scene = Field::new(SCENE_COLUMN, DataType::UInt64, false);
    let first_of_scene = Field::new(FIRST_OF_SCENE_COLUMN, DataType::Boolean, false);

    let mut fields = vec![frame, scene, first_of_scene];

    for column in columns {
        let data_type = column.data_type();
        let field = Field::new(column.name.as_str(), data_type, true);
        fields.push(field);
    }

    Schema::new(fields)
}

/// Zstd compression and an explicit encoding on every column, with `metadata` in the footer.
///
/// Frame and scene indices are delta coded and the scene flag is run-length coded. Floats are
/// byte-stream split.
pub(super) fn writer_properties(columns: &[Column], metadata: Vec<KeyValue>) -> WriterProperties {
    let level = ZstdLevel::try_new(ZSTD_LEVEL).expect("the zstd level is in range");
    let mut builder = WriterProperties::builder()
        .set_compression(Compression::ZSTD(level))
        .set_max_row_group_row_count(Some(ROW_GROUP_FRAMES))
        .set_key_value_metadata(Some(metadata));

    let frame_path = ColumnPath::from(FRAME_COLUMN);
    let scene_path = ColumnPath::from(SCENE_COLUMN);
    let first_path = ColumnPath::from(FIRST_OF_SCENE_COLUMN);
    builder = encoded(builder, frame_path, Encoding::DELTA_BINARY_PACKED);
    builder = encoded(builder, scene_path, Encoding::DELTA_BINARY_PACKED);
    builder = encoded(builder, first_path, Encoding::RLE);

    for column in columns {
        let path = column.path();
        builder = encoded(builder, path, Encoding::BYTE_STREAM_SPLIT);
    }

    builder.build()
}

/// Sets `path` to `encoding` with no dictionary.
fn encoded(
    builder: WriterPropertiesBuilder,
    path: ColumnPath,
    encoding: Encoding,
) -> WriterPropertiesBuilder {
    builder
        .set_column_dictionary_enabled(path.clone(), false)
        .set_column_encoding(path, encoding)
}
