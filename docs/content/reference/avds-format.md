+++
title = "AVDS File Format"
description = "Technical specification of the .avds v2.1 Apache Parquet file format, compression layout, metadata, and per-frame grain measurement columns."
weight = 8
sort_by = "weight"
+++

Every `.avds` file written by `NL4D` is a standard Apache Parquet file storing per-frame grain measurements in frame
order, starting at frame `0`. Any Parquet reader such as DuckDB, Polars, or PyArrow can open it directly.

## Storage Layout

- **Format version:** `2.1` (readers accept any `2.x` file).
- **Compression:** Zstd level `3` across all columns.
- **Row groups:** Up to `1024` frames per row group (`ROW_GROUP_FRAMES = 1024`).
- **Encodings:** Dictionary encoding is disabled on every column. The `frame` and `scene` identity columns use
  `DELTA_BINARY_PACKED`, `first_of_scene` uses `RLE`, and every `Float32` and `Float64` measurement column (including
  list elements under `list.item`) uses `BYTE_STREAM_SPLIT`.

## File Metadata

Run-level properties are stored as key-value metadata pairs in the Parquet footer. All values are UTF-8 strings.

| Key               | Format                  | Description                                                                                    |
|-------------------|-------------------------|------------------------------------------------------------------------------------------------|
| `avds.version`    | `string`                | File format version stamped by the writer (currently `2.1`). Readers accept any `2.x` version. |
| `avds.writer`     | `string`                | Program and version that wrote the file (for example, `av-denoise 0.6.1`).                     |
| `frame_rate`      | `numerator/denominator` | Output frame rate as an integer ratio (for example, `24000/1001`).                             |
| `width`           | `u32`                   | Output luma frame width in pixels.                                                             |
| `height`          | `u32`                   | Output luma frame height in pixels.                                                            |
| `bit_depth`       | `u32` (optional)        | Integer bit depth of the measured source video. Omitted for floating-point sources.            |
| `subsampling`     | `string`                | Chroma subsampling layout: `400` (grayscale), `420`, `422`, or `444`.                          |
| `chroma_siting`   | `string`                | Chroma sample position: `left`, `center`, `top_left`, or `unknown`.                            |
| `frames`          | `u64`                   | Total number of frame rows written to the file.                                                |
| `planes_measured` | `string`                | Planes measured during the run: `luma` or `luma,chroma`.                                       |

## Parquet Schema

Each row represents one output frame. The three identity columns (`frame`, `scene`, and `first_of_scene`) are non-null.
All measurement columns are nullable and are `null` on frames where a plane or measurement group was not recorded.
Inside fixed-size list columns, the inner `item` elements are non-null.

Columns introduced in format version `2.1` (`frame_calm`, `removed_grain_*`, `chroma_removed_grain_*`,
`spatial_table_*`, and `chroma_spatial_table_*`) may be absent in legacy `2.0` files.

| Column                                            | Arrow Type                    | Description                                                                                        |
|---------------------------------------------------|-------------------------------|----------------------------------------------------------------------------------------------------|
| `frame`                                           | `UInt64`                      | 0-based output frame index (non-null).                                                             |
| `scene`                                           | `UInt64`                      | 0-based scene index in frame order (non-null).                                                     |
| `first_of_scene`                                  | `Boolean`                     | `true` on the first frame of each scene (non-null).                                                |
| `table_lag_sums`                                  | `FixedSizeList<Float32, 736>` | Luma temporal `8x8` autocovariance lag sums (16 strength groups x 46 half-plane lags).             |
| `table_pixels`                                    | `FixedSizeList<Float32, 16>`  | Accepted luma pixel counts per strength group for `table_lag_sums`.                                |
| `chroma_table_{cb,cr}_lag_sums`                   | `FixedSizeList<Float32, 736>` | Chroma temporal `8x8` autocovariance lag sums for Cb and Cr.                                       |
| `chroma_table_{cb,cr}_pixels`                     | `FixedSizeList<Float32, 16>`  | Accepted chroma pixel counts per strength group for Cb and Cr.                                     |
| `persistence_cells`                               | `FixedSizeList<Float64, 8>`   | Luma cell counts for temporal persistence lags 1 to 8.                                             |
| `persistence_auto`                                | `FixedSizeList<Float64, 8>`   | Luma autocorrelation sums for lags 1 to 8.                                                         |
| `persistence_cross`                               | `FixedSizeList<Float64, 8>`   | Luma cross-correlation sums for lags 1 to 8.                                                       |
| `persistence_{cb,cr}_{cells,auto,cross}`          | `Float64`                     | Lag-1 chroma persistence cell count, autocorrelation sum, and cross-correlation sum for Cb and Cr. |
| `frame_sigma`                                     | `Float32`                     | Per-frame luma noise sigma on a normalized `0.0` to `1.0` scale.                                   |
| `luma_curve`                                      | `FixedSizeList<Float32, 5>`   | 5-knot luma noise sigma curve at 8-bit luma knots `[0, 64, 128, 192, 255]`.                        |
| `chroma_sigma`                                    | `FixedSizeList<Float32, 2>`   | Per-frame `[Cb, Cr]` noise sigmas.                                                                 |
| `cb_curve`, `cr_curve`                            | `FixedSizeList<Float32, 5>`   | 5-knot chroma noise sigma curves for Cb and Cr.                                                    |
| `frame_calm`                                      | `Float32`                     | Per-frame motion calm weight in `0.0` to `1.0` used to down-weight high-motion frames.             |
| `removed_grain_{count,sum,sum_sq}`                | `FixedSizeList<Float32, 16>`  | Smooth-cell luma removed-grain counts, sums, and squared sums across 16 luma bins.                 |
| `chroma_removed_grain_{cb,cr}_{count,sum,sum_sq}` | `FixedSizeList<Float32, 16>`  | Smooth-cell chroma removed-grain counts, sums, and squared sums across 16 luma bins for Cb and Cr. |
| `spatial_table_lag_sums`                          | `FixedSizeList<Float32, 736>` | Luma `16x16` spatial AR autocovariance lag sums (16 strength groups x 46 half-plane lags).         |
| `spatial_table_pixels`                            | `FixedSizeList<Float32, 16>`  | Accepted luma pixel counts per strength group for `spatial_table_lag_sums`.                        |
| `chroma_spatial_table_{cb,cr}_lag_sums`           | `FixedSizeList<Float32, 736>` | Chroma `16x16` spatial AR autocovariance lag sums for Cb and Cr.                                   |
| `chroma_spatial_table_{cb,cr}_pixels`             | `FixedSizeList<Float32, 16>`  | Accepted chroma pixel counts per strength group for Cb and Cr.                                     |
