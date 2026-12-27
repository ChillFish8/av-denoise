+++
title = "Analyzing grain with AVDS"
weight = 5
sort_by = "weight"
+++

Every `.avds` file written by `NL4D` contains per-frame and per-scene grain measurements stored in Apache Parquet
format. You can inspect them quickly using `av-denoise synthesize report` or query the `.avds` file directly with
standard Parquet tools.

## Generating a JSON Lines report

`av-denoise synthesize report` reads an `.avds` file and writes one JSON object per frame in frame order:

```shell
av-denoise synthesize report --input grain.avds --output report.jsonl
```

Each line in `report.jsonl` has the following structure:

```json
{"frame":0,"scene":0,"cells":1920,"strength":4.12,"strength_cb":1.35,"strength_cr":1.41,"persistence":[0.04,0.02,0.01,0.01,0.0,0.0,0.0,0.0]}
```

### Report fields

| Field | Type | Description |
| --- | --- | --- |
| `frame` | `integer` | 0-based output frame index. |
| `scene` | `integer` | 0-based scene index in frame order. Matches the scene numbers accepted by `--static-scenes` in `synthesize av1-fgs` and `synthesize av1-apply`. |
| `cells` | `integer` | Number of `8x8` cells contributing to the frame's reading across its neighbouring frame pairs. |
| `strength` | `number \| null` | Luma grain standard deviation on an 8-bit `0` to `255` code scale (`null` when unmeasured or zero). |
| `strength_cb`, `strength_cr` | `number \| null` | Chroma grain standard deviations on the same 8-bit scale when chroma was denoised (`null` otherwise). |
| `persistence` | `(number \| null)[8]` | Share of grain unchanged from 1 to 8 frames away (`0` to `1`, or `null` when a lag has too few cells or no grain). Values close to `0` indicate normal random film grain. High values across multiple lags indicate static or frozen grain. |

### Quick inspection with `jq`

Find the average and peak luma grain strength per scene:

```shell
jq -s 'group_by(.scene) | map({
  scene: .[0].scene,
  frames: length,
  avg_strength: ([.[].strength | select(. != null)] | if length > 0 then add / length else 0 end),
  max_strength: ([.[].strength | select(. != null)] | max)
})' report.jsonl
```

Spot scenes with high lag-1 persistence (likely static grain or frozen overlays):

```shell
jq -s 'group_by(.scene) | map({
  scene: .[0].scene,
  frames: length,
  lag1_persistence: ([.[].persistence[0] | select(. != null)] | if length > 0 then add / length else 0 end)
}) | map(select(.lag1_persistence > 0.35))' report.jsonl
```

## Querying `.avds` Parquet files directly

Because `.avds` files are standard Zstd-compressed Apache Parquet files (with one row per output frame), you can query
them directly without converting to JSON first.

### Parquet schema

All measurement columns are nullable and are omitted (`null`) when a plane or group was not measured.

| Column | Type | Description |
| --- | --- | --- |
| `frame` | `UInt64` | 0-based output frame index. |
| `scene` | `UInt64` | 0-based scene index in frame order. |
| `first_of_scene` | `Boolean` | `true` on the first frame of each scene. |
| `frame_sigma` | `Float32` | Per-frame luma noise sigma (normalized `0.0` to `1.0` scale). |
| `luma_curve` | `FixedSizeList<Float32, 5>` | 5-knot luma noise sigma curve at 8-bit luma knots `[0, 64, 128, 192, 255]`. |
| `chroma_sigma` | `FixedSizeList<Float32, 2>` | Per-frame `[Cb, Cr]` noise sigmas. |
| `cb_curve`, `cr_curve` | `FixedSizeList<Float32, 5>` | 5-knot chroma noise sigma curves for Cb and Cr. |
| `frame_calm` | `Float32` | Per-frame motion calm weight used to down-weight high-motion frames. |
| `persistence_cells` | `FixedSizeList<Float64, 8>` | Luma cell counts for temporal persistence lags 1 to 8. |
| `persistence_auto` | `FixedSizeList<Float64, 8>` | Luma autocorrelation sums for lags 1 to 8. |
| `persistence_cross` | `FixedSizeList<Float64, 8>` | Luma cross-correlation sums for lags 1 to 8. |
| `persistence_{cb,cr}_{cells,auto,cross}` | `Float64` | Lag-1 chroma persistence cell count, auto sum, and cross sum for Cb and Cr. |
| `table_lag_sums` | `FixedSizeList<Float32, 736>` | Luma temporal `8x8` autocovariance lag sums (16 strength groups x 46 half-plane lags). |
| `table_pixels` | `FixedSizeList<Float32, 16>` | Accepted luma pixel counts per strength group for `table_lag_sums`. |
| `chroma_table_{cb,cr}_lag_sums` | `FixedSizeList<Float32, 736>` | Chroma temporal `8x8` autocovariance lag sums for Cb and Cr. |
| `chroma_table_{cb,cr}_pixels` | `FixedSizeList<Float32, 16>` | Accepted chroma pixel counts per strength group for Cb and Cr. |
| `spatial_table_lag_sums` | `FixedSizeList<Float32, 736>` | Luma `16x16` spatial AR autocovariance lag sums (16 strength groups x 46 lags). |
| `spatial_table_pixels` | `FixedSizeList<Float32, 16>` | Accepted luma pixel counts per strength group for `spatial_table_lag_sums`. |
| `chroma_spatial_table_{cb,cr}_lag_sums` | `FixedSizeList<Float32, 736>` | Chroma `16x16` spatial AR autocovariance lag sums for Cb and Cr. |
| `chroma_spatial_table_{cb,cr}_pixels` | `FixedSizeList<Float32, 16>` | Accepted chroma pixel counts per strength group for Cb and Cr. |
| `removed_grain_{count,sum,sum_sq}` | `FixedSizeList<Float32, 16>` | Smooth-cell luma removed-grain counts, sums, and squared sums across 16 luma bins. |
| `chroma_removed_grain_{cb,cr}_{count,sum,sum_sq}` | `FixedSizeList<Float32, 16>` | Smooth-cell chroma removed-grain counts, sums, and squared sums across 16 luma bins for Cb and Cr. |

{% <tabs> %}
<!-- tab: DuckDB | icon: terminal -->
```sql
-- Inspect the Parquet schema
DESCRIBE SELECT * FROM read_parquet('grain.avds');

-- Count frames per scene
SELECT
  scene,
  MIN(frame) AS first_frame,
  MAX(frame) AS last_frame,
  COUNT(*) AS frames
FROM read_parquet('grain.avds')
GROUP BY scene
ORDER BY scene;
```

<!-- tab: Python (Polars) | icon: python -->
```python
import polars as pl

df = pl.read_parquet("grain.avds")
print(df.schema)

scenes = (
    df.group_by("scene")
    .agg(
        pl.col("frame").min().alias("first_frame"),
        pl.col("frame").max().alias("last_frame"),
        pl.len().alias("frames"),
    )
    .sort("scene")
)
print(scenes)
```
{% </tabs> %}
