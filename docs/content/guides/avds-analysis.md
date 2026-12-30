+++
title = "Analyzing grain with AVDS"
description = "Inspect per-frame film grain strength and temporal persistence from .avds files using synthesize report or Parquet query tools."
weight = 2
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

| Field                        | Type                  | Description                                                                                                                                                                                                                                 |
|------------------------------|-----------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `frame`                      | `integer`             | 0-based output frame index.                                                                                                                                                                                                                 |
| `scene`                      | `integer`             | 0-based scene index in frame order. Matches the scene numbers accepted by `--static-scenes` in `synthesize av1-fgs` and `synthesize av1-apply`.                                                                                             |
| `cells`                      | `integer`             | Number of `8x8` cells contributing to the frame's reading across its neighbouring frame pairs.                                                                                                                                              |
| `strength`                   | `number \| null`      | Luma grain standard deviation on an 8-bit `0` to `255` code scale (`null` when unmeasured or zero).                                                                                                                                         |
| `strength_cb`, `strength_cr` | `number \| null`      | Chroma grain standard deviations on the same 8-bit scale when chroma was denoised (`null` otherwise).                                                                                                                                       |
| `persistence`                | `(number \| null)[8]` | Share of grain unchanged from 1 to 8 frames away (`0` to `1`, or `null` when a lag has too few cells or no grain). Values close to `0` indicate normal random film grain. High values across multiple lags indicate static or frozen grain. |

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
them directly without converting to JSON first. See the [**AVDS File Format reference**](/reference/avds-format) for the
complete footer metadata keys, encodings, and column schema.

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
