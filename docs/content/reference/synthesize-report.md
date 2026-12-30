+++
title = "Synthesize Report"
description = "Parameter reference and JSON Lines output schema for av-denoise synthesize report, which exports per-frame grain metrics from .avds files."
weight = 6
sort_by = "weight"
+++

Complete parameter reference for the `av-denoise synthesize report` CLI subcommand, which writes a per-frame grain
report as JSON Lines from an `.avds` grain data file. Runs strictly on CPU.

## Parameters

### Input

_Required_<br/>
_Flag: `--input <PATH>`_

Source `.avds` grain data file written by `av-denoise nl4d --export-avds`.

```shell
av-denoise synthesize report --input grain.avds --output report.jsonl
```

### Output

_Required_<br/>
_Flag: `--output <PATH>`_

Destination path for the grain report, written as one JSON object per frame in frame order.

```shell
av-denoise synthesize report --input grain.avds --output report.jsonl
```

## Output Format

Each line in the output file is a standalone JSON object representing one frame:

```json
{"frame":0,"scene":0,"cells":1840,"strength":4.12,"strength_cb":1.85,"strength_cr":1.92,"persistence":[0.14,0.08,0.05,0.04,0.03,0.02,0.02,0.01]}
{"frame":1,"scene":0,"cells":2105,"strength":4.08,"strength_cb":1.81,"strength_cr":1.89,"persistence":[0.15,0.09,0.06,0.04,0.03,0.02,0.02,0.01]}
```

| Field         | Type                    | Description                                                                                                                                                                                                     |
|---------------|-------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `frame`       | `integer`               | Output index of the frame, counting from `0`.                                                                                                                                                                   |
| `scene`       | `integer`               | Position of the frame's scene in frame order, counting from `0`. Matches the scene numbers accepted by `--static-scenes`.                                                                                       |
| `cells`       | `integer`               | Number of 8x8 cells backing the lag-1 reading, counting the pairs on both sides of the frame.                                                                                                                   |
| `strength`    | `number \| null`        | Luma grain standard deviation in 8-bit code values, or `null` when not measured or zero.                                                                                                                        |
| `strength_cb` | `number \| null`        | Cb chroma grain standard deviation in 8-bit code values, or `null` when chroma was not measured or zero.                                                                                                        |
| `strength_cr` | `number \| null`        | Cr chroma grain standard deviation in 8-bit code values, or `null` when chroma was not measured or zero.                                                                                                        |
| `persistence` | `array<number \| null>` | Fixed-length array of 8 values between `0` and `1` giving the share of grain unchanged from 1 to 8 frames away, pooling frames before and after. An entry is `null` when its lag has too few cells or no grain. |
