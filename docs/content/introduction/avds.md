+++
title = "AVDS Files"
description = "Learn how .avds Parquet files store per-frame grain statistics exported by NL4D for AV1 Film Grain Synthesis and noise analysis."
weight = 4
sort_by = "weight"
+++

An `.avds` (AV-Denoise Stats) file is a compact Apache Parquet file that records the grain and noise removed from your
video during an `NL4D` denoising pass.

## Why AVDS files exist

When `NL4D` cleans a video, it already measures the noise structure of every frame and scene. Exporting an `.avds` file
saves those per-frame measurements alongside the denoised output at minimal extra cost, including grain intensity,
luma-dependent strength curves, spatial texture, and temporal behavior.

This unlocks two main workflows:

- **AV1 Film Grain Synthesis (FGS)**. Film grain is expensive for video encoders to compress. By denoising the source
  with `NL4D`, encoding the clean video, and re-applying matching grain from the `.avds` file, you can preserve the
  original film look at a much lower bitrate.
- **Grain analysis and inspection**. Because `.avds` files are standard Parquet, you can inspect them with
  `av-denoise synthesize report` or query them directly using tools like DuckDB, Polars, or Pandas.

## Exporting an AVDS file

AVDS export is supported by `NL4D` whenever luma denoising is enabled (`luma` or `luma,chroma`).

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --export-avds grain.avds
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, avds="grain.avds")
```
{% </tabs> %}

{% <callout type="note"> %}
In VapourSynth, the `.avds` data is streamed to a temporary file in the destination directory and moved into place once
every frame of the clip has been rendered. Constant frame rate input is required.
{% </callout> %}

## What you can do with an AVDS file

Once you have a `.avds` file, the `synthesize` subcommand turns those measurements into grain tables, grained AV1
bitstreams, or reports:

```shell
# Generate an AV1 filmgrn1 table from the measured grain
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl

# Apply AV1 film grain directly to an encoded AV1 IVF bitstream
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf

# Export per-frame grain statistics as JSON Lines
av-denoise synthesize report --input grain.avds --output report.jsonl
```

For full walkthroughs and tuning options, see the [**AV1 Film Grain Synthesis guide**](/guides/av1-fgs-avds) and the
[**AVDS Analysis guide**](/guides/avds-analysis).
