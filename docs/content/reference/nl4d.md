+++
title = "NL4D"
description = "Complete parameter reference for the `av-denoise nl4d` CLI subcommand and vsavd.Nl4d VapourSynth video denoising filter."
weight = 1
sort_by = "weight"
+++

Complete parameter reference for the `nl4d` CLI subcommand and `vsavd.Nl4d` VapourSynth filter.

## Parameters

### Lambda HT Scale

_Defaults to `1.0`_<br/>
_Supports values between `0.1` and `10.0`._<br/>
_Supports independent luma/chroma adjustment._

Multiplies the hard-threshold value in effect for each plane. Higher values remove more noise at the cost of fine
detail. Lower values keep more residual grain in exchange for better detail retention.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
# Both planes
av-denoise nl4d -i my-video.mkv --lambda-ht-scale 0.8

# Per-plane overrides (replaces --lambda-ht-scale for that plane)
av-denoise nl4d -i my-video.mkv \
  --luma-lambda-ht-scale 0.8 \
  --chroma-lambda-ht-scale 0.9
```

<!-- tab: VapourSynth | icon: python -->
```python
# Both planes
clip = vsavd.Nl4d(clip, lambda_ht_scale=0.8)

# Per-plane overrides (replaces lambda_ht_scale for that plane)
clip = vsavd.Nl4d(
    clip,
    luma_lambda_ht_scale=0.8,
    chroma_lambda_ht_scale=0.9,
)
```
{% </tabs> %}

### Stabilize Strength

_Defaults to `off`_<br/>
_Supports `off`, integers `1` to `10`, or named aliases `verylow` (`2`), `low` (`4`), `medium` (`6`), `high` (`8`), `veryhigh` (`10`)._<br/>
_Supports independent luma/chroma adjustment._

Enables post-denoising temporal stabilization across neighbouring frames to slow down leftover grain flicker and
improve downstream encoder efficiency.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
# Both planes
av-denoise nl4d -i my-video.mkv --stabilize-strength low

# Per-plane overrides
av-denoise nl4d -i my-video.mkv \
  --luma-stabilize-strength low \
  --chroma-stabilize-strength medium
```

<!-- tab: VapourSynth | icon: python -->
```python
# Both planes
clip = vsavd.Nl4d(clip, stabilize_strength="low")

# Per-plane overrides
clip = vsavd.Nl4d(
    clip,
    luma_stabilize_strength="low",
    chroma_stabilize_strength="medium",
)
```
{% </tabs> %}

### Stabilize Smoothing

_Defaults to `off`_<br/>
_Supports `off`, integers `0` to `10`, or named aliases `verylow` (`2`), `low` (`4`), `medium` (`6`), `high` (`8`), `veryhigh` (`10`)._<br/>
_Supports independent luma/chroma adjustment. Requires stabilization strength to be enabled on that plane._

Relaxes temporal stabilization detail protection toward confidence-weighted temporal averaging for deeper cleanup of
residual grain on live-action footage while keeping cut, occlusion, flash, and moving-edge protection intact.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
# Both planes
av-denoise nl4d -i my-video.mkv \
  --stabilize-strength medium \
  --stabilize-smoothing high

# Per-plane overrides
av-denoise nl4d -i my-video.mkv \
  --stabilize-strength medium \
  --luma-stabilize-smoothing medium \
  --chroma-stabilize-smoothing high
```

<!-- tab: VapourSynth | icon: python -->
```python
# Both planes
clip = vsavd.Nl4d(
    clip,
    stabilize_strength="medium",
    stabilize_smoothing="high",
)

# Per-plane overrides
clip = vsavd.Nl4d(
    clip,
    stabilize_strength="medium",
    luma_stabilize_smoothing="medium",
    chroma_stabilize_smoothing="high",
)
```
{% </tabs> %}

### Export AVDS

_Defaults to unset_<br/>
_Requires luma denoising (`luma` or `luma,chroma`)._

Writes per-frame grain measurements to an `.avds` Parquet file for AV1 film grain synthesis or grain analysis. In
VapourSynth, the file is streamed to a temporary file in the destination directory and moved into place once all frames
are rendered, and constant frame rate input is required.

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

## General Options

Options shared by both the CLI binary and the VapourSynth plugin.

### Preset

_Defaults to `base`_<br/>
_Supports `base` only._<br/>
_Environment variable: `AVD_PRESET`_

Selects the NL4D configuration preset.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --preset base
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, preset="base")
```
{% </tabs> %}

### Channel Mode

_Defaults to `luma,chroma`_<br/>
_Environment variable: `AVD_CHANNEL_MODE`_

Selects which planes to denoise (`luma`, `chroma`, or `luma,chroma`). Unselected planes pass through untouched.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --channel-mode luma
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, channel_mode="luma")
# Lists are also accepted
clip = vsavd.Nl4d(clip, channel_mode=["luma", "chroma"])
```
{% </tabs> %}

### Accelerators

_Defaults to platform default_<br/>
_Environment variable: `AVD_ACCELERATORS`_

Ordered list of GPU backends to try (such as `vulkan` or `metal`). The first backend that initialises is used.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --accelerators vulkan
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, accelerators=["vulkan"])
```
{% </tabs> %}

### Device

_Defaults to `default`_<br/>
_Environment variable: `AVD_DEVICE`_

Selects which compute device to use on the active backend (`default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]`,
or `cpu`).

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --device discrete:0
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, device="discrete:0")
```
{% </tabs> %}

### Tune

_Defaults to `auto`_<br/>
_Environment variable: `AV_DENOISE_TUNE` (overrides flag/argument)_

Controls per-device kernel autotuning (`auto`, `cached`, or `off`).

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --tune cached
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, tune="cached")
```
{% </tabs> %}

### Deterministic

_Defaults to `false`_

Runs only kernels whose output is bit-identical to the untuned baseline kernels.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --deterministic
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, deterministic=True)
```
{% </tabs> %}

## CLI-Only Options

Options that apply only when running the `av-denoise` binary.

### Input

_Required_

Source video path (decoded via BestSource), `-` or `pipe:0` for stdin Y4M, or `pipe:N` (`N >= 3`) for an inherited file
descriptor.

```shell
av-denoise nl4d -i my-video.mkv
```

### Workers

_Defaults to `1` on 4K inputs or GPUs with 4 GiB or less of memory, and `2` otherwise_

Number of scenes cleaned in parallel. Higher values trade GPU memory for throughput.

```shell
av-denoise nl4d -i my-video.mkv --workers 2
```

### Frame Budget

_Defaults to `1 GiB` on GPUs with 8 GiB or less of memory, and `1.5 GiB` otherwise_

Maximum memory occupied by frames in flight (accepts sizes like `8GB`, `4.5GiB`, `512MB`, or plain bytes).

```shell
av-denoise nl4d -i my-video.mkv --frame-budget 2GiB
```

### Shared Device

_Defaults to `false`_

Forces every worker onto one shared GPU device on single-queue GPUs, saving about 30 MiB of GPU memory per extra worker.

```shell
av-denoise nl4d -i my-video.mkv --shared-device
```

### No Index Cache

_Defaults to `false`_

Prevents reading or writing a BestSource index file beside the input video.

```shell
av-denoise nl4d -i my-video.mkv --no-index-cache
```

### Progress

_Defaults to `auto`_<br/>
_Environment variable: `AVD_PROGRESS`_

Controls terminal progress display (`auto`, `on`, or `off`).

```shell
av-denoise nl4d -i my-video.mkv --progress on
```

### Timing Report

_Defaults to `false`_

Prints per-plane GPU and host timing statistics to stderr at the end of the run.

```shell
av-denoise nl4d -i my-video.mkv --timing-report
```

## Advanced Parameters

{% <collapse title="Advanced Parameters" id="nl4d-advanced-parameters"> %}
{% <callout type="caution" title="Do not touch these parameters"> %}
These parameters are hidden from the default CLI help on purpose and exist for internal development and debugging.
**Do not adjust them.** If you change any of these parameters and file a bug report saying `av-denoise` is not working
properly, your issue will be closed without investigation.
{% </callout> %}

### Temporal Radius

_Defaults to `2`_<br/>
_Supports values between `1` and `8`._

Number of neighbouring frames searched on each side. Resets at every scene cut.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --temporal-radius 3
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, temporal_radius=3)
```
{% </tabs> %}

### Spatial Radius

_Defaults to `9`_<br/>
_Supports values between `1` and `16`._

Half-width of the centre-frame spatial candidate window, covering `(2 * radius + 1)^2` positions.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --spatial-radius 6
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, spatial_radius=6)
```
{% </tabs> %}

### Lambda HT

_Defaults to per-plane calibrated values_<br/>
_Supports independent luma/chroma adjustment._

Pins the absolute hard-threshold value instead of using the separate calibrated luma and chroma defaults.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --lambda-ht 2.7

# Per-plane overrides
av-denoise nl4d -i my-video.mkv \
  --luma-lambda-ht 2.7 \
  --chroma-lambda-ht 2.5
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, lambda_ht=2.7)

# Per-plane overrides
clip = vsavd.Nl4d(
    clip,
    luma_lambda_ht=2.7,
    chroma_lambda_ht=2.5,
)
```
{% </tabs> %}

### Sigma

_Defaults to automatic per-scene measurement_<br/>
_CLI supports values above `0` and at most `255` (8-bit scale). VapourSynth supports normalized values above `0.0` and at most `1.0`._

Pins the source noise level regardless of source bit depth, bypassing automatic noise estimation. The CLI accepts
values on an 8-bit `0` to `255` scale, while VapourSynth takes normalized `0.0` to `1.0` values (for example
`6.0 / 255.0`).

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --sigma 6
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, sigma=6.0 / 255.0)
```
{% </tabs> %}

### Sigma Scale

_Defaults to `1.0`_<br/>
_Supports values greater than `0`._<br/>
_Supports independent luma/chroma adjustment. Ignored when `sigma` is pinned._

Multiplies the automatically measured per-scene noise level.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --sigma-scale 1.1

# Per-plane overrides
av-denoise nl4d -i my-video.mkv \
  --luma-sigma-scale 1.0 \
  --chroma-sigma-scale 1.2
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, sigma_scale=1.1)

# Per-plane overrides
clip = vsavd.Nl4d(
    clip,
    luma_sigma_scale=1.0,
    chroma_sigma_scale=1.2,
)
```
{% </tabs> %}

### Frame Spectrum

_Defaults to enabled (`true`)_

Controls per-frequency frame-spectrum thresholding for grain that pulses from frame to frame.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --no-frame-spectrum
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, frame_spectrum=False)
```
{% </tabs> %}

### Pooled Threshold

_Defaults to enabled (`true`)_

Controls neighbour-pooled frequency thresholding that helps preserve faint texture.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --no-pooled-threshold
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, pooled_threshold=False)
```
{% </tabs> %}

### C Min (CLI Only)

_Defaults to `0.05`_<br/>
_Supports values from `0` to less than `1`._

Motion confidence floor below which a whole neighbour block is skipped rather than scored.

```shell
av-denoise nl4d -i my-video.mkv --c-min 0.05
```

### Kaiser Beta (CLI Only)

_Defaults to `2.0`_<br/>
_Supports values between `0` and `8`._

Kaiser window beta used to taper each filtered patch toward its edges when blending back into the frame. `0` blends
uniformly.

```shell
av-denoise nl4d -i my-video.mkv --kaiser-beta 2.0
```
{% </collapse> %}
