+++
title = "NLMeans-HQ"
description = "Complete parameter reference for the `av-denoise nlmeans-hq` CLI subcommand and `vsavd.NlmHQ` VapourSynth denoising filter."
weight = 2
sort_by = "weight"
+++

Complete parameter reference for the `nlmeans-hq` CLI subcommand and `vsavd.NlmHQ` VapourSynth filter.

## Parameters

### Preset

_Defaults to `base`_<br/>
_Supports `veryfast`, `fast`, `base`, `slow`, `veryslow`._<br/>
_Environment variable: `AVD_PRESET`_

Sets the speed vs. quality tradeoff by selecting both temporal radius and spatial search radius together.

| Preset     | Temporal Radius    | Search Radius |
|------------|--------------------|---------------|
| `veryfast` | `0` (spatial only) | `2`           |
| `fast`     | `1`                | `2`           |
| `base`     | `2`                | `2`           |
| `slow`     | `4`                | `4`           |
| `veryslow` | `8`                | `4`           |

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --preset slow
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, preset="slow")
```
{% </tabs> %}

### Sigma Scale

_Defaults to `1.0`_<br/>
_Supports values greater than `0`._<br/>
_Supports independent luma/chroma adjustment. Ignored when `sigma` is pinned._

Multiplies the automatically measured per-scene noise level. Affects both patch weighting and the patch-distance noise
floor.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
# Both planes
av-denoise nlmeans-hq -i my-video.mkv --sigma-scale 1.2

# Per-plane overrides
av-denoise nlmeans-hq -i my-video.mkv \
  --luma-sigma-scale 1.1 \
  --chroma-sigma-scale 1.3
```

<!-- tab: VapourSynth | icon: python -->
```python
# Both planes
clip = vsavd.NlmHQ(clip, sigma_scale=1.2)

# Per-plane overrides
clip = vsavd.NlmHQ(
    clip,
    luma_sigma_scale=1.1,
    chroma_sigma_scale=1.3,
)
```
{% </tabs> %}

### Strength

_Defaults to auto-calibrated per plane and temporal radius_<br/>
_Supports values greater than `0`._<br/>
_Supports independent luma/chroma adjustment._

Multiplier applied on top of the measured noise level. Prefer adjusting [Sigma Scale](#sigma-scale) first when
leftover grain survives filtering.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
# Both planes
av-denoise nlmeans-hq -i my-video.mkv --strength 1.0

# Per-plane overrides
av-denoise nlmeans-hq -i my-video.mkv \
  --luma-strength 1.0 \
  --chroma-strength 1.2
```

<!-- tab: VapourSynth | icon: python -->
```python
# Both planes
clip = vsavd.NlmHQ(clip, strength=1.0)

# Per-plane overrides
clip = vsavd.NlmHQ(
    clip,
    luma_strength=1.0,
    chroma_strength=1.2,
)
```
{% </tabs> %}

### Prefilter

_Defaults to `none`_

Reference image pass used when comparing patches. Accepts `none`, `nlm`, `nlm:<strength_scale>`, or
`bilateral:<sigma_s>,<sigma_r>` (for example `bilateral:3.0,0.02`). Costs one extra GPU pass per frame when enabled.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --prefilter nlm
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, prefilter="nlm")
```
{% </tabs> %}

## General Options

Options shared by both the CLI binary and the VapourSynth plugin.

### Channel Mode

_Defaults to `luma,chroma`_<br/>
_Environment variable: `AVD_CHANNEL_MODE`_

Selects which planes to denoise (`luma`, `chroma`, or `luma,chroma`). Unselected planes pass through untouched.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --channel-mode luma
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, channel_mode="luma")
# Lists are also accepted
clip = vsavd.NlmHQ(clip, channel_mode=["luma", "chroma"])
```
{% </tabs> %}

### Accelerators

_Defaults to platform default_<br/>
_Environment variable: `AVD_ACCELERATORS`_

Ordered list of GPU backends to try (such as `vulkan` or `metal`). The first backend that initialises is used.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --accelerators vulkan
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, accelerators=["vulkan"])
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
av-denoise nlmeans-hq -i my-video.mkv --device discrete:0
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, device="discrete:0")
```
{% </tabs> %}

### Tune

_Defaults to `auto`_<br/>
_Environment variable: `AV_DENOISE_TUNE` (overrides flag/argument)_

Controls per-device kernel autotuning (`auto`, `cached`, or `off`).

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --tune cached
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, tune="cached")
```
{% </tabs> %}

### Deterministic

_Defaults to `false`_

Runs only kernels whose output is bit-identical to the untuned baseline kernels.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --deterministic
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, deterministic=True)
```
{% </tabs> %}

## CLI-Only Options

Options that apply only when running the `av-denoise` binary.

### Input

_Required_

Source video path (decoded via BestSource), `-` or `pipe:0` for stdin Y4M, or `pipe:N` (`N >= 3`) for an inherited file
descriptor.

```shell
av-denoise nlmeans-hq -i my-video.mkv
```

### Workers

_Defaults to `1` on 4K inputs or GPUs with 4 GiB or less of memory, and `2` otherwise_

Number of scenes cleaned in parallel. Higher values trade GPU memory for throughput.

```shell
av-denoise nlmeans-hq -i my-video.mkv --workers 2
```

### Frame Budget

_Defaults to `1 GiB` on GPUs with 8 GiB or less of memory, and `1.5 GiB` otherwise_

Maximum memory occupied by frames in flight (accepts sizes like `8GB`, `4.5GiB`, `512MB`, or plain bytes).

```shell
av-denoise nlmeans-hq -i my-video.mkv --frame-budget 2GiB
```

### Shared Device

_Defaults to `false`_

Forces every worker onto one shared GPU device on single-queue GPUs, saving about 30 MiB of GPU memory per extra worker.

```shell
av-denoise nlmeans-hq -i my-video.mkv --shared-device
```

### No Index Cache

_Defaults to `false`_

Prevents reading or writing a BestSource index file beside the input video.

```shell
av-denoise nlmeans-hq -i my-video.mkv --no-index-cache
```

### Progress

_Defaults to `auto`_<br/>
_Environment variable: `AVD_PROGRESS`_

Controls terminal progress display (`auto`, `on`, or `off`).

```shell
av-denoise nlmeans-hq -i my-video.mkv --progress on
```

### Timing Report

_Defaults to `false`_

Prints per-plane GPU and host timing statistics to stderr at the end of the run.

```shell
av-denoise nlmeans-hq -i my-video.mkv --timing-report
```

## Advanced Parameters

{% <collapse title="Advanced Parameters" id="nlmeans-hq-advanced-parameters"> %}
{% <callout type="caution" title="Do not touch these parameters"> %}
These parameters are hidden from the default CLI help on purpose and exist for internal development and debugging.
**Do not adjust them.** If you change any of these parameters and file a bug report saying `av-denoise` is not working
properly, your issue will be closed without investigation.
{% </callout> %}

### Temporal Radius

_Defaults to the active preset (`2` at `base`)_<br/>
_Supports values between `0` and `8`._

Number of neighbouring frames searched on each side. `0` disables temporal blending. Resets at scene cuts on file
inputs.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --temporal-radius 4
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, temporal_radius=4)
```
{% </tabs> %}

### Search Radius

_Defaults to the active preset (`2` at `base`)_<br/>
_Supports values between `0` and `8`._

Half-width of the spatial search window inside each frame. Larger values cost quadratically more and can introduce
false patch matches.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --search-radius 4
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, search_radius=4)
```
{% </tabs> %}

### Patch Radius

_Defaults to `4`_<br/>
_Supports values between `0` and `16`._

Radius of each square patch being compared (`2 * patch_radius + 1` pixels across).

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --patch-radius 3
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, patch_radius=3)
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
av-denoise nlmeans-hq -i my-video.mkv --sigma 6
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, sigma=6.0 / 255.0)
```
{% </tabs> %}

### Self Weight (CLI Only)

_Defaults to `1.0`_<br/>
_Supports values `0` and above._

Weight given to the centre pixel itself when averaging. `0` gives pure NLM.

```shell
av-denoise nlmeans-hq -i my-video.mkv --self-weight 1.0
```

### No Noise Floor (CLI Only)

_Defaults to `false`_

Keeps the expected noise floor inside patch distances instead of subtracting it.

```shell
av-denoise nlmeans-hq -i my-video.mkv --no-noise-floor
```

### No Temporal Confidence (CLI Only)

_Defaults to `false`_

Disables per-block temporal motion confidence weighting when `--temporal-radius` is above `0`.

```shell
av-denoise nlmeans-hq -i my-video.mkv --no-temporal-confidence
```
{% </collapse> %}
