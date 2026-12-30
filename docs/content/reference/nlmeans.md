+++
title = "NLMeans"
description = "Complete parameter reference for the `av-denoise nlmeans` CLI subcommand and vsavd.Nlm classic non-local means VapourSynth filter."
weight = 3
sort_by = "weight"
+++

Complete parameter reference for the `nlmeans` CLI subcommand and `vsavd.Nlm` VapourSynth filter.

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
av-denoise nlmeans -i my-video.mkv --preset slow
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, preset="slow")
```
{% </tabs> %}

### Strength

_Defaults to `1.2`_<br/>
_Supports values greater than `0`._<br/>
_Supports independent luma/chroma adjustment._

Absolute filtering strength mirroring FFmpeg's NLMeans scaling. Higher values smooth more aggressively at the cost of
fine detail.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
# Both planes
av-denoise nlmeans -i my-video.mkv --strength 2.0

# Per-plane overrides
av-denoise nlmeans -i my-video.mkv \
  --luma-strength 1.5 \
  --chroma-strength 2.5
```

<!-- tab: VapourSynth | icon: python -->
```python
# Both planes
clip = vsavd.Nlm(clip, strength=2.0)

# Per-plane overrides
clip = vsavd.Nlm(
    clip,
    luma_strength=1.5,
    chroma_strength=2.5,
)
```
{% </tabs> %}

### Temporal Radius

_Defaults to the active preset (`2` at `base`)_<br/>
_Supports values between `0` and `8`._

Number of neighbouring frames searched on each side. `0` disables temporal blending and filters each frame spatially on
its own. Resets at scene cuts on file inputs.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans -i my-video.mkv --temporal-radius 4
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, temporal_radius=4)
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
av-denoise nlmeans -i my-video.mkv --search-radius 4
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, search_radius=4)
```
{% </tabs> %}

### Patch Radius

_Defaults to `4`_<br/>
_Supports values between `0` and `16`._

Radius of each square patch being compared (`2 * patch_radius + 1` pixels across).

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans -i my-video.mkv --patch-radius 3
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, patch_radius=3)
```
{% </tabs> %}

### Prefilter

_Defaults to `none`_

Reference image pass used when comparing patches. Accepts `none`, `nlm`, `nlm:<strength_scale>`, or
`bilateral:<sigma_s>,<sigma_r>` (for example `bilateral:3.0,0.02`). Costs one extra GPU pass per frame when enabled.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans -i my-video.mkv --prefilter nlm
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, prefilter="nlm")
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
av-denoise nlmeans -i my-video.mkv --channel-mode luma
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, channel_mode="luma")
# Lists are also accepted
clip = vsavd.Nlm(clip, channel_mode=["luma", "chroma"])
```
{% </tabs> %}

### Accelerators

_Defaults to platform default_<br/>
_Environment variable: `AVD_ACCELERATORS`_

Ordered list of GPU backends to try (such as `vulkan` or `metal`). The first backend that initialises is used.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans -i my-video.mkv --accelerators vulkan
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, accelerators=["vulkan"])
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
av-denoise nlmeans -i my-video.mkv --device discrete:0
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, device="discrete:0")
```
{% </tabs> %}

### Tune

_Defaults to `auto`_<br/>
_Environment variable: `AV_DENOISE_TUNE` (overrides flag/argument)_

Controls per-device kernel autotuning (`auto`, `cached`, or `off`).

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans -i my-video.mkv --tune cached
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, tune="cached")
```
{% </tabs> %}

### Deterministic

_Defaults to `false`_

Runs only kernels whose output is bit-identical to the untuned baseline kernels.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans -i my-video.mkv --deterministic
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, deterministic=True)
```
{% </tabs> %}

## CLI-Only Options

Options that apply only when running the `av-denoise` binary.

### Input

_Required_

Source video path (decoded via BestSource), `-` or `pipe:0` for stdin Y4M, or `pipe:N` (`N >= 3`) for an inherited file
descriptor.

```shell
av-denoise nlmeans -i my-video.mkv
```

### Workers

_Defaults to `1` on 4K inputs or GPUs with 4 GiB or less of memory, and `2` otherwise_

Number of scenes cleaned in parallel. Higher values trade GPU memory for throughput.

```shell
av-denoise nlmeans -i my-video.mkv --workers 2
```

### Frame Budget

_Defaults to `1 GiB` on GPUs with 8 GiB or less of memory, and `1.5 GiB` otherwise_

Maximum memory occupied by frames in flight (accepts sizes like `8GB`, `4.5GiB`, `512MB`, or plain bytes).

```shell
av-denoise nlmeans -i my-video.mkv --frame-budget 2GiB
```

### Shared Device

_Defaults to `false`_

Forces every worker onto one shared GPU device on single-queue GPUs, saving about 30 MiB of GPU memory per extra worker.

```shell
av-denoise nlmeans -i my-video.mkv --shared-device
```

### No Index Cache

_Defaults to `false`_

Prevents reading or writing a BestSource index file beside the input video.

```shell
av-denoise nlmeans -i my-video.mkv --no-index-cache
```

### Progress

_Defaults to `auto`_<br/>
_Environment variable: `AVD_PROGRESS`_

Controls terminal progress display (`auto`, `on`, or `off`).

```shell
av-denoise nlmeans -i my-video.mkv --progress on
```

### Timing Report

_Defaults to `false`_

Prints per-plane GPU and host timing statistics to stderr at the end of the run.

```shell
av-denoise nlmeans -i my-video.mkv --timing-report
```

## Advanced Parameters

{% <collapse title="Advanced Parameters" id="nlmeans-advanced-parameters"> %}
{% <callout type="caution" title="Do not touch these parameters"> %}
These parameters exist for internal development and debugging. **Do not adjust them.** If you change any of these
parameters and file a bug report saying `av-denoise` is not working properly, your issue will be closed without
investigation.
{% </callout> %}

### Self Weight (CLI Only)

_Defaults to `1.0`_<br/>
_Supports values `0` and above._

Weight given to the centre pixel itself when averaging. `0` gives pure NLM.

```shell
av-denoise nlmeans -i my-video.mkv --self-weight 1.0
```
{% </collapse> %}
