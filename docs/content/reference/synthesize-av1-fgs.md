+++
title = "Synthesize AV1 FGS"
description = "Parameter reference for `av-denoise synthesize av1-fgs` to generate standalone filmgrn1 AV1 Film Grain Synthesis tables from .avds files."
weight = 5
sort_by = "weight"
+++

Complete parameter reference for the `av-denoise synthesize av1-fgs` CLI subcommand, which builds a standalone AV1
`filmgrn1` film grain table from an `.avds` grain data file. Its timestamps suit constant frame rate video.

{% <callout type="tip"> %}
Prefer [`av-denoise synthesize av1-apply`](/reference/synthesize-av1-apply) when injecting grain into an
encoded AV1 stream. It uses closed-loop refinement to produce better-fitting grain. Use `av1-fgs` when you
specifically need a standalone `filmgrn1` table for an external encoder.
{% </callout> %}

## Input and Output

### Input

_Required_<br/>
_Flag: `--input <PATH>`_

Source `.avds` grain data file written by `av-denoise nl4d --export-avds`.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl
```

### Output

_Required_<br/>
_Flag: `--output <PATH>`_

Destination path for the generated `filmgrn1` grain table.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl
```

## Grain Fitting Options

### Planes

_Defaults to `luma,chroma`_<br/>
_Flag: `--planes <PLANES>`_<br/>
_Supports `luma` or `luma,chroma` (comma-separated). `luma` is required._

Selects which planes receive synthesized grain. Chroma grain requires 4:2:0 video with chroma measured in the `.avds`
file. Otherwise a warning is logged and only luma receives grain. Passing `chroma` without `luma` is rejected.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl --planes luma
```

### Strength

_Defaults to `1.0`_<br/>
_Flag: `--strength <FACTOR>`_<br/>
_Supports values between `0` and `4`._

Scales the synthesized grain intensity as a multiple of the source's measured grain. `1.0` matches the source grain,
`0` writes no grain, and lower values suit encodes that already retain some grain.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl --strength 0.85
```

### Fine Noise Floor

_Defaults to `0`_<br/>
_Flag: `--fine-noise-floor <AMOUNT>`_<br/>
_Supports values between `0` and `1`._

Controls how much of the uncorrelated white scan noise floor is left out of the fitted grain texture. `0` preserves
the measured texture faithfully. Values such as `0.3` to `0.5` strip white scanner noise on coarse film scans while
keeping the measured strength.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl --fine-noise-floor 0.3
```

### Bit Depth

_Defaults to the bit depth recorded in the `.avds` file_<br/>
_Flag: `--bit-depth <BITS>`_<br/>
_Supports integers between `1` and `16`._

Overrides the source bit depth used when accounting for integer code rounding in the measured grain strength. Integer
sources record their bit depth in the `.avds` file, while float sources record none and apply no rounding unless this
flag is set.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl --bit-depth 10
```

### Static

_Defaults to `false`_<br/>
_Flag: `--static`_<br/>
_Conflicts with `--no-static`, `--static-scenes`, and `--static-frames`._

Treats the entire clip's grain as static, holding one grain pattern across every frame.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl --static
```

### No Static

_Defaults to `false`_<br/>
_Flag: `--no-static`_<br/>
_Conflicts with `--static`._

Disables automatic static grain detection so only scenes and frames declared via `--static-scenes` or `--static-frames`
are held static.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl --no-static
```

### Static Scenes

_Defaults to empty_<br/>
_Flag: `--static-scenes <SCENES>`_<br/>
_Supports comma-separated scene numbers or inclusive `first:last` ranges. Conflicts with `--static`._

Marks specific scenes as having static grain. Scene numbers match the 0-indexed scene numbers printed by
`synthesize report`.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl --static-scenes 0,12:15
```

### Static Frames

_Defaults to empty_<br/>
_Flag: `--static-frames <FRAMES>`_<br/>
_Supports comma-separated frame numbers or inclusive `first:last` ranges. Conflicts with `--static`._

Marks specific output frames as having static grain. Frame numbers count output frames from `0`.

```shell
av-denoise synthesize av1-fgs --input grain.avds --output grain.tbl --static-frames 0:47,240
```

## General Options

`synthesize av1-fgs` uses the GPU for fast 512x512 FFT grain seed vetting when available and falls back automatically
to CPU FFT when no GPU is available.

### Accelerators

_Defaults to platform default_<br/>
_Flag: `-A`, `--accelerators <ACCELERATORS>`_<br/>
_Environment variable: `AVD_ACCELERATORS`_

Comma-separated ordered list of GPU backends to try for seed vetting (such as `vulkan` or `metal`). The first backend
that initialises is used.

```shell
av-denoise synthesize av1-fgs -A vulkan --input grain.avds --output grain.tbl
```

### Device

_Defaults to `default`_<br/>
_Flag: `-d`, `--device <DEVICE>`_<br/>
_Environment variable: `AVD_DEVICE`_

Selects which compute device to use for GPU seed vetting on the active backend (`default`, `discrete[:N]`,
`integrated[:N]`, `virtual[:N]`, or `cpu`).

```shell
av-denoise synthesize av1-fgs -d discrete:0 --input grain.avds --output grain.tbl
```
