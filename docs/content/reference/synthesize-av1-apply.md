+++
title = "Synthesize AV1 Apply"
description = "Parameter reference for `av-denoise synthesize av1-apply` to inject closed-loop AV1 Film Grain Synthesis directly into an .ivf bitstream."
weight = 4
sort_by = "weight"
+++

Complete parameter reference for the `av-denoise synthesize av1-apply` CLI subcommand, which applies AV1 Film Grain
Synthesis (FGS) parameters directly to an AV1 `.ivf` bitstream from an `.avds` grain data file or a pre-built
`filmgrn1` grain table.

## Input and Output

### Input

_Required_<br/>
_Flag: `-i`, `--input <PATH>`_

Input AV1 `.ivf` bitstream file.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf
```

### AVDS

_Required unless `--table` is set_<br/>
_Flag: `--avds <PATH>`_<br/>
_Mutually exclusive with `--table` and `--fps`._

Source `.avds` grain data file written by `av-denoise nl4d --export-avds`. Enables grain parameter fitting and
closed-loop GPU refinement.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf
```

### Table

_Required unless `--avds` is set_<br/>
_Flag: `--table <PATH>`_<br/>
_Mutually exclusive with `--avds`, `--export-table`, and all grain fitting and closed-loop refinement options._

Pre-built AV1 `filmgrn1` grain table file to apply verbatim to the bitstream. Runs strictly on CPU with no grain
fitting or GPU usage.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --table grain.tbl -o grained.ivf
```

### FPS

_Defaults to the input `.ivf` header frame rate_<br/>
_Flag: `--fps <NUM[/DEN]>`_<br/>
_Supports a positive integer `NUM` or positive rational `NUM/DEN` (such as `24000/1001`). Mutually exclusive with `--avds`._

Overrides the stream frame rate when mapping `--table` timestamps onto output frames.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --table grain.tbl --fps 24000/1001 -o grained.ivf
```

### Output

_Required_<br/>
_Flag: `-o`, `--output <PATH>`_

Output AV1 `.ivf` bitstream file with applied film grain synthesis parameters.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf
```

### Export Table

_Defaults to unset_<br/>
_Flag: `--export-table <PATH>`_<br/>
_Requires `--avds` (conflicts with `--table`)._

Optional path to also write the converged `filmgrn1` grain table produced during the run.

```shell
av-denoise synthesize av1-apply \
  -i encoded.ivf \
  --avds grain.avds \
  -o grained.ivf \
  --export-table grain.tbl
```

## Grain Fitting Options

Options that control how AV1 film grain parameters are fitted from an `.avds` file. All options in this section require
`--avds` and conflict with `--table`.

### Planes

_Defaults to `luma,chroma`_<br/>
_Flag: `--planes <PLANES>`_<br/>
_Supports `luma` or `luma,chroma` (comma-separated). `luma` is required._

Selects which planes receive synthesized grain. Chroma grain requires 4:2:0 video with chroma measured in the `.avds`
file. Otherwise a warning is logged and only luma receives grain. Passing `chroma` without `luma` is rejected.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --planes luma
```

### Strength

_Defaults to `1.0`_<br/>
_Flag: `--strength <FACTOR>`_<br/>
_Supports values between `0` and `4`._

Scales the synthesized grain intensity as a multiple of the source's measured grain. `1.0` matches the source grain,
`0` writes no grain, and lower values suit encodes that already retain some grain.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --strength 0.85
```

### Fine Noise Floor

_Defaults to `0`_<br/>
_Flag: `--fine-noise-floor <AMOUNT>`_<br/>
_Supports values between `0` and `1`._

Controls how much of the uncorrelated white scan noise floor is left out of the fitted grain texture. `0` preserves
the measured texture faithfully. Values such as `0.3` to `0.5` strip white scanner noise on coarse film scans while
keeping the measured strength.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --fine-noise-floor 0.3
```

### Bit Depth

_Defaults to the bit depth recorded in the `.avds` file_<br/>
_Flag: `--bit-depth <BITS>`_<br/>
_Supports integers between `1` and `16`._

Overrides the source bit depth used when accounting for integer code rounding in the measured grain strength. Integer
sources record their bit depth in the `.avds` file, while float sources record none and apply no rounding unless this
flag is set.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --bit-depth 10
```

### Static

_Defaults to `false`_<br/>
_Flag: `--static`_<br/>
_Conflicts with `--no-static`, `--static-scenes`, and `--static-frames`._

Treats the entire clip's grain as static, holding one grain pattern across every frame.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --static
```

### No Static

_Defaults to `false`_<br/>
_Flag: `--no-static`_<br/>
_Conflicts with `--static`._

Disables automatic static grain detection so only scenes and frames declared via `--static-scenes` or `--static-frames`
are held static.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --no-static
```

### Static Scenes

_Defaults to empty_<br/>
_Flag: `--static-scenes <SCENES>`_<br/>
_Supports comma-separated scene numbers or inclusive `first:last` ranges. Conflicts with `--static`._

Marks specific scenes as having static grain. Scene numbers match the 0-indexed scene numbers printed by
`synthesize report`.

```shell
av-denoise synthesize av1-apply \
  -i encoded.ivf \
  --avds grain.avds \
  -o grained.ivf \
  --static-scenes 0,12:15
```

### Static Frames

_Defaults to empty_<br/>
_Flag: `--static-frames <FRAMES>`_<br/>
_Supports comma-separated frame numbers or inclusive `first:last` ranges. Conflicts with `--static`._

Marks specific output frames as having static grain. Frame numbers count output frames from `0`.

```shell
av-denoise synthesize av1-apply \
  -i encoded.ivf \
  --avds grain.avds \
  -o grained.ivf \
  --static-frames 0:47,240
```

## Closed-Loop Refinement Options

Options that control closed-loop GPU measurement and refinement passes. All options in this section require `--avds`
and conflict with `--table`.

### Passes

_Defaults to `3`_<br/>
_Flag: `--passes <N>`_<br/>
_Supports integers between `0` and `10`._

Maximum number of closed-loop refinement passes. Setting `--passes 0` skips refinement passes and applies the
safeguarded initial open-loop fit directly, while still using GPU seed vetting when available (with automatic CPU FFT
fallback).

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --passes 0
```

### Window Frames

_Defaults to `24`_<br/>
_Flag: `--window-frames <N>`_<br/>
_Supports integers between `8` and `48`._

Number of representative frames sampled per unconverged scene or segment during each refinement pass.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --window-frames 16
```

### Tolerance

_Defaults to `0.05`_<br/>
_Flag: `--tolerance <FRAC>`_<br/>
_Supports values between `0.01` and `0.5`._

Relative luma sigma convergence tolerance used to decide when a scene or segment has converged and needs no further
refinement passes.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --tolerance 0.03
```

### Skip Base Scan

_Defaults to `false`_<br/>
_Flag: `--skip-base-scan`_

Skips the Pass-0 `nl4d` base scan of the input `.ivf`. Assumes the encoded bitstream is already grain-free and runs
Passes 1 through N with zero `nl4d` denoising.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --skip-base-scan
```

### Temp Dir

_Defaults to the system temporary directory_<br/>
_Flag: `--temp-dir <PATH>`_

Directory where temporary per-pass `.ivf` files are written during closed-loop refinement.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --temp-dir /tmp/avd-passes
```

### Workers

_Defaults to `1` on 4K inputs or GPUs with 4 GiB or less of memory, and `2` otherwise_<br/>
_Flag: `-W`, `--workers <WORKERS>`_<br/>
_Supports integers `1` and above._

Number of GPU measurement workers run in parallel during closed-loop passes. Higher values trade GPU memory for
throughput.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf -W 2
```

### Tune

_Defaults to `auto`_<br/>
_Flag: `--tune <MODE>`_<br/>
_Supports `auto`, `cached`, or `off`._<br/>
_Environment variable: `AV_DENOISE_TUNE` (overrides flag)_

Controls per-device kernel autotuning before closed-loop GPU measurement.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --tune cached
```

### Deterministic

_Defaults to `false`_<br/>
_Flag: `--deterministic`_

Runs only kernels whose output is bit-identical to the untuned baseline kernels.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --deterministic
```

### Shared Device

_Defaults to `false`_<br/>
_Flag: `--shared-device`_

Forces every GPU measurement worker onto one shared GPU device, saving GPU memory per extra worker on single-queue
GPUs.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --shared-device
```

## General Options

Global CLI options honored by `synthesize av1-apply` when running with `--avds`. Global `--channel-mode` and `--preset`
flags are ignored with a warning.

### Accelerators

_Defaults to platform default_<br/>
_Flag: `-A`, `--accelerators <ACCELERATORS>`_<br/>
_Environment variable: `AVD_ACCELERATORS`_

Comma-separated ordered list of GPU backends to try (such as `vulkan` or `metal`). The first backend that initialises
is used.

```shell
av-denoise synthesize av1-apply -A vulkan -i encoded.ivf --avds grain.avds -o grained.ivf
```

### Device

_Defaults to `default`_<br/>
_Flag: `-d`, `--device <DEVICE>`_<br/>
_Environment variable: `AVD_DEVICE`_

Selects which compute device to use on the active backend (`default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]`,
or `cpu`).

```shell
av-denoise synthesize av1-apply -d discrete:0 -i encoded.ivf --avds grain.avds -o grained.ivf
```

### Progress

_Defaults to `auto`_<br/>
_Flag: `--progress <PROGRESS>`_<br/>
_Supports `auto`, `on`, or `off`._<br/>
_Environment variable: `AVD_PROGRESS`_

Controls terminal progress display during closed-loop refinement. When stderr is not a terminal, all progress
indicators are disabled regardless of this setting.

```shell
av-denoise synthesize av1-apply --progress on -i encoded.ivf --avds grain.avds -o grained.ivf
```
