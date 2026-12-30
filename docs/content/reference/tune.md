+++
title = "Tune"
description = "Parameter reference for the `av-denoise tune` subcommand to pre-tune GPU kernels, inspect stored rankings, or clear cached tuning results."
weight = 7
sort_by = "weight"
+++

Complete parameter reference for the `av-denoise tune` CLI subcommand, which benchmarks and caches the fastest GPU
kernel variants for your device ahead of a denoising run, or inspects and clears stored tuning results.

By default, denoising commands automatically tune kernels on the first frames whenever a configuration has no stored
results. Running `av-denoise tune` once beforehand with a representative clip moves that startup cost out of your
encodes. Results are saved in the shared cache directory (see [Configuration](/introduction/configuration)).

## Usage

```shell
av-denoise tune [OPTIONS] <ALGORITHM> [ALGORITHM_OPTIONS]
av-denoise tune --show
av-denoise tune --clear
```

Flags such as `--force` and `--report` are global to `tune` and may be placed either before or after the algorithm
subcommand.

## Algorithms

When tuning (without `--show` or `--clear`), pass the denoising algorithm subcommand along with the same `-i` /
`--input` and algorithm options you intend to use when denoising:

| Subcommand   | Description                                        | Reference                           |
|--------------|----------------------------------------------------|-------------------------------------|
| `nl4d`       | Tunes the kernels used by `av-denoise nl4d`.       | [NL4D](/reference/nl4d)             |
| `nlmeans-hq` | Tunes the kernels used by `av-denoise nlmeans-hq`. | [NLMeans-HQ](/reference/nlmeans-hq) |
| `nlmeans`    | Tunes the kernels used by `av-denoise nlmeans`.    | [NLMeans](/reference/nlmeans)       |

Only the leading frames required to populate the algorithm's temporal window are decoded; no denoised video is written.

## Parameters

### Force

_Defaults to off_<br/>
_Flag: `--force`_<br/>
_Conflicts with `--show` and `--clear`._

Re-runs kernel tuning even when stored results already exist for this device and configuration, overwriting the cached
rankings.

```shell
av-denoise tune --force nl4d -i clip.mkv
```

### Report

_Defaults to off_<br/>
_Flag: `--report`_<br/>
_Conflicts with `--show` and `--clear`._

Times every candidate and profile with wide limits and a 30-second cap per launch site, then prints a comparison
between the family search and the device table. Saves the winning results to the store and implies `--force`.

```shell
av-denoise tune --report nl4d -i clip.mkv
```

### Show

_Defaults to off_<br/>
_Flag: `--show`_<br/>
_Conflicts with `--clear`, `--force`, and `--report`._

Prints the stored kernel winners and median runtimes for the selected device, one row per launch-site key, and exits.
Does not require an algorithm subcommand or input file.

Sites that hit the compile-time ceiling before testing all candidates are marked `(partial)` or
`(partial, N of M left)`.

```shell
av-denoise tune --show
```

### Clear

_Defaults to off_<br/>
_Flag: `--clear`_<br/>
_Conflicts with `--show`, `--force`, and `--report`._

Deletes all stored tuning results for the selected device and exits. Does not require an algorithm subcommand or input
file.

```shell
av-denoise tune --clear
```

## Global and Shared Flags

`av-denoise tune` honors the standard global device and pipeline flags:

- `-A`, `--accelerators <LIST>` (`AVD_ACCELERATORS`): Selects which GPU backends to try, in priority order. Applies to
  tuning, `--show`, and `--clear`.
- `-d`, `--device <DEVICE>` (`AVD_DEVICE`): Selects the target device on the chosen backend. Applies to tuning,
  `--show`, and `--clear`.
- `--channel-mode <MODES>` (`AVD_CHANNEL_MODE`): Controls which planes (`luma`, `chroma`, or `luma,chroma`) are tuned.
- `--preset <PRESET>` (`AVD_PRESET`): Sets the speed/quality preset for `nlmeans` and `nlmeans-hq`.
- `--progress <MODE>` (`AVD_PROGRESS`): Controls terminal progress bars (`auto`, `on`, `off`).
- `--no-index-cache`: Avoids reading or writing a BestSource index file beside the input clip.

{% <callout type="note"> %}
Tuning results persist only while kernel caching is enabled. If `AV_DENOISE_CACHE=off` is set, `--show` and `--clear`
exit with an error and tuning runs store nothing.
{% </callout> %}

## Examples

Pre-tune `nl4d` for a 1080p clip on a specific Vulkan device:

```shell
av-denoise tune -A vulkan -d discrete:0 nl4d -i clip.mkv
```

Inspect what is currently cached for the default device:

```shell
av-denoise tune --show
```

Clear cached tuning results for the default device:

```shell
av-denoise tune --clear
```
