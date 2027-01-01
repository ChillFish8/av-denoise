+++
title = "Configuration"
description = "Configure the av-denoise shader and auto-tuning cache directory, environment variables, and shared runtime settings."
weight = 3
sort_by = "weight"
+++

## The Cache Folder

`av-denoise` persists a small on-disk cache shared between the CLI binary and the VapourSynth plugin. It is used
to store driver compiled shaders and the auto-tuning configurations that were measured to be optimal for your
device at a given set of parameters.

### Default cache locations

When no override is set, `av-denoise` uses your platform's standard user cache directory (falling back to the system
temporary directory if none is available):

| Platform    | Default location                                             |
|-------------|--------------------------------------------------------------|
| **Linux**   | `$XDG_CACHE_HOME/av-denoise` (usually `~/.cache/av-denoise`) |
| **macOS**   | `~/Library/Caches/av-denoise`                                |
| **Windows** | `%LOCALAPPDATA%\av-denoise`                                  |

### Changing or disabling the cache

Set the `AV_DENOISE_CACHE` environment variable to move the cache to a custom directory or turn it off completely.

{% <tabs style="code"> %}
<!-- tab: Linux / macOS | icon: terminal -->
```shell
# Use a custom cache directory
export AV_DENOISE_CACHE="/path/to/cache"

# Disable both pipeline and autotuning caches
export AV_DENOISE_CACHE=off
```

<!-- tab: Windows (PowerShell) | icon: terminal -->
```powershell
# Use a custom cache directory
$env:AV_DENOISE_CACHE = "D:\cache\av-denoise"

# Disable both pipeline and autotuning caches
$env:AV_DENOISE_CACHE = "off"
```
{% </tabs> %}

Any of `off`, `0`, `false`, or `none` (case-insensitive) disables caching.

{% <callout type="note"> %}
Disabling the cache with `AV_DENOISE_CACHE=off` turns off both pipeline caching and saved auto-tuning results.
With `--tune auto` still active, each run will re-tune from scratch and discard the results. It can be paired with
`AV_DENOISE_TUNE=off` (or `--tune off`) if you want stateless runs without the startup tuning overhead. But be warned
this can typically make your runs pipelines slower overall.
{% </callout> %}

### Controlling auto-tuning

Auto-tuning can be configured per run or globally via the `AV_DENOISE_TUNE` environment variable (which overrides both
the CLI `--tune` flag and the VapourSynth `tune` argument):

| Mode               | Behavior                                                                                                                                    |
|--------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| `auto` _(default)_ | Tunes on first run for an unseen GPU/configuration and saves the results. Results are reused after they're cached.                          |
| `cached`           | Uses stored tuning results when present and falls back to untuned kernels otherwise, benchmarking and forced tuning runs ignores the cache. |
| `off`              | Always runs the untuned baseline kernels.                                                                                                   |

You can inspect or clear the stored auto-tuning results for the active GPU at any time with the `tune` subcommand:

```shell
# Show stored tuning results for the selected device
av-denoise tune --show

# Clear stored tuning results for the selected device
av-denoise tune --clear
```
