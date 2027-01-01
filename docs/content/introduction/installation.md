+++
title = "Installation"
description = "Install av-denoise statically linked CLI binaries, the vsavd VapourSynth plugin, or build from source on Linux, Windows, and macOS."
weight = 1
sort_by = "weight"
+++

## Installing the CLI

We build statically linked binaries which can be downloaded here from the [GitHub Releases](https://github.com/ChillFish8/av-denoise/releases/latest).

- [Download latest Windows build](https://github.com/ChillFish8/av-denoise/releases/latest/download/av-denoise-win64-x86.zip)
- [Download latest Linux build](https://github.com/ChillFish8/av-denoise/releases/latest/download/av-denoise-linux-x86.tar.gz)
- [Download latest macOS build (Apple Silicon Only)](https://github.com/ChillFish8/av-denoise/releases/latest/download/av-denoise-macos-aarch64.tar.gz)

The binary should work anywhere:
```shell
./av-denoise --version
# v0.7.0
```

{% <collapse title="Building the CLI from source (dynamically linked)"> %}

Building from source is not recommended unless you're working on the code itself, this guide shows you
how to build a release binary which dynamically links bestsource and the ffmpeg libraries.

Building the statically linked binaries requires running the `just static-deps` command to build the static libraries
in order to be linked (which additionally requires `cmake` and `ninja` for `vcpkg`).

### Build dependencies

- **Rust v1.95.0+** & **Cargo**
- **C/C++ compiler + `clang` / `libclang`** (required by `bindgen` and C/C++ build scripts. On Windows, MSVC Build Tools + LLVM with `LIBCLANG_PATH` set. On macOS, Xcode Command Line Tools.)
- **`pkg-config`** (`pkgconf` on Windows)
- **`nasm`**
- **FFmpeg development libraries** (`libavcodec`, `libavformat`, `libavutil`, `libswscale`, plus `dav1d` for `synthesize av1-apply`)
- **`libxxhash` development headers** (used by BestSource)

### Using cargo install

[Cargo](https://github.com/rust-lang/cargo) is Rust's package manager tool and can install av-denoise by pulling
the latest stable release of av-denoise and compiling it.

{% <tabs> %}
<!-- tab: Windows & Linux-->

**Installing the latest stable version:**
```shell
cargo install av-denoise --force --locked --features vulkan,binary
```

**Installing a specific version**, replace `0.7.0-alpha6` with whatever version you want to install:
```shell
cargo install av-denoise@0.7.0-alpha6 --force --locked --features vulkan,binary
```


<!-- tab: macOS-->
By default, we enabled the `vulkan` feature, macOS builds want to use the Metal backend instead, so
remember to pass `--no-default-features` to tell Cargo to not include the Vulkan feature.

```shell
cargo install av-denoise --force --locked --no-default-features --features metal,binary
```
{% </tabs> %}


### Using git clone

{% <tabs> %}
<!-- tab: Windows & Linux-->
```shell
git clone --depth 1 https://github.com/ChillFish8/av-denoise.git
cd av-denoise/
cargo build --release --features vulkan,binary
```

<!-- tab: macOS-->
By default, we enabled the `vulkan` feature, macOS builds want to use the Metal backend instead, so
remember to pass `--no-default-features` to tell Cargo to not include the Vulkan feature.

```shell
git clone --depth 1 https://github.com/ChillFish8/av-denoise.git
cd av-denoise/
cargo build --release --no-default-features --features metal,binary
```
{% </tabs> %}

{% </collapse> %}

## Installing the VapourSynth Plugin

Pre-built wheels are available for Linux, macOS, and Windows on PyPI (`vulkan` on Linux/Windows, `metal` on macOS). 
Installing `vsavd` bundles the compiled plugin inside the wheel, so nothing else needs to be built or loaded.

{% <tabs > %}
<!-- tab: UV -->
```shell
uv add vsavd
```

<!-- tab: Pip -->
```shell
pip install vsavd
```

<!-- tab: Pipenv -->
```shell
pipenv install vsavd
```

<!-- tab: Poetry -->
```shell
poetry add vsavd
```
{% </tabs> %}

## Post install

Once you've downloaded the binary or installed `vsavd` have a look at the [**Basic Usage**](/introduction/basic-usage) page for
how to start using av-denoise!