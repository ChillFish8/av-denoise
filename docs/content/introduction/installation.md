+++
title = "Installation"
weight = 1
sort_by = "weight"
+++

## Installing the CLI

We build statically linked binaries which can be downloaded here from the [GitHub Releases](https://github.com/ChillFish8/av-denoise/releases/latest).

- [Latest Windows x86](https://github.com/ChillFish8/av-denoise/releases/latest/download/av-denoise-win64-x86.zip)
- [Latest Linux x86](https://github.com/ChillFish8/av-denoise/releases/latest/download/av-denoise-linux-x86.tar.gz)
- [Latest macOS aarch64](https://github.com/ChillFish8/av-denoise/releases/latest/download/av-denoise-macos-aarch64.tar.gz)

## Installing the VapourSynth Plugin



## Building the CLI from source (dynamically linked)

Building from source is not recommended unless you're working on the code itself, this guide shows you
how to build a release binary which dynamically links bestsource and the ffmpeg libraries.

Building the statically linked binaries requires running the `just static-deps` command to build the static libraries
in order to be linked.

Requires you have `nasm` and `libav` installed.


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
By default, we enabled the `vulkan` feature, macOS builds want to ues the Metal backend instead, so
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
By default, we enabled the `vulkan` feature, macOS builds want to ues the Metal backend instead, so
remember to pass `--no-default-features` to tell Cargo to not include the Vulkan feature.

```shell
git clone --depth 1 https://github.com/ChillFish8/av-denoise.git
cd av-denoise/
cargo build --release --no-default-features --features metal,binary
```
{% </tabs> %}