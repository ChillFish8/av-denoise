+++
title = "Introduction"
weight = 1
sort_by = "weight"
+++

👋 Welcome to the av-denoise documentation. Get started by [installing](installation).

## About av-denoise

av-denoise is a GPU accelerated denoiser tool, it is available as a CLI binary, 
[VapourSynth](https://www.vapoursynth.com/) plugin and as a [Rust crate](https://docs.rs/av-denoise-core/latest/av_denoise_core/).

The goal is to provide a fast, easy to user tool that offers better detail retention than existing tools.

## Available Algorithms

- [**NL4D**](nl4d) - Our flagship algorithm built specifically for video, it offers the best noise removal while retaining the
  most detail of the currently provided algorithms.
- [**NLMeans-HQ**](nlmeans-hq) - A superset of the traditional NLMeans algorithm, the algorithm adds automatic noise estimation and
  motion confidence based weighting to prevent excess blurring on sources.
- [**NLMeans**](nlmeans) - A classic NLMeans algorithm implementation, built as an alternative to the FFmpeg provided NLMeans filters,
  offering better performance and equivalent API behaviour.

