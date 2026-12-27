+++
title = "Getting Started"
weight = 2
sort_by = "weight"
+++

{% <callout type="note"> %}
This guide assumes you have either the `av-denoise` binary or the `vsavd` VapourSynth plugin library installed. If you
are missing these, have a look at the [**installation**](installation) page.
{% </callout> %}

Now we have av-denoise installed, we can start denoising our video. In av-denoise, each algorithm is exposed
as a separate sub-command in the binary, or as a separate function in the Python VS package.

Typically, it is recommended to use `NL4D` as it is the smartest algorithm we currently offer and still provides 
excellent performance. If you're ever unsure, you should probably just use `NL4D`.

_The following algorithm quick starts are what we consider in order from best → worst._

## Using NL4D

{% <tabs> %}
<!-- tab: CLI Binary (File) | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv
```

Complete example encoding the Y4M output with `ffmpeg` into lossless H264 video which can then be processed
elsewhere:

```shell
av-denoise nl4d -i my-video.mkv \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```

<!-- tab: CLI Binary (Pipe) | icon: terminal -->
```shell
av-denoise nl4d -i -
```

Complete example piping into av-denoise and then piping the output into lossless H264 video which can then be processed
elsewhere:

```shell
ffmpeg -i my-video.mkv -f yuv4mpegpipe -strict -1 - \
  | av-denoise nl4d -i - \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```

<!-- tab: VapourSynth | icon: python -->
```python
#!/usr/bin/env -S vspipe -c y4m
import vapoursynth as vs
import vsavd

core = vs.core
clip = core.bs.VideoSource("my-video.mkv")
clip = vsavd.Nl4d(clip)
clip.set_output()
```

Complete example encoding the `vspipe` output with `ffmpeg` into lossless H264 video which can then be processed
elsewhere:

```shell
vspipe -c y4m denoise.vpy - \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```
{% </tabs> %}


## Using NLMeans-HQ

{% <tabs> %}
<!-- tab: CLI Binary (File) | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv
```

Complete example encoding the Y4M output with `ffmpeg` into lossless H264 video which can then be processed
elsewhere:

```shell
av-denoise nlmeans-hq -i my-video.mkv \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```

<!-- tab: CLI Binary (Pipe) | icon: terminal -->
```shell
av-denoise nlmeans-hq -i -
```

Complete example piping into av-denoise and then piping the output into lossless H264 video which can then be processed
elsewhere:

```shell
ffmpeg -i my-video.mkv -f yuv4mpegpipe -strict -1 - \
  | av-denoise nlmeans-hq -i - \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```

<!-- tab: VapourSynth | icon: python -->
```python
#!/usr/bin/env -S vspipe -c y4m
import vapoursynth as vs
import vsavd

core = vs.core
clip = core.bs.VideoSource("my-video.mkv")
clip = vsavd.NlmHQ(clip)
clip.set_output()
```

Complete example encoding the `vspipe` output with `ffmpeg` into lossless H264 video which can then be processed
elsewhere:

```shell
vspipe -c y4m denoise.vpy - \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```
{% </tabs> %}


## Using NLMeans

{% <tabs> %}
<!-- tab: CLI Binary (File) | icon: terminal -->
```shell
av-denoise nlmeans -i my-video.mkv
```

Complete example encoding the Y4M output with `ffmpeg` into lossless H264 video which can then be processed
elsewhere:

```shell
av-denoise nlmeans -i my-video.mkv \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```

<!-- tab: CLI Binary (Pipe) | icon: terminal -->
```shell
av-denoise nlmeans -i -
```

Complete example piping into av-denoise and then piping the output into lossless H264 video which can then be processed
elsewhere:

```shell
ffmpeg -i my-video.mkv -f yuv4mpegpipe -strict -1 - \
  | av-denoise nlmeans -i - \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```

<!-- tab: VapourSynth | icon: python -->
```python
#!/usr/bin/env -S vspipe -c y4m
import vapoursynth as vs
import vsavd

core = vs.core
clip = core.bs.VideoSource("my-video.mkv")
clip = vsavd.Nlm(clip)
clip.set_output()
```

Complete example encoding the `vspipe` output with `ffmpeg` into lossless H264 video which can then be processed
elsewhere:

```shell
vspipe -c y4m denoise.vpy - \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```
{% </tabs> %}
