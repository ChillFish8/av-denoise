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

_The following algorithm quick starts are what we consider in order from best → worst._

## Using NL4D

NL4D is our flagship denoising algorithm, it was developed specifically for video and is designed to be largely 
automatic, requiring little tuning from the user. Despite it being by far the most advanced algorithm in av-denoise,
it is still very fast. 

{% <callout type="tip"> %}
If you're ever unsure about which algorithm to reach for or just want something that can cover the widest range 
of content as possible without requiring large amounts of adjustment, use NL4D.
{% </callout> %}

### Example usage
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

### Recommended parameters

By default, NL4D is already configured to offer the maximum amount of noise reduction and removal without introducing a 
noticeable amount of loss. You should always start with the default before looking to adjust any parameters.

{% <collapse title="Lambda HT Scale"> %}
_Defaults to `1.0`_<br/>
_Supports independent luma/chroma adjustment._

This adjusts the Hard Threshold (HT) scaling, it acts as a multiplier on the calibrated absolute value, raising the
scale multiplier will _increase_ how aggressively the algorithm removes noise, at the cost of detail. Lowering the scale
multiplier will _decrease_ how aggressively the algorithm removes noise, keeping more residual noise in exchange for
better detail retention.

Typically, you don't want to increase this parameter above the default `1.0` value. But you may want to reduce the 
scale to somewhere between `0.8` and `0.9` if you find the system is causing detail you want to keep to be blurred or 
missing. 

_Note that if you keep lowering the scale and the detail is **not** recovered, that it is indicative of a bug,
and we'd appreciate a bug report with a copy of the clip!_

**Example usage - Setting a lower scale for more conservative detail retention:**
{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --lambda-ht-scale 0.8
```

Setting separate values for each plane individually:
```shell
av-denoise nl4d -i my-video.mkv \
  --luma-lambda-ht-scale 0.8 \
  --chroma-lambda-ht-scale 0.9
```


<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, lambda_ht_scale=0.8)
```

Setting separate values for each plane individually:
```python
clip = vsavd.Nl4d(
    clip,
    luma_lambda_ht_scale=0.8,
    chroma_lambda_ht_scale=0.9,
)
```
{% </tabs> %}
{% </collapse> %}

{% <collapse title="Stabilize Strength"> %}
_Defaults to `off`_<br/>
_Supports values `0` to `10` or named values `off`, `verylow`, `low`, `medium`, `high`, `veryhigh`_<br/>
_Supports independent luma/chroma adjustment._

When set to a value other than `off` or `0`, this applies a post-denoise step that slows down the rate of change
of any leftover grain in the output and "stabilizes" it. The higher the strength the more aggressive that stabilization is. 

Enabling and raising the strength can be useful if you intend to later encode the denoised source as it will
improve the encoder's ability to reference previous frames for blocks of pixels, improving the size-to-quality 
tradeoff. 

When combined with the [stabilize smoothing parameter](#stabilize-smoothing) you can adjust the behavior
of the stabilization and the losses it introduces. More details under the stabilize smoothing option.

**Example usage - Enabling light stabilization for better encoder efficiency:**
{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --stabilize-strength low
```

Setting separate values for each plane individually:
```shell
av-denoise nl4d -i my-video.mkv \
  --luma-stabilize-strength low \
  --chroma-stabilize-strength medium
```


<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, stabilize_strength="low")
```

Setting separate values for each plane individually:
```python
clip = vsavd.Nl4d(
    clip,
    luma_stabilize_strength="low",
    chroma_stabilize_strength="medium",
)
```
{% </tabs> %}
{% </collapse> %}

{% <collapse title="Stabilize Smoothing"> %}
_Defaults to `off`_<br/>
_Supports values `0` to `10` or named values `off`, `verylow`, `low`, `medium`, `high`, `veryhigh`_<br/>
_Supports independent luma/chroma adjustment._

When set to a value other than `off` or `0` along with the [stabilize strength parameter](#stabilize-strength)
also set to something other than `off` or `0`. This parameter adjusts how much smoothing the stabilization system
is allowed to do to the image in order to clean up residual noise.

This is very useful for live action video where heavier film grain typically has a left over residual amount of grain
in the output. Increasing the smoothing parameter along with the strength parameter, can create a visually
"cleaner" image for very minimal detail loss which is not usually noticeable.

**Example usage - Cleanup of residual grain using smoothing:**
{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --stabilize-smoothing high --stabilize-strength medium
```

Setting separate values for each plane individually:
```shell
av-denoise nl4d -i my-video.mkv \
  --luma-stabilize-smoothing medium \
  --chroma-stabilize-smoothing high \
  --stabilize-strength medium
```


<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nl4d(clip, stabilize_smoothing="high", stabilize_strength="medium")
```

Setting separate values for each plane individually:
```python
clip = vsavd.Nl4d(
    clip,
    luma_stabilize_smoothing="medium",
    chroma_stabilize_smoothing="high",
    stabilize_strength="medium",
)
```
{% </tabs> %}
{% </collapse> %}

[**The full tuning guide can be found here**](/guides/tuning-nl4d)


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
