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
_Supports values between `0.1` and `10.0`._<br/>
_Supports independent luma/chroma adjustment._

This adjusts the Hard Threshold (HT) scaling, it acts as a multiplier on the calibrated absolute value, raising the
scale multiplier will _increase_ how aggressively the algorithm removes noise, _potentially_ at the cost of detail. 
Lowering the scale multiplier will _decrease_ how aggressively the algorithm removes noise, keeping more residual 
noise in exchange for better detail retention.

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
_Supports `off`, integers `1` to `10`, or named aliases `verylow` (`2`), `low` (`4`), `medium` (`6`), `high` (`8`), `veryhigh` (`10`)._<br/>
_Supports independent luma/chroma adjustment._

When set to a value other than `off`, this applies a post-denoise step that slows down the rate of change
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
_Supports `off`, integers `0` to `10`, or named aliases `verylow` (`2`), `low` (`4`), `medium` (`6`), `high` (`8`), `veryhigh` (`10`)._<br/>
_Supports independent luma/chroma adjustment. Requires stabilization strength to be enabled on that plane._

When set to a value other than `off` or `0` along with the [stabilize strength parameter](#stabilize-strength)
also set to something other than `off`. This parameter adjusts how much smoothing the stabilization system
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

[**The full tuning guide for NL4D can be found here**](/guides/tuning-nl4d)


## Using NLMeans-HQ

NLMeans-HQ is an upgraded Non-Local Means denoiser built specifically for video. It automatically estimates the noise
level per scene, follows motion across frames with confidence weighting, and calibrates its own filtering strength so
it needs much less manual tuning than classic NLMeans.

### Example usage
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

### Recommended parameters

NLMeans-HQ automatically measures the noise level per scene and calibrates its strength for you. Start with the
defaults first, then adjust the preset, noise scale, or temporal window if needed.

{% <collapse title="Preset" id="nlmeans-hq-preset"> %}
_Defaults to `base`_<br/>
_Supports `veryfast`, `fast`, `base`, `slow`, `veryslow`._<br/>
_Environment variable: `AVD_PRESET`_

Sets the speed vs. quality tradeoff by choosing both the temporal radius and spatial search radius together. Explicit
`--temporal-radius` or `--search-radius` flags override whatever the preset selects.

| Preset     | Temporal Radius    | Search Radius |
|------------|--------------------|---------------|
| `veryfast` | `0` (spatial only) | `2`           |
| `fast`     | `1`                | `2`           |
| `base`     | `2`                | `2`           |
| `slow`     | `4`                | `4`           |
| `veryslow` | `8`                | `4`           |

**Example usage - Using a slower preset for higher quality:**
{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --preset slow
```


<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, preset="slow")
```
{% </tabs> %}
{% </collapse> %}

{% <collapse title="Sigma Scale"> %}
_Defaults to `1.0`_<br/>
_Supports values greater than `0`._<br/>
_Supports independent luma/chroma adjustment. Ignored when `sigma` is pinned._

This acts as a multiplier on the automatically measured per-scene noise level. Because the noise estimate drives both
the patch weighting and the patch-distance noise floor, adjusting `sigma-scale` is the primary way to control how
aggressively NLMeans-HQ cleans your video.

Raising the scale slightly (for example `1.1` to `1.3`) helps remove leftover grain if the cleaned output still looks
noisy. Lowering it (for example `0.8` to `0.9`) keeps more residual grain in exchange for better fine-detail retention.

**Example usage - Slightly stronger grain removal:**
{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --sigma-scale 1.2
```

Setting separate values for each plane individually:
```shell
av-denoise nlmeans-hq -i my-video.mkv \
  --luma-sigma-scale 1.1 \
  --chroma-sigma-scale 1.3
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, sigma_scale=1.2)
```

Setting separate values for each plane individually:
```python
clip = vsavd.NlmHQ(
    clip,
    luma_sigma_scale=1.1,
    chroma_sigma_scale=1.3,
)
```
{% </tabs> %}
{% </collapse> %}

{% <collapse title="Temporal Radius" id="nlmeans-hq-temporal-radius"> %}
_Defaults to `2` (from the `base` preset)_<br/>
_Supports values `0` and above._

This controls how many neighbouring frames before and after the current frame NLMeans-HQ looks at when denoising.
Setting it to `0` disables temporal blending and cleans each frame on its own.

Increasing the temporal radius gives NLMeans-HQ more frames to average across, improving noise removal on grain-heavy
footage at the cost of extra memory and processing time. When reading from a file, the temporal window resets at scene
changes so raising it does not blend across cuts.

**Example usage - Widening the temporal window for heavier grain:**
{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --temporal-radius 4
```

<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, temporal_radius=4)
```
{% </tabs> %}
{% </collapse> %}

{% <collapse title="Search Radius" id="nlmeans-hq-search-radius"> %}
_Defaults to `2` (from the `base` preset)_<br/>
_Supports values `0` and above._

This sets how far away inside a frame NLMeans-HQ searches for similar patches (the spatial search window). Larger
values find more matching patches and improve noise removal on textured or repetitive areas, at a quadratic GPU cost.

{% <callout type="warning"> %}
Increasing the search radius is not always better. A wider window can pick up false patch matches from unrelated parts
of the frame, softening fine detail rather than improving quality.
{% </callout> %}

**Example usage - Widening the spatial search window:**
{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --search-radius 4
```


<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, search_radius=4)
```
{% </tabs> %}
{% </collapse> %}

{% <collapse title="Patch Radius" id="nlmeans-hq-patch-radius"> %}
_Defaults to `4`_<br/>
_Supports values `0` and above._

This sets the radius of each square patch being compared (`2 * patch_radius + 1` pixels across, so the default `4` uses
`9×9` patches). Larger patches preserve fine structure and edges better, while smaller patches are faster and can
adapt more tightly to tiny details.

**Example usage - Using smaller patches for faster processing:**
{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans-hq -i my-video.mkv --patch-radius 3
```


<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.NlmHQ(clip, patch_radius=3)
```
{% </tabs> %}
{% </collapse> %}

[**The full tuning guide for NLMeans-HQ can be found here**](/guides/tuning-nlmeans-hq)


## Using NLMeans

NLMeans is our GPU-accelerated implementation of the classic Non-Local Means algorithm. It compares patches across a
spatial and temporal window using a fixed strength with no automatic noise measurement or motion compensation, making
it a straightforward, fast option when you want simple manual control. 

_It also offers the worst detail retention of all 3 available algorithms._

### Example usage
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

### Recommended parameters

Unlike NL4D and NLMeans-HQ, plain NLMeans uses a fixed weighting with no automatic noise measurement, so you will
usually adjust its preset, strength, and temporal radius to match your source.

{% <collapse title="Preset" id="nlmeans-preset"> %}
_Defaults to `base`_<br/>
_Supports `veryfast`, `fast`, `base`, `slow`, `veryslow`._<br/>
_Environment variable: `AVD_PRESET`_

Sets the speed vs. quality tradeoff by choosing both the temporal radius and spatial search radius together. Explicit
`--temporal-radius` or `--search-radius` flags override whatever the preset selects.

| Preset     | Temporal Radius    | Search Radius |
|------------|--------------------|---------------|
| `veryfast` | `0` (spatial only) | `2`           |
| `fast`     | `1`                | `2`           |
| `base`     | `2`                | `2`           |
| `slow`     | `4`                | `4`           |
| `veryslow` | `8`                | `4`           |

**Example usage - Using a slower preset for higher quality:**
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
{% </collapse> %}

{% <collapse title="Strength"> %}
_Defaults to `1.2`_<br/>
_Supports values greater than `0`._<br/>
_Supports independent luma/chroma adjustment._

This sets the absolute denoising strength directly (mirroring FFmpeg's NLMeans scaling). Higher values smooth more
aggressively at the cost of fine detail, while lower values keep more texture and residual grain.

Light grain typically sits around `0.8` to `1.5`, while heavier noise may need `2.0` or higher.

**Example usage - Increasing strength for noisier footage:**
{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nlmeans -i my-video.mkv --strength 2.0
```

Setting separate values for each plane individually:
```shell
av-denoise nlmeans -i my-video.mkv \
  --luma-strength 1.5 \
  --chroma-strength 2.5
```


<!-- tab: VapourSynth | icon: python -->
```python
clip = vsavd.Nlm(clip, strength=2.0)
```

Setting separate values for each plane individually:
```python
clip = vsavd.Nlm(
    clip,
    luma_strength=1.5,
    chroma_strength=2.5,
)
```
{% </tabs> %}
{% </collapse> %}

{% <collapse title="Temporal Radius" id="nlmeans-temporal-radius"> %}
_Defaults to `2` (from the `base` preset)_<br/>
_Supports values `0` and above._

This controls how many neighbouring frames before and after the current frame NLMeans searches for matching patches.
Setting it to `0` disables temporal blending and filters each frame spatially on its own.

Raising the temporal radius improves noise reduction on static or slow-moving scenes at the cost of extra memory and
processing time. Because plain NLMeans does not use motion compensation, keeping this value moderate avoids blending
across fast motion.

**Example usage - Widening the temporal window:**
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
{% </collapse> %}

{% <collapse title="Search Radius" id="nlmeans-search-radius"> %}
_Defaults to `2` (from the `base` preset)_<br/>
_Supports values `0` and above._

This sets how far away inside a frame NLMeans searches for similar patches (the spatial search window). Larger values
find more matching patches and improve noise removal on textured or repetitive areas, at a quadratic GPU cost.

{% <callout type="warning"> %}
Increasing the search radius is not always better. A wider window can pick up false patch matches from unrelated parts
of the frame, softening fine detail rather than improving quality.
{% </callout> %}

**Example usage - Widening the spatial search window:**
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
{% </collapse> %}

{% <collapse title="Patch Radius" id="nlmeans-patch-radius"> %}
_Defaults to `4`_<br/>
_Supports values `0` and above._

This sets the radius of each square patch being compared (`2 * patch_radius + 1` pixels across, so the default `4` uses
`9×9` patches). Larger patches preserve fine structure and edges better, while smaller patches are faster and can
adapt more tightly to tiny details.

**Example usage - Using smaller patches for faster processing:**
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
{% </collapse> %}

[**The full tuning guide for NLMeans can be found here**](/guides/tuning-nlmeans)