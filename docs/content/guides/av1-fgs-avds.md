+++
title = "Generating AV1 FGS tables"
weight = 1
sort_by = "weight"
+++

Film grain is expensive for video encoders to compress. Instead of spending bitrate encoding raw noise, you can denoise
your video with `NL4D`, save the removed grain measurements to an `.avds` file, encode the clean video to AV1, and then
re-apply matching AV1 Film Grain Synthesis (FGS) parameters to the encoded bitstream.

## Step 1: Denoise and export an `.avds` file

Run `NL4D` with luma denoising enabled (`luma` or `luma,chroma`) and export the grain statistics alongside your denoised
video.

{% <tabs> %}
<!-- tab: CLI Binary | icon: terminal -->
```shell
av-denoise nl4d -i my-video.mkv --export-avds grain.avds \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx264 -qp 0 -preset fast denoised.mkv
```

<!-- tab: VapourSynth | icon: python -->
```python
#!/usr/bin/env -S vspipe -c y4m
import vapoursynth as vs
import vsavd

core = vs.core
clip = core.bs.VideoSource("my-video.mkv")
clip = vsavd.Nl4d(clip, avds="grain.avds")
clip.set_output()
```
{% </tabs> %}

{% <callout type="warning" title="Using Av1an or chunked encoders"> %}
If you use a chunked encoder like Av1an with a VapourSynth script, do not set `avds="..."` inside the script. Av1an
spawns multiple VapourSynth worker processes across chunks, which will conflict on the same output path and will never
render the complete clip in a single process. Instead, run `av-denoise nl4d` once upfront (or pipe to a lossless
intermediate) to export `grain.avds`, then feed the denoised video to Av1an and apply the grain afterwards.
{% </callout> %}

## Step 2: Encode the denoised video to AV1

Encode the denoised video directly to an AV1 `.ivf` bitstream with `SvtAv1EncApp`, leaving the encoder's own built-in
film grain synthesis off (`--film-grain 0`).

For best results, we recommend using [**SVT-AV1-Essential**](https://github.com/nekotrix/SVT-AV1-Essential) as a solid
all-round encoder build. Depending on your content, other community forks are also worth considering:

- [**SVT-AV1-Essential**](https://github.com/nekotrix/SVT-AV1-Essential): A great all-round configuration for general use.
- [**SVT-AV1-HDR**](https://github.com/juliobbv-p/SVT-AV1-HDR): Well suited for live-action content.
- [**SVT-AV1-Tritium**](https://github.com/Uranite/svt-av1-tritium): Also strong for live-action content, building on both SVT-AV1-Essential and SVT-AV1-HDR.
- [**SVT-AV1-5fish**](https://github.com/5fish/SVT-AV1): Tuned specifically for anime content.

You can pipe `av-denoise` directly into `SvtAv1EncApp` (or pipe from `vspipe` when using VapourSynth):

```shell
av-denoise nl4d -i my-video.mkv --export-avds grain.avds \
  | SvtAv1EncApp -i stdin --preset 4 --crf 18 --film-grain 0 --output encoded.ivf
```

## Step 3: Apply or generate AV1 film grain

You can either apply grain directly to an AV1 `.ivf` bitstream with closed-loop refinement, or generate a standalone
`filmgrn1` grain table.

### Direct application with closed-loop refinement (Recommended)

`av-denoise synthesize av1-apply --avds` fits AV1 film grain parameters to your `.avds` file, applies them to the
encoded `.ivf` bitstream, and runs closed-loop GPU measurement passes across representative frames so the synthesized
grain converges closely to the original source grain.

```shell
av-denoise synthesize av1-apply \
  -i encoded.ivf \
  --avds grain.avds \
  -o grained.ivf
```

You can also save the converged `filmgrn1` table at the same time using `--export-table`:

```shell
av-denoise synthesize av1-apply \
  -i encoded.ivf \
  --avds grain.avds \
  -o grained.ivf \
  --export-table grain.tbl
```

{% <callout type="tip"> %}
If you want to skip closed-loop refinement passes and apply the initial open-loop fit directly, pass `--passes 0`
(the GPU is still used to vet grain seeds when available, falling back to CPU otherwise). If your encoded `.ivf`
is already completely grain-free and you want to skip the initial base scan, pass `--skip-base-scan`.
{% </callout> %}

### Generating and applying a standalone `filmgrn1` table

If you want a `filmgrn1` table to pass to an external AV1 encoder (such as SVT-AV1's `--fgs-table`), generate it with
`synthesize av1-fgs`:

```shell
av-denoise synthesize av1-fgs \
  --input grain.avds \
  --output grain.tbl
```

You can also apply any `filmgrn1` table directly to an AV1 `.ivf` bitstream using `av1-apply --table` with no GPU
required:

```shell
av-denoise synthesize av1-apply \
  -i encoded.ivf \
  --table grain.tbl \
  -o grained.ivf
```

If the `.ivf` header does not match your target frame rate, override the timestamp mapping with `--fps` (for example
`--fps 24000/1001`).

## Remuxing back to MKV or MP4

Once `grained.ivf` is produced, mux it back with the original audio, subtitles, and metadata from your source file:

{% <tabs style="code"> %}
<!-- tab: mkvmerge | icon: terminal -->
```shell
mkvmerge -o final.mkv grained.ivf --no-video my-video.mkv
```

<!-- tab: ffmpeg | icon: terminal -->
```shell
ffmpeg -i grained.ivf -i my-video.mkv -map 0:v -map 1:a? -map 1:s? -c copy final.mkv
```
{% </tabs> %}

## Tuning grain synthesis options

The following options are shared by `synthesize av1-fgs` and `synthesize av1-apply --avds`.

### Strength

_Defaults to `1.0`_<br/>
_Supports values between `0` and `4`._

Scales the synthesized grain intensity relative to the source. `1.0` matches the measured source grain. Use a lower
value (such as `0.7` or `0.8`) if your encode already retained some grain or you prefer a cleaner look.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --strength 0.85
```

### Planes

_Defaults to `luma,chroma`_<br/>
_Supports `luma` or `luma,chroma`._

Controls which planes receive synthesized grain. Chroma grain requires 4:2:0 video with chroma measured during
denoising. Otherwise, only luma receives grain.

```shell
av-denoise synthesize av1-apply -i encoded.ivf --avds grain.avds -o grained.ivf --planes luma
```

### Fine Noise Floor

_Defaults to `0`_<br/>
_Supports values between `0` and `1`._

Controls how much uncorrelated white scan noise is stripped from the fitted grain texture. `0` reproduces the measured
texture faithfully. Values around `0.3` to `0.5` can soften harsh high-frequency scanner noise on coarse film scans
while keeping the measured grain strength.

```shell
av-denoise synthesize av1-apply -i encoded.ivf \
  --avds grain.avds \
  -o grained.ivf \
  --fine-noise-floor 0.3
```

### Static Grain Control

By default, `av-denoise` automatically detects scenes where the source grain stays frozen from frame to frame (such as
static title cards or frozen grain overlays) and holds one grain pattern across those frames.

- `--static`: Treats the entire clip as static grain.
- `--no-static`: Disables automatic static grain detection so only explicitly named scenes or frames are static.
- `--static-scenes`: Comma-separated scene numbers or inclusive `first:last` ranges (using the scene numbers printed by
  `synthesize report`).
- `--static-frames`: Comma-separated output frame numbers or inclusive `first:last` ranges (0-indexed).

```shell
av-denoise synthesize av1-apply \
  -i encoded.ivf \
  --avds grain.avds \
  -o grained.ivf \
  --no-static \
  --static-scenes 0,12:15
```

### Closed-Loop Refinement Options (`av1-apply --avds`)

- `--passes`: Maximum number of closed-loop refinement passes (`0` skips closed-loop refinement and applies the
  initial open-loop fit directly, still using GPU seed vetting when available with CPU fallback).
- `--window-frames`: Number of frames sampled per unconverged scene or segment (`8` to `48`).
- `--tolerance`: Relative luma sigma convergence tolerance (`0.01` to `0.5`).
- `--temp-dir`: Directory for temporary pass `.ivf` files (defaults to the system temporary directory).
