# Tuning guide for CLI

Even though we provide `presets` as a convenient way to adjust quality VS speed, you can get a lot more performance
for a given quality by making some adjustments if you're willing to put in the time to tune it manually. Assuming
the defaults don't give you want out of the box.

Each algorithm wants you to use a slightly different set of options for tuning, so it is important to make sure
you're following the guide for the algorithm you're using specifically.

> [!CAUTION]
> Tuning guides for other algorithms like BM3D, etc... Will **not** transfer over.

> [!IMPORTANT]
> Each algorithm has limitations, NLMeans can only ever really do a very light denoise without producing perceptible
> detail loss. Often it is better to just go up to NLMeans-HQ, or from NLMeans-HQ to NL4D rather than spending
> lots of additional time trying to tune an algorithm that has hit is fundamental limitations.
>
> For more info consider reading the "How it works" sections of our
> **[Choosing an algorithm](CHOOSING_AN_ALGORITHM.md)** docs.

## Nl4d

```bash
av-denoise nl4d --input noisy.mkv | ffmpeg -f yuv4mpegpipe -i - -c:v ffv1 clean.mkv
```

NL4D runs the `base` and `slow` presets. `slow` widens the search for motion blocks whose match
fails, up to `--mc-max-search-escalation` (8), and runs slower. `--temporal-radius` sets how many
neighbouring frames are searched on each side, between 1 and 8, and defaults to 2. NL4D always needs
at least 1, since it has nothing to group without neighbours.

### The NL4D dials

**`--lambda-ht-scale` is the main dial.** The threshold it scales is how many standard deviations
of estimated noise a transform coefficient has to clear to survive, so raising the scale removes
more noise and takes more fine detail with it. Move in steps of **0.05 to 0.1** and judge by eye,
before you consider raising `--temporal-radius`.
You should try this parameter before touching the absolute values, since luma and chroma start
from different defaults and the scale keeps that separation.

**`--lambda-ht` sets those thresholds outright.** The defaults are 4.158 for luma and 3.234 for chroma.
`--luma-lambda-ht` and `--chroma-lambda-ht` pin one plane without touching the other, and `--lambda-ht-scale` still
applies on top of whatever is pinned.

**The per-plane scales move one plane on its own.** `--luma-lambda-ht-scale` and
`--chroma-lambda-ht-scale` replace `--lambda-ht-scale` for one plane. `--luma-sigma-scale` and
`--chroma-sigma-scale` replace `--sigma-scale` in the same way. A plane without its own scale uses
the shared one, so you can push one plane harder without working out its absolute threshold.

```bash
av-denoise nl4d --lambda-ht-scale 1.1 --chroma-lambda-ht-scale 0.95 --input noisy.mkv > clean.y4m
```

**`--spatial-radius` is the speed dial.** The centre-frame search covers `(2 * radius + 1)^2`
positions, so it dominates the work. Dropping it from 9 to 6 roughly halves the candidates.

**`--field-lambda` pulls each block's motion vector toward its neighbours.** `1.0` (the library
default) is the shipped calibration and smooths the tracked field, more strongly as the noise
grows. Raise it further on noisy or flat content where vectors wander, at the cost of following
small objects less closely. `0` turns the smoothing off and leaves the tracked field as it is.

**`--no-noise-map` turns off the luma noise map.** The noise map is on by default. It sets the
luma threshold from a per-8x8-cell noise level read from the frames around each frame, capped where
a faint texture persists. Turning it off also turns off the luma colour gains. Chroma thresholds
always follow each plane's colour grain.

**`--no-frame-spectrum` turns off the frame spectrum.** It is on by default. It raises the luma
threshold per frequency band on frames whose grain is stronger than their neighbours', which evens
out grain that pulses from frame to frame. It works apart from the noise map, so `--no-noise-map`
leaves it on.

**`--no-texture-guard` turns off the texture guard.** It is on by default. It lowers the luma
noise map where faint still texture holds across frames, keeping all but 5% of that texture's
energy above the threshold. It only acts with the noise map on, so `--no-noise-map` turns it off
too.

**`--no-pooled-threshold` turns off the pooled threshold.** It is on by default. Each frequency
is judged together with its neighbours rather than alone, so faint lines and fine texture
survive where each frequency on its own would fall under the threshold.

**`--export-avds <PATH>` keeps the look of film grain.** It writes the source's grain, measured
during the run, to a grain data file at PATH. `av-denoise synthesize av1-fgs` then turns the file
into an AV1 film grain table, which describes all of the source's grain on each plane, as one
frame shows it. The table leaves nothing out for the grain the output keeps, since an encode
removes most of it. `--planes luma` leaves chroma grain out, and so does a source that is not
4:2:0 or a run that did not denoise chroma. Add the table to a finished AV1 encode with
`regrain apply --static-grain`. Every table needs `--static-grain`, moving grain included, because
it keeps the seed each entry carries and each entry's strength is fitted to that seed. The decoder
then adds matching grain back, so the encode stays clean while the picture keeps its grain. SVT-AV1's
`--fgs-table` and `grav1synth apply` apply only the table's first entry to every frame, so they
suit a single-scene table only. The y4m output is the same with or without the flag. It is
rejected with `--channel-mode chroma`, and a failed run leaves no file.

Grain that stays the same from frame to frame is detected and held still. These
`synthesize av1-fgs` flags change that. `--static` holds the whole clip, `--no-static` turns
detection off, and `--static-scenes` and `--static-frames` declare scenes and frames of static
grain.

`--fine-noise-floor` on `synthesize av1-fgs` sets how much of the fine, fresh scan noise floor is
left out of the grain's texture. The floor is the white, uncorrelated part of the measured grain,
so a higher value leans the texture towards the textured grain. The grain keeps its measured
strength. It defaults to 0.5, and 0 leaves the texture as the run measured it.

`--strength` on `synthesize av1-fgs` multiplies the grain std of every plane that gets grain. The
table matches the source's grain at 1, the default. The dial is the lever for an encode that keeps
some grain itself, or for a result that looks too grainy. It takes values between 0 and 4.
See [Grain data and `av-denoise synthesize`](TUTORIAL-CLI.md#grain-data-and-av-denoise-synthesize)
for every option.

The table's timestamps count the run's output frames from 0 at the source frame rate. It fits
constant frame rate sources, and encodes of the run's output. It does not fit variable frame rate
sources, or an encode of the original file when av-denoise dropped frames that carried no picture.

### What not to touch in NL4D

- **`--sigma`** pins the noise level to a fixed value and turns the per-scene measurement off
  entirely. `--sigma-scale` keeps the measurement and nudges it, which is almost always what you
  actually want.
- **`--c-min`** skips a neighbour block below its confidence floor entirely. A skip that leaves a
  volume short of frames makes its group filter from the centre frame alone, so this can change
  the output.
- **`--thsad-scale`, `--mc-blksize`, `--mc-overlap`, `--mc-search`, `--mc-max-search-escalation`,
  `--mc-pyramid-levels`** tune the motion machinery's internals, changing any of these will likely
  invalidate all other defaults.
- **`--sigma-scale`**, and it does something different. The lambda dials decide how
  aggressive to be at a given noise level. `--sigma-scale` corrects the noise level itself. That
  estimate also feeds the motion confidence scoring, so when the whole result reads uniformly
  under- or over-cleaned, correcting the level fixes the cause rather than the symptom.
  Be aware that the sigma estimator is generally very accurate, and you want to reduce the `--lambda-ht-scale`
  rather than adjust the `--sigma-scale` due to the extent the sigma estimation impacts the algorithm.

## NLMeans

```bash
av-denoise nlmeans --input noisy.mkv | ffmpeg -f yuv4mpegpipe -i - -c:v ffv1 clean.mkv
```

`--preset` picks the variant as well as the window: `veryfast` runs the `fast` variant with no
temporal window at all, and everything above it runs NLMeans-HQ with a window from 3 frames at `fast`
to 17 at `veryslow`. With `--motion-compensation`, `slow` and `veryslow` also widen the search for
motion blocks whose match fails, up to `--mc-max-search-escalation` (8), and run slower.

| Symptom                        | First thing to try                 | Second                      |
|--------------------------------|------------------------------------|-----------------------------|
| Grain or noise still visible   | `--hq-sigma-scale 1.1`             | one preset higher           |
| Fine texture getting scrubbed  | `--hq-sigma-scale 0.9`             | lower `--strength` slightly |
| Smearing or ghosting on motion | `--motion-compensation`            | one preset lower            |
| Colour speckle survives        | `--chroma-strength` up             | -                           |
| Too slow                       | check the GPU is actually selected | one preset lower            |


### Still too noisy

Work through these in order.

1. **Nudge `--hq-sigma-scale` up** (try 1.1, then 1.2). This tells the denoiser the noise is a
   little stronger than it measured, and everything downstream (strength, patch matching, motion
   confidence) adapts together. Increase in steps of 0.1, judging by eye each time. It costs
   nothing in throughput, which is why it comes first. When only one plane looks noisy,
   `--luma-hq-sigma-scale` or `--chroma-hq-sigma-scale` nudges that plane alone.
2. **Enable `--motion-compensation`** on footage with fast movement, so the temporal window keeps
   finding usable matches instead of falling back to the current frame.
   * For **Anime** sources, you may not want to enable this option. Anime sources typically cope with
    high motion much more effectively, and introducing motion compensation can work against you.
3. **Go up a preset.** Noise and grain are independent frame to frame, so a deeper temporal
   window removes them more effectively than any strength increase. This is the strongest lever in
   the tool, and the most expensive, so save it for once the scale has stopped helping.

### Losing detail

The same dial works the other way: `--hq-sigma-scale 0.9` tells NLMeans-HQ the source is cleaner than measured.

The rule of thumb for choosing between the two:

- `--hq-sigma-scale` says *how noisy the source really is*
- `--strength` / `--luma-strength` / `--chroma-strength` says *how aggressively to clean at that noise level*.
    * Remember that strength for luma and chroma planes are different. You should use this as a last resort.

**Prefer the sigma scale first.** The noise level also steers patch matching and motion confidence, so correcting it
fixes the cause rather than the symptom.

### Common situations

> [!IMPORTANT]
> These points assume that you have already tried with the base defaults.

- **Old live action, heavy film grain.** Real grain is spatially correlated and hides from naive
  estimators. The estimator here measures it from frame-to-frame residuals, so if the result reads
  slightly weak to your eye, `--hq-sigma-scale 1.1` is the intended fix. Add
  `--motion-compensation` next, and only then go up a preset.
- **Colour speckle.** Chroma already gets its own measured strength, but stubborn colour noise can
  take `--chroma-strength` above the default without touching luma.
- **Fast motion looks smeary.** Enable `--motion-compensation` first. If a scene still trails,
  drop one preset (a shallower window has less material to mis-blend).

### What not to touch in NLMeans

These exist for debugging, calibration work, and unusual sources. Reaching for these usually
makes things worse.

- **`--hq-sigma`** pins the noise level to a fixed value, which disables the per-scene measurement
  entirely. `--hq-sigma-scale` keeps the measurement and nudges it, which is almost always what
  you actually want.
- **Raising `--strength` to fight leftover grain.** Grain that survives means the noise level read
  low, and extra strength scrubs detail before it removes grain. Fix the level
  (`--hq-sigma-scale`) instead.
- **`--hq-no-noise-floor`, `--hq-no-auto-strength`, `--hq-no-temporal-confidence`** switch off
  measured machinery. They are comparison and debugging switches, not quality options.
- **`--hq-thsad-scale`, `--mc-blksize`, `--mc-overlap`, `--mc-search`, `--mc-max-search-escalation`,
  `--mc-pyramid-levels`** tune the motion machinery's internals. The defaults are calibrated together.
- **`--prefilter`** (the NLMeans pilot and bilateral modes) changes what patch matching sees, and
  under NLMeans-HQ's calibrated automatic handling both modes measured neutral at best on
  default settings. They exist for experimentation and for library users supplying their own
  reference clip, not as a default quality upgrade.
- **`--search-radius` and `--patch-radius`** reshape the whole matching problem, and every other
  default is tuned around them. Cost grows quadratically with the search radius, and the presets
  already adjust these parameters based on exhaustive tuning.
- **`--device cpu`** selects a software device where the platform offers one, such as lavapipe
  under Vulkan. It is for testing the pipeline, not for real encodes.
