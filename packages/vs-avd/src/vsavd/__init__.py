from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from . import _plugin
from ._types import (
    Accelerators,
    ChannelMode,
    ChannelPlane,
    Nl4dPreset,
    Preset,
    StabilizeSmoothing,
    StabilizeStrength,
    Tune,
    WienerStrength,
)

if TYPE_CHECKING:
    # vapoursynth ships a vapoursynth.pyi stub but no py.typed marker, so mypy
    # refuses to read it. The `ignore_missing_imports` override in pyproject.toml
    # covers both that and the case where the package is absent entirely.
    import vapoursynth as vs

__all__ = [
    "Nlm",
    "NlmHQ",
    "Nl4d",
    "Preset",
    "Nl4dPreset",
    "ChannelMode",
    "ChannelPlane",
    "Tune",
    "WienerStrength",
    "StabilizeStrength",
    "StabilizeSmoothing",
]


def _nlmeans_filter() -> "vs.Function":
    """Returns the bound `avd.NLMeans` plugin function, loading the plugin first."""
    import vapoursynth as vs

    core = vs.core
    _plugin.ensure_loaded(core)
    return core.avd.NLMeans


def _nlmeans_hq_filter() -> "vs.Function":
    """Returns the bound `avd.NLMeansHQ` plugin function, loading the plugin first."""
    import vapoursynth as vs

    core = vs.core
    _plugin.ensure_loaded(core)
    return core.avd.NLMeansHQ


def _nl4d_filter() -> "vs.Function":
    """Returns the bound `avd.NL4D` plugin function, loading the plugin first."""
    import vapoursynth as vs

    core = vs.core
    _plugin.ensure_loaded(core)
    return core.avd.NL4D


def _forward(fn: "vs.Function", clip: "vs.VideoNode", /, **params: Any) -> "vs.VideoNode":
    """Calls `fn` with only the parameters the caller actually set."""
    return fn(clip, **{k: v for k, v in params.items() if v is not None})


def _coerce_channel_mode(value: ChannelMode | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return ",".join(value)


def _coerce_level_arg(name: str, value: str | int | None) -> str | None:
    """Validates and converts a level or preset argument to its plugin string form."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a string or integer, not bool")
    return str(value) if isinstance(value, int) else value


def Nlm(
    clip: "vs.VideoNode",
    *,
    preset: Preset | None = None,
    channel_mode: ChannelMode | None = None,
    device: str | None = None,
    strength: float | None = None,
    luma_strength: float | None = None,
    chroma_strength: float | None = None,
    prefilter: str | None = None,
    temporal_radius: int | None = None,
    search_radius: int | None = None,
    patch_radius: int | None = None,
    accelerators: list[Accelerators] | None = None,
    tune: Tune | None = None,
    deterministic: bool | None = None,
    **kwargs: Any,
) -> "vs.VideoNode":
    """
    Runs the NLMeans denoiser.

    `Nlm` is the regular NLMeans algorithm as originally defined in the paper.

    Args:
        clip: The input video node to denoise.
        preset: Preset name. Unset dials fall back to whatever the av-denoise binary defaults to.
        channel_mode: Which planes to filter, one of `"luma"`, `"chroma"`, `"luma,chroma"`, or a
            sequence of plane names such as `["luma", "chroma"]`.
        device: Compute device to run on, such as `"default"`, `"discrete:0"`, or `"integrated:0"`.
        strength: Overall filter strength. Mirrors FFmpeg's scaling.
        luma_strength: Strength override for the luma plane. Mirrors FFmpeg's scaling.
        chroma_strength: Strength override for the chroma planes. Mirrors FFmpeg's scaling.
        prefilter: Reference image prefilter used when comparing patches. Accepts `"none"`,
            `"nlm"`, `"nlm:<strength_scale>"`, or `"bilateral:<sigma_s>,<sigma_r>"`.
        temporal_radius: Number of neighbouring frames to include on each side. `0` disables
            temporal blending. Defaults to whatever `preset` selects.
        search_radius: Half-width of the spatial patch search window. Defaults to whatever
            `preset` selects.
        patch_radius: Half-width of each compared patch, giving `(2 * patch_radius + 1)` square
            patches.
        accelerators: The accelerators to try and use in the order to attempt.
        tune: Whether to tune kernels for this device. `"auto"` tunes inside the first frame request
            when nothing is stored, `"cached"` uses stored results only and `"off"` runs the untuned
            kernels. `AV_DENOISE_TUNE` overrides it.
        deterministic: Runs only kernels whose output is bit identical to the untuned ones.
        **kwargs: Further parameters reachable by name. Not recommended.

    Returns:
        A new `vs.VideoNode` holding the denoised clip.

    Raises:
        vs.Error: If a parameter that `Nlm` does not take is passed, or if the clip's format is not
            supported.
    """

    accelerators_string: str | None = None
    if accelerators is not None:
        accelerators_string = ",".join(accelerators)

    return _forward(
        _nlmeans_filter(),
        clip,
        preset=preset,
        channel_mode=_coerce_channel_mode(channel_mode),
        device=device,
        strength=strength,
        luma_strength=luma_strength,
        chroma_strength=chroma_strength,
        prefilter=prefilter,
        temporal_radius=temporal_radius,
        search_radius=search_radius,
        patch_radius=patch_radius,
        accelerators=accelerators_string,
        tune=tune,
        deterministic=deterministic,
        **kwargs,
    )


def NlmHQ(
    clip: "vs.VideoNode",
    *,
    preset: Preset | None = None,
    channel_mode: ChannelMode | None = None,
    device: str | None = None,
    sigma_scale: float | None = None,
    luma_sigma_scale: float | None = None,
    chroma_sigma_scale: float | None = None,
    strength: float | None = None,
    luma_strength: float | None = None,
    chroma_strength: float | None = None,
    prefilter: str | None = None,
    accelerators: list[Accelerators] | None = None,
    tune: Tune | None = None,
    deterministic: bool | None = None,
    **kwargs: Any,
) -> "vs.VideoNode":
    """
    Runs the NLMeans-HQ denoiser.

    `NlmHQ` measures the noise level per scene and uses that to drive filtering.

    Args:
        clip: The input video node to denoise.
        preset: Preset name. Unset dials fall back to whatever the av-denoise binary defaults to.
        channel_mode: Which planes to filter, one of `"luma"`, `"chroma"`, `"luma,chroma"`, or a
            sequence of plane names such as `["luma", "chroma"]`.
        device: Compute device to run on, such as `"default"`, `"discrete:0"`, or `"integrated:0"`.
        sigma_scale: Multiplier nudging the measured noise level up or down.
            This is the right dial to reach for when leftover grain survives filtering,
            rather than raising `strength`.
        luma_sigma_scale: Replaces `sigma_scale` for the luma plane only.
        chroma_sigma_scale: Replaces `sigma_scale` for the chroma planes only.
        strength: Overall filter strength. Raising this to fight leftover grain is the wrong move, grain
            that survives usually means the noise level read low, correcting `sigma_scale` is the right
            move instead.
        luma_strength: Strength override for the luma plane.
        chroma_strength: Strength override for the chroma planes.
        prefilter: Reference image prefilter used when comparing patches. Accepts `"none"`,
            `"nlm"`, `"nlm:<strength_scale>"`, or `"bilateral:<sigma_s>,<sigma_r>"`.
        accelerators: The accelerators to try and use in the order to attempt.
        tune: Whether to tune kernels for this device. `"auto"` tunes inside the first frame request
            when nothing is stored, `"cached"` uses stored results only and `"off"` runs the untuned
            kernels. `AV_DENOISE_TUNE` overrides it.
        deterministic: Runs only kernels whose output is bit identical to the untuned ones.
        **kwargs: Further parameters reachable by name, documented in the
            `av-denoise` CLI documentation under their flag names.

    Returns:
        A new `vs.VideoNode` holding the denoised clip.

    Raises:
        vs.Error: If a parameter that `NlmHQ` does not take is passed, or if the clip's format is
            not supported.
    """

    accelerators_string: str | None = None
    if accelerators is not None:
        accelerators_string = ",".join(accelerators)

    return _forward(
        _nlmeans_hq_filter(),
        clip,
        preset=preset,
        channel_mode=_coerce_channel_mode(channel_mode),
        device=device,
        sigma_scale=sigma_scale,
        luma_sigma_scale=luma_sigma_scale,
        chroma_sigma_scale=chroma_sigma_scale,
        strength=strength,
        luma_strength=luma_strength,
        chroma_strength=chroma_strength,
        prefilter=prefilter,
        accelerators=accelerators_string,
        tune=tune,
        deterministic=deterministic,
        **kwargs,
    )


def Nl4d(
    clip: "vs.VideoNode",
    *,
    preset: Nl4dPreset | None = None,
    channel_mode: ChannelMode | None = None,
    device: str | None = None,
    lambda_ht_scale: float | None = None,
    luma_lambda_ht_scale: float | None = None,
    chroma_lambda_ht_scale: float | None = None,
    wiener_strength: WienerStrength | None = None,
    luma_wiener_strength: WienerStrength | None = None,
    chroma_wiener_strength: WienerStrength | None = None,
    stabilize_strength: StabilizeStrength | None = None,
    stabilize_smoothing: StabilizeSmoothing | None = None,
    luma_stabilize_strength: StabilizeStrength | None = None,
    chroma_stabilize_strength: StabilizeStrength | None = None,
    luma_stabilize_smoothing: StabilizeSmoothing | None = None,
    chroma_stabilize_smoothing: StabilizeSmoothing | None = None,
    avds: str | os.PathLike[str] | None = None,
    accelerators: list[Accelerators] | None = None,
    tune: Tune | None = None,
    deterministic: bool | None = None,
    **kwargs: Any,
) -> "vs.VideoNode":
    """
    Runs the NL4D spatio-temporal denoiser.

    Args:
        clip: The input video node to denoise.
        preset: Preset name. NL4D runs only `"base"`.
        channel_mode: Which planes to filter, one of `"luma"`, `"chroma"`, `"luma,chroma"`, or a
            sequence of plane names such as `["luma", "chroma"]`.
        device: Compute device to run on, such as `"default"`, `"discrete:0"`, or `"integrated:0"`.
        lambda_ht_scale: Threshold multiplier a transform coefficient's estimated-noise standard deviations
            must clear to survive. This is the main dial, raising it removes more noise and takes more
            fine detail with it. Try it in steps of about 0.05.
        luma_lambda_ht_scale: Replaces `lambda_ht_scale` for the luma plane only.
        chroma_lambda_ht_scale: Replaces `lambda_ht_scale` for the chroma planes only.
        wiener_strength: Post-denoising frequency-domain temporal Wiener filter strength.
            Accepts `"off"`, an integer in `1..=10` (or its string form `"1"`..`"10"`), or a
            named alias (`"verylow"`, `"low"`, `"medium"`, `"high"`, `"veryhigh"`). Defaults to
            `"off"`.
        luma_wiener_strength: Replaces `wiener_strength` for the luma plane only. Accepts
            `"off"`, an integer in `1..=10` (or `"1"`..`"10"`), or a named alias.
        chroma_wiener_strength: Replaces `wiener_strength` for the chroma planes only. Accepts
            `"off"`, an integer in `1..=10` (or `"1"`..`"10"`), or a named alias.
        stabilize_strength: Post-denoising temporal stabilization strength. Accepts `"off"`,
            an integer in `1..=10` (or its string form `"1"`..`"10"`), or a named alias
            (`"verylow"`, `"low"`, `"medium"`, `"high"`, `"veryhigh"`). Defaults to `"off"`.
        stabilize_smoothing: Smoothing level relaxing temporal stabilization thresholds for
            deeper residual-grain cleanup. Accepts `"off"`, an integer in `0..=10` (or its string
            form `"0"`..`"10"`), or a named alias (`"verylow"`, `"low"`, `"medium"`, `"high"`,
            `"veryhigh"`). `"off"` / `0` (default) keeps the preset stabilization thresholds
            unchanged. Requires `stabilize_strength` when non-zero.
        luma_stabilize_strength: Replaces `stabilize_strength` for the luma plane only.
            Accepts `"off"`, an integer in `1..=10` (or `"1"`..`"10"`), or a named alias.
        chroma_stabilize_strength: Replaces `stabilize_strength` for the chroma planes only.
            Accepts `"off"`, an integer in `1..=10` (or `"1"`..`"10"`), or a named alias.
        luma_stabilize_smoothing: Replaces `stabilize_smoothing` for the luma plane only.
            Accepts `"off"`, an integer in `0..=10` (or `"0"`..`"10"`), or a named alias.
            Requires luma stabilization to be enabled when non-zero.
        chroma_stabilize_smoothing: Replaces `stabilize_smoothing` for the chroma planes only.
            Accepts `"off"`, an integer in `0..=10` (or `"0"`..`"10"`), or a named alias.
            Requires chroma stabilization to be enabled when non-zero.
        avds: Optional destination path for an `.avds` Parquet grain-data file. Streams grain
            measurements into a temporary file in the destination directory and atomically
            persists it once every frame of the clip has been rendered and served. Requires a
            constant-fps clip and luma denoising (`channel_mode` `"luma"` or `"luma,chroma"`).
        accelerators: The accelerators to try and use in the order to attempt.
        tune: Whether to tune kernels for this device. `"auto"` tunes inside the first frame request
            when nothing is stored, `"cached"` uses stored results only and `"off"` runs the untuned
            kernels. `AV_DENOISE_TUNE` overrides it.
        deterministic: Runs only kernels whose output is bit identical to the untuned ones.
        **kwargs: Further parameters reachable by name, documented in the
            `av-denoise` CLI documentation under their flag names.

    Returns:
        A new `vs.VideoNode` holding the denoised clip.

    Raises:
        vs.Error: If a parameter that does not apply to this filter is
            passed, or if the clip's format is not supported.
    """

    accelerators_string: str | None = None
    if accelerators is not None:
        accelerators_string = ",".join(accelerators)

    wiener_strength_value = _coerce_level_arg("wiener_strength", wiener_strength)
    luma_wiener_strength_value = _coerce_level_arg("luma_wiener_strength", luma_wiener_strength)
    chroma_wiener_strength_value = _coerce_level_arg("chroma_wiener_strength", chroma_wiener_strength)
    stabilize_strength_value = _coerce_level_arg("stabilize_strength", stabilize_strength)
    luma_stabilize_strength_value = _coerce_level_arg("luma_stabilize_strength", luma_stabilize_strength)
    chroma_stabilize_strength_value = _coerce_level_arg(
        "chroma_stabilize_strength", chroma_stabilize_strength
    )
    stabilize_smoothing_value = _coerce_level_arg("stabilize_smoothing", stabilize_smoothing)
    luma_stabilize_smoothing_value = _coerce_level_arg("luma_stabilize_smoothing", luma_stabilize_smoothing)
    chroma_stabilize_smoothing_value = _coerce_level_arg(
        "chroma_stabilize_smoothing", chroma_stabilize_smoothing
    )

    avds_path: str | None = None
    if avds is not None:
        raw_avds = os.fspath(avds)
        if not isinstance(raw_avds, str):
            raise TypeError("avds must be a str or os.PathLike[str]")
        avds_path = raw_avds

    return _forward(
        _nl4d_filter(),
        clip,
        preset=preset,
        channel_mode=_coerce_channel_mode(channel_mode),
        device=device,
        lambda_ht_scale=lambda_ht_scale,
        luma_lambda_ht_scale=luma_lambda_ht_scale,
        chroma_lambda_ht_scale=chroma_lambda_ht_scale,
        wiener_strength=wiener_strength_value,
        luma_wiener_strength=luma_wiener_strength_value,
        chroma_wiener_strength=chroma_wiener_strength_value,
        stabilize_strength=stabilize_strength_value,
        stabilize_smoothing=stabilize_smoothing_value,
        luma_stabilize_strength=luma_stabilize_strength_value,
        chroma_stabilize_strength=chroma_stabilize_strength_value,
        luma_stabilize_smoothing=luma_stabilize_smoothing_value,
        chroma_stabilize_smoothing=chroma_stabilize_smoothing_value,
        avds=avds_path,
        accelerators=accelerators_string,
        tune=tune,
        deterministic=deterministic,
        **kwargs,
    )
