from __future__ import annotations

import gc
import random
from typing import get_args

import pytest
import vapoursynth as vs
from vsavd import Nl4d, Nlm, NlmHQ
from vsavd._types import (
    ChannelModeName,
    Nl4dPreset,
    Preset,
    StabilizeSmoothingLevel,
    StabilizeSmoothingName,
    StabilizeSmoothingNumericStr,
    StabilizeStrengthLevel,
    StabilizeStrengthName,
    StabilizeStrengthNumericStr,
    WienerStrengthLevel,
    WienerStrengthName,
    WienerStrengthNumericStr,
)

core = vs.core


def synthetic_clip(width=64, height=48, length=8, fmt=vs.YUV420P8, seed=7):
    """A deterministic noisy clip, scaled to the format's bit depth.

    Each frame is a spatial ramp offset by the frame number plus noise
    drawn from a generator seeded on `(seed, n)`, so a frame's content
    depends only on its own index and never on request order.
    """
    base = core.std.BlankClip(width=width, height=height, length=length, format=fmt)

    def draw(n, f):
        out = f.copy()
        rng = random.Random(f"{seed}:{n}")
        bits = out.format.bits_per_sample
        max_val = (1 << bits) - 1
        scale = max_val / 255
        for plane in range(out.format.num_planes):
            p = out[plane]
            h, w = p.shape
            for y in range(h):
                for x in range(w):
                    ramp = ((y + x) + n * 3) % 200
                    noise = rng.randint(-12, 12)
                    p[y, x] = max(0, min(max_val, int(round((ramp + noise) * scale))))
        return out

    return core.std.ModifyFrame(base, base, draw)


def _assert_shape_preserved(out, src):
    assert out.format.id == src.format.id
    assert out.num_frames == src.num_frames
    assert out.fps == src.fps
    for n in (0, 3, 7):
        frame = out.get_frame(n)
        assert frame.width == src.width
        assert frame.height == src.height


@pytest.mark.gpu
def test_nlm_renders_and_preserves_clip_properties():
    src = synthetic_clip()
    out = Nlm(src)
    _assert_shape_preserved(out, src)


@pytest.mark.gpu
def test_nlmhq_renders_and_preserves_clip_properties():
    src = synthetic_clip()
    out = NlmHQ(src)
    _assert_shape_preserved(out, src)


@pytest.mark.gpu
def test_nl4d_renders_and_preserves_clip_properties():
    src = synthetic_clip()
    out = Nl4d(src)
    _assert_shape_preserved(out, src)


def _plane_mean(frame, plane):
    samples = frame[plane]
    height, width = samples.shape
    total = 0.0
    for y in range(height):
        for x in range(width):
            total += samples[y, x]
    return total / (height * width)


@pytest.mark.gpu
@pytest.mark.parametrize("fmt", [vs.YUV420PS, vs.YUV444PS])
def test_float_clips_render_and_keep_their_format(fmt):
    src = synthetic_clip()
    src_float = core.resize.Point(src, format=fmt)
    source_frame = src_float.get_frame(3)

    for denoiser in (Nlm, Nl4d):
        out = denoiser(src_float)
        _assert_shape_preserved(out, src_float)
        out_frame = out.get_frame(3)

        for plane in (1, 2):
            source_mean = _plane_mean(source_frame, plane)
            out_mean = _plane_mean(out_frame, plane)
            assert -0.5 < out_mean < 0.5
            assert abs(out_mean - source_mean) < 0.05, (plane, out_mean, source_mean)


@pytest.mark.gpu
def test_every_preset_literal_is_accepted():
    """_types.Preset duplicates strings the plugin owns. Prove they agree."""
    src = synthetic_clip()
    for preset in get_args(Preset):
        NlmHQ(src, preset=preset).get_frame(0)
    for preset in get_args(Nl4dPreset):
        Nl4d(src, preset=preset).get_frame(0)


@pytest.mark.gpu
def test_nl4d_rejects_presets_other_than_base():
    src = synthetic_clip()
    for preset in set(get_args(Preset)) - set(get_args(Nl4dPreset)):
        with pytest.raises(vs.Error, match="only runs the base preset"):
            Nl4d(src, preset=preset).get_frame(0)


@pytest.mark.gpu
def test_every_channel_mode_literal_is_accepted():
    """_types.ChannelModeName duplicates strings the plugin owns. Prove they agree."""
    src = synthetic_clip()
    for mode in get_args(ChannelModeName):
        Nl4d(src, channel_mode=mode).get_frame(0)


@pytest.mark.gpu
def test_a_444_source_accepts_luma_chroma():
    src = synthetic_clip(fmt=vs.YUV444P8)
    Nl4d(src, channel_mode="luma,chroma").get_frame(0)


@pytest.mark.gpu
def test_an_unknown_preset_is_rejected():
    """Without this, test_every_preset_literal_is_accepted would pass

    even if Preset's strings were wrong, as long as the plugin accepted
    anything at all.
    """
    src = synthetic_clip()
    with pytest.raises(Exception):
        Nl4d(src, preset="ludicrous").get_frame(0)


@pytest.mark.gpu
def test_an_unknown_channel_mode_is_rejected():
    """Same guard as the preset case, for ChannelMode."""
    src = synthetic_clip()
    with pytest.raises(Exception):
        Nl4d(src, channel_mode="ludicrous").get_frame(0)


@pytest.mark.gpu
def test_every_stabilize_strength_literal_is_accepted():
    src = synthetic_clip()
    for value in (
        *get_args(StabilizeStrengthName),
        *get_args(StabilizeStrengthLevel),
        *get_args(StabilizeStrengthNumericStr),
    ):
        Nl4d(src, stabilize_strength=value).get_frame(0)


@pytest.mark.gpu
def test_stabilize_strength_alias_matches_numeric_level_bit_identical():
    src = synthetic_clip()
    f_alias = Nl4d(src, stabilize_strength="medium", deterministic=True).get_frame(3)
    f_num = Nl4d(src, stabilize_strength=6, deterministic=True).get_frame(3)
    for plane in (0, 1, 2):
        assert f_alias[plane].tolist() == f_num[plane].tolist()


@pytest.mark.gpu
@pytest.mark.parametrize("value", [0, 11, -1, "0", "11", "extreme"])
def test_nl4d_rejects_invalid_stabilize_strength(value):
    src = synthetic_clip()
    with pytest.raises(vs.Error, match="stabilize_strength"):
        Nl4d(src, stabilize_strength=value).get_frame(0)


@pytest.mark.gpu
def test_every_stabilize_smoothing_literal_is_accepted():
    src = synthetic_clip()
    for value in (
        *get_args(StabilizeSmoothingName),
        *get_args(StabilizeSmoothingLevel),
        *get_args(StabilizeSmoothingNumericStr),
    ):
        Nl4d(src, stabilize_strength=6, stabilize_smoothing=value).get_frame(0)
    for off_val in (0, "0", "off"):
        Nl4d(src, stabilize_smoothing=off_val).get_frame(0)
        Nl4d(src, stabilize_strength="off", stabilize_smoothing=off_val).get_frame(0)


@pytest.mark.gpu
def test_stabilize_smoothing_alias_matches_numeric_level_bit_identical():
    src = synthetic_clip()
    f_alias = Nl4d(src, stabilize_strength=6, stabilize_smoothing="medium", deterministic=True).get_frame(3)
    f_num = Nl4d(src, stabilize_strength=6, stabilize_smoothing=6, deterministic=True).get_frame(3)
    for plane in (0, 1, 2):
        assert f_alias[plane].tolist() == f_num[plane].tolist()

    f_off_alias = Nl4d(src, stabilize_strength=6, stabilize_smoothing="off", deterministic=True).get_frame(3)
    f_off_num = Nl4d(src, stabilize_strength=6, stabilize_smoothing=0, deterministic=True).get_frame(3)
    for plane in (0, 1, 2):
        assert f_off_alias[plane].tolist() == f_off_num[plane].tolist()


@pytest.mark.gpu
def test_stabilize_smoothing_zero_matches_unset_bit_identical():
    src = synthetic_clip()
    f_zero = Nl4d(src, stabilize_strength=6, stabilize_smoothing=0, deterministic=True).get_frame(3)
    f_unset = Nl4d(src, stabilize_strength=6, deterministic=True).get_frame(3)
    for plane in (0, 1, 2):
        assert f_zero[plane].tolist() == f_unset[plane].tolist()


@pytest.mark.gpu
def test_nl4d_rejects_invalid_stabilize_smoothing():
    src = synthetic_clip()
    for nonzero in (5, "5", "medium"):
        with pytest.raises(vs.Error, match="stabilize_smoothing"):
            Nl4d(src, stabilize_smoothing=nonzero).get_frame(0)
        with pytest.raises(vs.Error, match="stabilize_smoothing"):
            Nl4d(src, stabilize_strength="off", stabilize_smoothing=nonzero).get_frame(0)
    for bad in (-1, 11, "-1", "11", "extreme"):
        with pytest.raises(vs.Error, match="stabilize_smoothing"):
            Nl4d(src, stabilize_strength=6, stabilize_smoothing=bad).get_frame(0)


@pytest.mark.gpu
def test_nl4d_per_plane_stabilize_renders_and_isolates_planes():
    src = synthetic_clip()
    f_off = Nl4d(src, deterministic=True).get_frame(3)
    f_six = Nl4d(src, stabilize_strength=6, deterministic=True).get_frame(3)
    f_eight_five = Nl4d(src, stabilize_strength=8, stabilize_smoothing=5, deterministic=True).get_frame(3)

    f_luma_only = Nl4d(
        src,
        luma_stabilize_strength=6,
        chroma_stabilize_strength="off",
        deterministic=True,
    ).get_frame(3)
    assert f_luma_only[0].tolist() == f_six[0].tolist()
    assert f_luma_only[1].tolist() == f_off[1].tolist()
    assert f_luma_only[2].tolist() == f_off[2].tolist()

    f_chroma_only = Nl4d(
        src,
        chroma_stabilize_strength=8,
        chroma_stabilize_smoothing=5,
        deterministic=True,
    ).get_frame(3)
    assert f_chroma_only[0].tolist() == f_off[0].tolist()
    assert f_chroma_only[1].tolist() == f_eight_five[1].tolist()
    assert f_chroma_only[2].tolist() == f_eight_five[2].tolist()


@pytest.mark.gpu
def test_nl4d_per_plane_stabilize_rejects_invalid_and_unused_combinations():
    src = synthetic_clip()
    with pytest.raises(vs.Error, match="chroma_stabilize_smoothing"):
        Nl4d(src, chroma_stabilize_smoothing=5).get_frame(0)
    with pytest.raises(vs.Error, match="luma_stabilize_smoothing"):
        Nl4d(
            src,
            stabilize_strength=8,
            luma_stabilize_strength="off",
            luma_stabilize_smoothing=3,
        ).get_frame(0)
    with pytest.raises(vs.Error, match="chroma_stabilize_strength"):
        Nl4d(src, channel_mode="luma", chroma_stabilize_strength=4).get_frame(0)


_TUNE_SCRIPT = """
import vapoursynth as vs
from vsavd import Nl4d

core = vs.core
clip = core.std.BlankClip(width=256, height=144, length=10000000, format=vs.YUV420P8, color=[90, 120, 130])
out = Nl4d(clip, tune="auto")
for n in (0, 5, 15):
    frame = out.get_frame(n)
    assert frame.width == 256 and frame.height == 144
print("rendered")
"""


@pytest.mark.gpu
def test_auto_tuning_runs_in_the_first_frame_request(tmp_path):
    """Runs in a subprocess with its own kernel cache, because tuning is off for this process.

    The clip claims ten million frames so the tuning budget clears its floor. Only three are rendered.
    """
    import os
    import subprocess
    import sys

    env = {key: value for key, value in os.environ.items() if key != "AV_DENOISE_TUNE"}
    env["AV_DENOISE_CACHE"] = str(tmp_path)

    result = subprocess.run(
        [sys.executable, "-c", _TUNE_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 0, result.stderr
    assert "rendered" in result.stdout
    stored = list(tmp_path.glob("**/tune/*.json"))
    assert stored, f"no tuning result was stored under {tmp_path}: {result.stderr}"


@pytest.mark.gpu
def test_nl4d_avds_complete_render_writes_parquet(tmp_path):
    src = synthetic_clip(length=8)
    target = tmp_path / "out.avds"
    out = Nl4d(src, avds=target)
    for n in range(out.num_frames):
        out.get_frame(n)

    assert target.exists()
    data = target.read_bytes()
    assert data.startswith(b"PAR1")
    assert data.endswith(b"PAR1")
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.gpu
def test_nl4d_avds_incomplete_render_leaves_no_files(tmp_path):
    src = synthetic_clip(length=8)
    target = tmp_path / "incomplete.avds"
    out = Nl4d(src, avds=target)
    out.get_frame(0)
    del out
    gc.collect()

    assert list(tmp_path.iterdir()) == []


@pytest.mark.gpu
def test_nl4d_avds_rejects_invalid_configs(tmp_path):
    src = synthetic_clip(length=8)

    with pytest.raises(vs.Error):
        Nl4d(src, avds=tmp_path / "missing" / "out.avds")

    with pytest.raises(vs.Error, match="chroma"):
        Nl4d(src, channel_mode="chroma", avds=tmp_path / "chroma.avds")

    clip_24fps = core.std.BlankClip(width=64, height=48, length=4, format=vs.YUV420P8, fpsnum=24, fpsden=1)
    clip_30fps = core.std.BlankClip(width=64, height=48, length=4, format=vs.YUV420P8, fpsnum=30, fpsden=1)
    vfr_clip = core.std.Splice([clip_24fps, clip_30fps], mismatch=True)
    assert vfr_clip.fps_num == 0 and vfr_clip.fps_den == 0
    with pytest.raises(vs.Error, match="constant frame rate"):
        Nl4d(vfr_clip, avds=tmp_path / "vfr.avds")

    with pytest.raises(vs.Error):
        Nlm(src, avds=str(tmp_path / "nlm.avds"))

    with pytest.raises(vs.Error):
        NlmHQ(src, avds=str(tmp_path / "nlmhq.avds"))


@pytest.mark.gpu
def test_every_wiener_strength_literal_is_accepted():
    src = synthetic_clip()
    for value in (
        *get_args(WienerStrengthName),
        *get_args(WienerStrengthLevel),
        *get_args(WienerStrengthNumericStr),
    ):
        Nl4d(src, wiener_strength=value).get_frame(0)


@pytest.mark.gpu
def test_wiener_strength_alias_matches_numeric_level_bit_identical():
    src = synthetic_clip()
    f_alias = Nl4d(src, wiener_strength="medium", deterministic=True).get_frame(3)
    f_num = Nl4d(src, wiener_strength=6, deterministic=True).get_frame(3)
    for plane in (0, 1, 2):
        assert f_alias[plane].tolist() == f_num[plane].tolist()


@pytest.mark.gpu
@pytest.mark.parametrize("value", [0, 11, -1, "0", "11", "extreme"])
def test_nl4d_rejects_invalid_wiener_strength(value):
    src = synthetic_clip()
    with pytest.raises(vs.Error, match="wiener_strength"):
        Nl4d(src, wiener_strength=value).get_frame(0)


@pytest.mark.gpu
def test_nl4d_per_plane_wiener_renders_and_isolates_planes():
    src = synthetic_clip()
    f_off = Nl4d(src, deterministic=True).get_frame(3)
    f_six = Nl4d(src, wiener_strength=6, deterministic=True).get_frame(3)
    f_eight = Nl4d(src, wiener_strength=8, deterministic=True).get_frame(3)

    f_luma_only = Nl4d(
        src,
        luma_wiener_strength=6,
        chroma_wiener_strength="off",
        deterministic=True,
    ).get_frame(3)
    assert f_luma_only[0].tolist() == f_six[0].tolist()
    assert f_luma_only[1].tolist() == f_off[1].tolist()
    assert f_luma_only[2].tolist() == f_off[2].tolist()

    f_chroma_only = Nl4d(
        src,
        chroma_wiener_strength=8,
        deterministic=True,
    ).get_frame(3)
    assert f_chroma_only[0].tolist() == f_off[0].tolist()
    assert f_chroma_only[1].tolist() == f_eight[1].tolist()
    assert f_chroma_only[2].tolist() == f_eight[2].tolist()

    three_stage = Nl4d(src, wiener_strength=6, stabilize_strength=4, deterministic=True)
    _assert_shape_preserved(three_stage, src)


@pytest.mark.gpu
def test_nl4d_per_plane_wiener_rejects_unused_channel_mode():
    src = synthetic_clip()
    with pytest.raises(vs.Error, match="chroma_wiener_strength"):
        Nl4d(src, channel_mode="luma", chroma_wiener_strength=4).get_frame(0)
    with pytest.raises(vs.Error, match="luma_wiener_strength"):
        Nl4d(src, channel_mode="chroma", luma_wiener_strength=4).get_frame(0)
