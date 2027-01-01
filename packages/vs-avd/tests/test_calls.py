from __future__ import annotations

import inspect
import os
import pathlib

import pytest
import vsavd
from vsavd import Nl4d, Nlm, NlmHQ


class FakePlugin:
    """Records the call the wrapper makes, standing in for the real filter."""

    def __init__(self):
        self.calls = []

    def __call__(self, clip, **kwargs):
        self.calls.append((clip, kwargs))
        return clip


@pytest.fixture
def fake():
    return FakePlugin()


def test_nlm_calls_nlmeans(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    monkeypatch.setattr("vsavd._nlmeans_hq_filter", lambda: pytest.fail("Nlm called NLMeansHQ"))
    Nlm("clip")
    assert len(fake.calls) == 1


def test_nlmhq_calls_nlmeanshq(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nlmeans_hq_filter", lambda: fake)
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: pytest.fail("NlmHQ called NLMeans"))
    NlmHQ("clip")
    assert len(fake.calls) == 1


def test_no_defaults_are_injected(fake, monkeypatch):
    """Unset parameters must not reach the plugin at all.

    Core's preset tables are the single source of truth for defaults.
    A default declared here would be a second place for them to live.
    """
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    Nlm("clip")
    _, kwargs = fake.calls[0]
    assert kwargs == {}, f"unexpected arguments forwarded: {kwargs}"


def test_nl4d_forwards_no_arguments_when_none_are_set(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip")
    _, kwargs = fake.calls[0]
    assert kwargs == {}, f"unexpected arguments forwarded: {kwargs}"


def test_set_parameters_are_forwarded(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", preset="base", lambda_ht_scale=1.1)
    _, kwargs = fake.calls[0]
    assert kwargs == {"preset": "base", "lambda_ht_scale": 1.1}


def test_nl4d_forwards_per_plane_scales(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", luma_sigma_scale=1.2, chroma_lambda_ht_scale=0.9)
    _, kwargs = fake.calls[0]
    assert kwargs == {"luma_sigma_scale": 1.2, "chroma_lambda_ht_scale": 0.9}


def test_nlmhq_forwards_per_plane_sigma_scales(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nlmeans_hq_filter", lambda: fake)
    NlmHQ("clip", luma_sigma_scale=1.2, chroma_sigma_scale=0.8)
    _, kwargs = fake.calls[0]
    assert kwargs == {"luma_sigma_scale": 1.2, "chroma_sigma_scale": 0.8}


def test_nl4d_forwards_frame_spectrum_as_a_bool(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", frame_spectrum=False)
    _, kwargs = fake.calls[0]
    assert kwargs == {"frame_spectrum": False}


def test_nl4d_hidden_params_are_not_typed_parameters():
    parameters = inspect.signature(Nl4d).parameters
    for name in (
        "lambda_ht",
        "sigma_scale",
        "luma_sigma_scale",
        "chroma_sigma_scale",
        "spatial_radius",
        "frame_spectrum",
        "pooled_threshold",
    ):
        assert name not in parameters, name


def test_nl4d_hidden_params_forward_verbatim_via_kwargs(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d(
        "clip",
        lambda_ht=2.5,
        sigma_scale=1.2,
        luma_sigma_scale=1.1,
        chroma_sigma_scale=0.9,
        spatial_radius=6,
        frame_spectrum=False,
        pooled_threshold=False,
    )
    _, kwargs = fake.calls[0]
    assert kwargs == {
        "lambda_ht": 2.5,
        "sigma_scale": 1.2,
        "luma_sigma_scale": 1.1,
        "chroma_sigma_scale": 0.9,
        "spatial_radius": 6,
        "frame_spectrum": False,
        "pooled_threshold": False,
    }


def test_nl4d_typed_parameters_match_visible_cli_flags():
    params = inspect.signature(Nl4d).parameters
    keyword_only = [name for name, param in params.items() if param.kind is inspect.Parameter.KEYWORD_ONLY]
    assert keyword_only == [
        "preset",
        "channel_mode",
        "device",
        "lambda_ht_scale",
        "luma_lambda_ht_scale",
        "chroma_lambda_ht_scale",
        "wiener_strength",
        "luma_wiener_strength",
        "chroma_wiener_strength",
        "stabilize_strength",
        "stabilize_smoothing",
        "luma_stabilize_strength",
        "chroma_stabilize_strength",
        "luma_stabilize_smoothing",
        "chroma_stabilize_smoothing",
        "avds",
        "accelerators",
        "tune",
        "deterministic",
    ]
    for name in keyword_only:
        assert params[name].default is None, name
    assert params["kwargs"].kind is inspect.Parameter.VAR_KEYWORD


def test_nlmhq_typed_parameters_match_visible_cli_flags():
    params = inspect.signature(NlmHQ).parameters
    keyword_only = [name for name, param in params.items() if param.kind is inspect.Parameter.KEYWORD_ONLY]
    assert keyword_only == [
        "preset",
        "channel_mode",
        "device",
        "sigma_scale",
        "luma_sigma_scale",
        "chroma_sigma_scale",
        "strength",
        "luma_strength",
        "chroma_strength",
        "prefilter",
        "accelerators",
        "tune",
        "deterministic",
    ]
    for name in keyword_only:
        assert params[name].default is None, name
    assert params["kwargs"].kind is inspect.Parameter.VAR_KEYWORD
    for hidden in ("temporal_radius", "search_radius", "patch_radius", "self_weight", "sigma"):
        assert hidden not in params, hidden


def test_nlm_typed_parameters_match_visible_cli_flags():
    params = inspect.signature(Nlm).parameters
    keyword_only = [name for name, param in params.items() if param.kind is inspect.Parameter.KEYWORD_ONLY]
    assert keyword_only == [
        "preset",
        "channel_mode",
        "device",
        "strength",
        "luma_strength",
        "chroma_strength",
        "prefilter",
        "temporal_radius",
        "search_radius",
        "patch_radius",
        "accelerators",
        "tune",
        "deterministic",
    ]
    for name in keyword_only:
        assert params[name].default is None, name
    assert params["kwargs"].kind is inspect.Parameter.VAR_KEYWORD


def test_nlmhq_omits_unset_prefilter(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nlmeans_hq_filter", lambda: fake)
    NlmHQ("clip")
    NlmHQ("clip", prefilter=None)
    assert fake.calls == [("clip", {}), ("clip", {})]


@pytest.mark.parametrize("value", ["none", "nlm", "nlm:0.8", "bilateral:3.0,0.02"])
def test_nlmhq_forwards_prefilter(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nlmeans_hq_filter", lambda: fake)
    NlmHQ("clip", prefilter=value)
    _, kwargs = fake.calls[0]
    assert kwargs == {"prefilter": value}


def test_nlm_omits_unset_tuning_and_prefilter_params(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    Nlm("clip")
    Nlm("clip", prefilter=None, temporal_radius=None, search_radius=None, patch_radius=None)
    assert fake.calls == [("clip", {}), ("clip", {})]


def test_nlm_forwards_prefilter_and_radii(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    Nlm("clip", prefilter="bilateral:3.0,0.02", temporal_radius=0, search_radius=4, patch_radius=3)
    _, kwargs = fake.calls[0]
    assert kwargs == {
        "prefilter": "bilateral:3.0,0.02",
        "temporal_radius": 0,
        "search_radius": 4,
        "patch_radius": 3,
    }


def test_nl4d_forwards_pooled_threshold_as_a_bool(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", pooled_threshold=False)
    _, kwargs = fake.calls[0]
    assert kwargs == {"pooled_threshold": False}


def test_kwargs_pass_through_verbatim(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", sigma=0.5, temporal_radius=3)
    _, kwargs = fake.calls[0]
    assert kwargs == {"sigma": 0.5, "temporal_radius": 3}


def test_psy_settings_are_not_typed_parameters():
    import inspect

    parameters = inspect.signature(Nl4d).parameters
    for name in (
        "enable_psy",
        "psy_flat_boost",
        "psy_chroma_flat_boost",
        "psy_shadow_soften",
        "psy_flat_texture_cut",
        "psy_line_ring",
        "flat_boost",
        "chroma_flat_boost",
        "shadow_soften",
        "flat_texture_cut",
    ):
        assert name not in parameters, name


def test_sigma_is_not_a_typed_parameter():
    """sigma is reachable through kwargs but must not be in any signature.

    The README lists it under what not to touch, because pinning the
    noise level disables the per-scene measurement.
    """
    import inspect

    for fn in (Nlm, NlmHQ, Nl4d):
        assert "sigma" not in inspect.signature(fn).parameters, fn.__name__


def test_nl4d_forwards_tune_and_deterministic(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", tune="cached", deterministic=True)
    _, kwargs = fake.calls[0]
    assert kwargs == {"tune": "cached", "deterministic": True}


def test_nlm_forwards_tune(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    Nlm("clip", tune="off")
    _, kwargs = fake.calls[0]
    assert kwargs["tune"] == "off"


def test_tune_and_deterministic_are_typed_parameters():
    import inspect

    for fn in (Nlm, NlmHQ, Nl4d):
        parameters = inspect.signature(fn).parameters
        assert "tune" in parameters, fn.__name__
        assert "deterministic" in parameters, fn.__name__


def test_nl4d_declares_stabilize_strength_as_keyword_only():
    parameter = inspect.signature(Nl4d).parameters["stabilize_strength"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
    assert "StabilizeStrength" in vsavd.__all__


def test_nl4d_omits_unset_stabilize_strength(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip")
    Nl4d("clip", stabilize_strength=None)
    assert fake.calls == [("clip", {}), ("clip", {})]


@pytest.mark.parametrize("value", ["off", "medium", "6", "veryhigh"])
def test_nl4d_forwards_str_stabilize_strength_verbatim(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", stabilize_strength=value)
    _, kwargs = fake.calls[0]
    assert kwargs == {"stabilize_strength": value}


@pytest.mark.parametrize("value", [*range(1, 11), 0, 11, -1])
def test_nl4d_forwards_int_stabilize_strength_as_str(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", stabilize_strength=value)
    _, kwargs = fake.calls[0]
    assert kwargs == {"stabilize_strength": str(value)}


@pytest.mark.parametrize("value", [True, False])
def test_nl4d_rejects_bool_stabilize_strength(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    with pytest.raises(TypeError, match="bool"):
        Nl4d("clip", stabilize_strength=value)
    assert fake.calls == []


class _StrPath:
    def __init__(self, path: str) -> None:
        self._path = path

    def __fspath__(self) -> str:
        return self._path


class _BytesPath:
    def __init__(self, path: bytes) -> None:
        self._path = path

    def __fspath__(self) -> bytes:
        return self._path


def test_nl4d_declares_avds_as_keyword_only_and_nlm_variants_do_not():
    parameter = inspect.signature(Nl4d).parameters["avds"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
    assert "avds" not in inspect.signature(Nlm).parameters
    assert "avds" not in inspect.signature(NlmHQ).parameters


def test_nl4d_omits_unset_avds(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip")
    Nl4d("clip", avds=None)
    assert fake.calls == [("clip", {}), ("clip", {})]


@pytest.mark.parametrize(
    "value",
    [
        "grain.avds",
        pathlib.Path("dir/grain.avds"),
        _StrPath("custom/grain.avds"),
    ],
)
def test_nl4d_forwards_str_path_and_pathlike_avds(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", avds=value)
    _, kwargs = fake.calls[0]
    assert kwargs == {"avds": os.fspath(value)}
    assert type(kwargs["avds"]) is str


@pytest.mark.parametrize(
    "value",
    [
        b"grain.avds",
        123,
        True,
        False,
        _BytesPath(b"grain.avds"),
    ],
)
def test_nl4d_rejects_invalid_avds_types(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    with pytest.raises(TypeError):
        Nl4d("clip", avds=value)
    assert fake.calls == []


def test_channel_mode_omitted_when_none(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip")
    Nl4d("clip", channel_mode=None)
    assert fake.calls == [("clip", {}), ("clip", {})]


@pytest.mark.parametrize("value", ["luma", "chroma", "luma,chroma", "chroma,luma"])
def test_channel_mode_forwards_str_verbatim(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", channel_mode=value)
    _, kwargs = fake.calls[0]
    assert kwargs == {"channel_mode": value}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (["luma", "chroma"], "luma,chroma"),
        (["luma"], "luma"),
        (("chroma", "luma"), "chroma,luma"),
    ],
)
def test_channel_mode_joins_sequence(fake, monkeypatch, value, expected):
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    monkeypatch.setattr("vsavd._nlmeans_hq_filter", lambda: fake)
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nlm("clip", channel_mode=value)
    NlmHQ("clip", channel_mode=value)
    Nl4d("clip", channel_mode=value)
    assert [kwargs for _, kwargs in fake.calls] == [{"channel_mode": expected}] * 3


def test_nl4d_declares_stabilize_smoothing_as_keyword_only():
    parameter = inspect.signature(Nl4d).parameters["stabilize_smoothing"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
    assert "stabilize_smoothing" not in inspect.signature(Nlm).parameters
    assert "stabilize_smoothing" not in inspect.signature(NlmHQ).parameters
    assert "StabilizeSmoothing" in vsavd.__all__


def test_nl4d_omits_unset_stabilize_smoothing(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip")
    Nl4d("clip", stabilize_smoothing=None)
    assert fake.calls == [("clip", {}), ("clip", {})]


@pytest.mark.parametrize("value", ["off", "verylow", "low", "medium", "6", "high", "veryhigh"])
def test_nl4d_forwards_str_stabilize_smoothing_verbatim(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", stabilize_smoothing=value)
    _, kwargs = fake.calls[0]
    assert kwargs == {"stabilize_smoothing": value}
    assert type(kwargs["stabilize_smoothing"]) is str


@pytest.mark.parametrize("value", [*range(0, 11), -1, 11])
def test_nl4d_forwards_int_stabilize_smoothing_as_str(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", stabilize_smoothing=value)
    _, kwargs = fake.calls[0]
    assert kwargs == {"stabilize_smoothing": str(value)}
    assert type(kwargs["stabilize_smoothing"]) is str


@pytest.mark.parametrize("value", [True, False])
def test_nl4d_rejects_bool_stabilize_smoothing(fake, monkeypatch, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    with pytest.raises(TypeError, match="bool"):
        Nl4d("clip", stabilize_smoothing=value)
    assert fake.calls == []


@pytest.mark.parametrize(
    "param",
    [
        "luma_stabilize_strength",
        "chroma_stabilize_strength",
        "luma_stabilize_smoothing",
        "chroma_stabilize_smoothing",
    ],
)
def test_nl4d_per_plane_stabilize_signature_is_keyword_only_on_nl4d_only(param):
    parameter = inspect.signature(Nl4d).parameters[param]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
    assert param not in inspect.signature(Nlm).parameters
    assert param not in inspect.signature(NlmHQ).parameters


def test_nl4d_omits_unset_per_plane_stabilize_params(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d(
        "clip",
        luma_stabilize_strength=None,
        chroma_stabilize_strength=None,
        luma_stabilize_smoothing=None,
        chroma_stabilize_smoothing=None,
    )
    assert fake.calls == [("clip", {})]


def test_nl4d_forwards_per_plane_stabilize_strength_and_smoothing(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d(
        "clip",
        luma_stabilize_strength=6,
        chroma_stabilize_strength="off",
        luma_stabilize_smoothing=5,
        chroma_stabilize_smoothing=0,
    )
    Nl4d(
        "clip",
        luma_stabilize_strength="high",
        chroma_stabilize_strength="medium",
        luma_stabilize_smoothing="low",
        chroma_stabilize_smoothing="off",
    )
    assert fake.calls == [
        (
            "clip",
            {
                "luma_stabilize_strength": "6",
                "chroma_stabilize_strength": "off",
                "luma_stabilize_smoothing": "5",
                "chroma_stabilize_smoothing": "0",
            },
        ),
        (
            "clip",
            {
                "luma_stabilize_strength": "high",
                "chroma_stabilize_strength": "medium",
                "luma_stabilize_smoothing": "low",
                "chroma_stabilize_smoothing": "off",
            },
        ),
    ]


@pytest.mark.parametrize("param", ["luma_stabilize_smoothing", "chroma_stabilize_smoothing"])
@pytest.mark.parametrize("value", [-1, 11])
def test_nl4d_forwards_out_of_range_per_plane_stabilize_smoothing_as_str(fake, monkeypatch, param, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", **{param: value})
    assert fake.calls == [("clip", {param: str(value)})]


@pytest.mark.parametrize(
    "param",
    [
        "luma_stabilize_strength",
        "chroma_stabilize_strength",
        "luma_stabilize_smoothing",
        "chroma_stabilize_smoothing",
    ],
)
@pytest.mark.parametrize("value", [True, False])
def test_nl4d_rejects_bool_per_plane_stabilize_params(fake, monkeypatch, param, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    with pytest.raises(TypeError, match="bool"):
        Nl4d("clip", **{param: value})
    assert fake.calls == []


@pytest.mark.parametrize(
    "param",
    ["wiener_strength", "luma_wiener_strength", "chroma_wiener_strength"],
)
def test_nl4d_wiener_params_are_keyword_only_on_nl4d_only(param):
    parameter = inspect.signature(Nl4d).parameters[param]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
    assert param not in inspect.signature(Nlm).parameters
    assert param not in inspect.signature(NlmHQ).parameters
    assert "WienerStrength" in vsavd.__all__


def test_nl4d_omits_unset_wiener_params(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip")
    Nl4d(
        "clip",
        wiener_strength=None,
        luma_wiener_strength=None,
        chroma_wiener_strength=None,
    )
    assert fake.calls == [("clip", {}), ("clip", {})]


@pytest.mark.parametrize(
    "param",
    ["wiener_strength", "luma_wiener_strength", "chroma_wiener_strength"],
)
@pytest.mark.parametrize("value", ["off", "verylow", "medium", "6", "veryhigh"])
def test_nl4d_forwards_str_wiener_strength_verbatim(fake, monkeypatch, param, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", **{param: value})
    _, kwargs = fake.calls[0]
    assert kwargs == {param: value}
    assert type(kwargs[param]) is str


@pytest.mark.parametrize(
    "param",
    ["wiener_strength", "luma_wiener_strength", "chroma_wiener_strength"],
)
@pytest.mark.parametrize("value", [*range(1, 11), 0, 11, -1])
def test_nl4d_forwards_int_wiener_strength_as_str(fake, monkeypatch, param, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", **{param: value})
    _, kwargs = fake.calls[0]
    assert kwargs == {param: str(value)}
    assert type(kwargs[param]) is str


@pytest.mark.parametrize(
    "param",
    ["wiener_strength", "luma_wiener_strength", "chroma_wiener_strength"],
)
@pytest.mark.parametrize("value", [True, False])
def test_nl4d_rejects_bool_wiener_params(fake, monkeypatch, param, value):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    with pytest.raises(TypeError, match="bool"):
        Nl4d("clip", **{param: value})
    assert fake.calls == []


def test_nl4d_forwards_per_plane_wiener_and_stabilize_together(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d(
        "clip",
        wiener_strength=6,
        luma_wiener_strength="high",
        chroma_wiener_strength="off",
        stabilize_strength=4,
    )
    assert fake.calls == [
        (
            "clip",
            {
                "wiener_strength": "6",
                "luma_wiener_strength": "high",
                "chroma_wiener_strength": "off",
                "stabilize_strength": "4",
            },
        )
    ]
