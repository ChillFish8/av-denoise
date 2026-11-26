import inspect

import pytest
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


def test_nlm_selects_the_fast_variant(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    Nlm("clip")
    _, kwargs = fake.calls[0]
    assert kwargs["variant"] == "fast"


def test_nlmhq_selects_the_hq_variant(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    NlmHQ("clip")
    _, kwargs = fake.calls[0]
    assert kwargs["variant"] == "hq"


def test_no_defaults_are_injected(fake, monkeypatch):
    """Unset parameters must not reach the plugin at all.

    Core's preset tables are the single source of truth for defaults.
    A default declared here would be a second place for them to live.
    """
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    Nlm("clip")
    _, kwargs = fake.calls[0]
    assert set(kwargs) == {"variant"}, f"unexpected arguments forwarded: {kwargs}"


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
    monkeypatch.setattr("vsavd._nlmeans_filter", lambda: fake)
    NlmHQ("clip", luma_sigma_scale=1.2, chroma_sigma_scale=0.8)
    _, kwargs = fake.calls[0]
    assert kwargs == {"variant": "hq", "luma_sigma_scale": 1.2, "chroma_sigma_scale": 0.8}


def test_nl4d_forwards_noise_map_as_a_bool(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", noise_map=False)
    _, kwargs = fake.calls[0]
    assert kwargs == {"noise_map": False}


def test_nl4d_forwards_frame_spectrum_as_a_bool(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", frame_spectrum=False)
    _, kwargs = fake.calls[0]
    assert kwargs == {"frame_spectrum": False}


def test_nl4d_declares_frame_spectrum_as_a_keyword():
    parameter = inspect.signature(Nl4d).parameters["frame_spectrum"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


def test_nl4d_forwards_texture_guard_as_a_bool(fake, monkeypatch):
    monkeypatch.setattr("vsavd._nl4d_filter", lambda: fake)
    Nl4d("clip", texture_guard=False)
    _, kwargs = fake.calls[0]
    assert kwargs == {"texture_guard": False}


def test_nl4d_declares_texture_guard_as_a_keyword():
    parameter = inspect.signature(Nl4d).parameters["texture_guard"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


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
