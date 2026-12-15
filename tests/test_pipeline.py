import importlib.util
import numpy as np
import networkx as nx
import pytest

from ras import RAS, RASConfig
from ras.config import (
    AssignmentConfig,
    GraphConfig,
    PreprocessingConfig,
    SamplingConfig,
    STSWConfig,
    TangentConfig,
)


def _tiny_config(**stsw_kwargs):
    stsw = dict(
        n_components=5, n_steps=3, batch_size=16, ntrees=4, nlines=2, device="cpu"
    )
    stsw.update(stsw_kwargs)
    return RASConfig(
        preprocessing=PreprocessingConfig(
            epsilon_t_seconds=5,
            frequency_footprint_bands=3,
            f_lower_hz=12.5,
            f_upper_hz=200.0,
        ),
        sampling=SamplingConfig(n_samples=80, n_bins=8, random_state=679),
        stsw=STSWConfig(**stsw),
        assignment=AssignmentConfig(chunk_size=13),
        graph=GraphConfig(),
        tangent=TangentConfig(n_components=2),
        random_state=679,
    )


def _fake_stsw(samples, config, random_state):
    rows = np.linspace(0, len(samples) - 1, config.n_components, dtype=int)
    X = samples[rows].astype(float)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X, [1.0, 0.5, 0.25]


def _assert_workflow_result(result, spectrogram, n_states, n_bands=5):
    n_obs = len(spectrogram)
    assert result.S_O.shape == spectrogram.shape
    assert result.S_E.shape == spectrogram.shape
    assert result.M.shape == (n_obs, n_bands)
    assert result.X_N.shape == (n_states, n_bands)
    np.testing.assert_allclose(np.linalg.norm(result.X_N, axis=1), 1.0, atol=1e-6)
    assert result.state_assignment.shape == (n_obs,)
    assert result.S_Pi.index.equals(spectrogram.index)
    assert {"state", "diam_family"}.issubset(result.S_Pi.columns)
    assert nx.is_tree(result.G_MST)
    assert set(result.diam_family_by_observation).issubset(
        set(result.diam_family_by_state.values())
    )
    assert result.N_eff_T > 0 and result.N_eff_E > 0
    assert result.tangent["scores_pole"].shape[0] == n_states
    assert result.v_H.index.equals(spectrogram.index)
    assert result.references.quantile_spectra.index.tolist() == ["L90", "L50", "L10"]


def test_end_to_end_pipeline_from_dataframe(spectrogram):
    model = RAS(_tiny_config(), stsw_backend=_fake_stsw)
    result = model.analyze(spectrogram)
    _assert_workflow_result(result, spectrogram, n_states=5)
    assert model.X_N_.shape == (5, 5)


def _real_stswd_available() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    try:
        from methods import stswd
    except ImportError:
        return False
    return hasattr(stswd, "stswd")


@pytest.mark.skipif(
    not _real_stswd_available(),
    reason="requires torch and STSW methods.stswd on PYTHONPATH",
)
def test_end_to_end_pipeline_with_real_stsw(spectrogram):
    # STSW requires equal-sized clouds, so batch_size must match vocabulary rows.
    n_states = 8
    cfg = _tiny_config(
        n_components=n_states,
        n_steps=2,
        batch_size=n_states,
        ntrees=2,
        nlines=1,
        device="cpu",
    )
    result = RAS(cfg).analyze(spectrogram)
    _assert_workflow_result(result, spectrogram, n_states=n_states)
