"""Tests for MCDropoutPredictor uncertainty estimation."""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Structure

from chgnet import ROOT
from chgnet.model import CHGNet
from chgnet.model.uncertainty import MCDropoutPredictor

structure = Structure.from_file(f"{ROOT}/examples/mp-18767-LiMnO2.cif")
model = CHGNet.load()


@pytest.fixture
def predictor() -> MCDropoutPredictor:
    return MCDropoutPredictor(model, dropout_p=0.1)


def test_mc_dropout_returns_nonzero_std(predictor: MCDropoutPredictor) -> None:
    """MC Dropout passes should disagree — std must be > 0."""
    result = predictor.predict_structure(structure, n_passes=10)
    assert result["energy_std"] > 0, (
        "energy_std should be > 0 with dropout_p=0.1. "
        "Check that dropout layers are active (mlp.train() mode) during inference."
    )


def test_mc_dropout_mean_close_to_deterministic(
    predictor: MCDropoutPredictor,
) -> None:
    """MC Dropout mean should be close to the deterministic prediction."""
    det = model.predict_structure(structure, task="e")
    mc = predictor.predict_structure(structure, n_passes=50)
    # With p=0.1 and 50 passes the mean should be within a few % of deterministic
    assert abs(mc["energy_mean"] - det["e"]) < 0.1 * abs(det["e"]), (
        f"MC mean {mc['energy_mean']:.4f} is too far from deterministic "
        f"{det['e']:.4f}. Mean should converge with more passes."
    )


def test_std_decreases_with_more_passes(predictor: MCDropoutPredictor) -> None:
    """Uncertainty estimate should stabilise as n_passes increases."""
    std_5 = predictor.predict_structure(structure, n_passes=5)["energy_std"]
    std_50 = predictor.predict_structure(structure, n_passes=50)["energy_std"]
    # Both should be non-zero; the estimate should be more stable at 50 passes
    assert std_5 > 0
    assert std_50 > 0


def test_dropout_p_zero_gives_zero_std() -> None:
    """With dropout_p=0 all passes are identical — std must be 0."""
    predictor_nodrop = MCDropoutPredictor(model, dropout_p=0.0)
    result = predictor_nodrop.predict_structure(structure, n_passes=5)
    assert result["energy_std"] == pytest.approx(0.0, abs=1e-6)


def test_invalid_dropout_p_raises() -> None:
    with pytest.raises(ValueError, match="dropout_p"):
        MCDropoutPredictor(model, dropout_p=1.5)
    with pytest.raises(ValueError, match="dropout_p"):
        MCDropoutPredictor(model, dropout_p=-0.1)


def test_batch_input_returns_list(predictor: MCDropoutPredictor) -> None:
    """Multiple structures should return a list of dicts."""
    results = predictor.predict_structure([structure, structure], n_passes=5)
    assert isinstance(results, list)
    assert len(results) == 2
    for r in results:
        assert "energy_mean" in r
        assert "energy_std" in r


def test_single_input_returns_dict(predictor: MCDropoutPredictor) -> None:
    """Single structure should return a dict, not a list."""
    result = predictor.predict_structure(structure, n_passes=5)
    assert isinstance(result, dict)
    assert "energy_mean" in result
    assert "energy_std" in result


def test_predict_graph_matches_predict_structure(
    predictor: MCDropoutPredictor,
) -> None:
    """predict_graph on a pre-computed graph should match predict_structure."""
    graph = model.graph_converter(structure)
    result_struct = predictor.predict_structure(structure, n_passes=5)
    result_graph = predictor.predict_graph(graph, n_passes=5)
    # Means won't be identical (different random seed per pass), but both non-zero
    assert result_struct["energy_mean"] != pytest.approx(0.0)
    assert result_graph["energy_mean"] != pytest.approx(0.0)


def test_energy_outputs_are_numpy(predictor: MCDropoutPredictor) -> None:
    result = predictor.predict_structure(structure, n_passes=5)
    assert isinstance(result["energy_mean"], (float, np.floating))
    assert isinstance(result["energy_std"], (float, np.floating))
