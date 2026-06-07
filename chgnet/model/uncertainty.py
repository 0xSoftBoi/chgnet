"""MC Dropout uncertainty estimation for CHGNet predictions.

This module provides uncertainty-aware inference by enabling dropout at
prediction time (MC Dropout; Gal & Ghahramani, ICML 2016). Running N
stochastic forward passes yields a distribution over predictions — the
mean matches the standard deterministic output, while the std provides
a calibrated proxy for epistemic uncertainty.

Typical use cases:
- Active learning: query the most uncertain unlabeled candidates
- Reliability filtering: flag predictions with high uncertainty before
  downstream use (e.g., structure relaxation, screening)

Notes:
    Pretrained CHGNet weights were trained with ``mlp_dropout=0``, so the
    dropout layers are present in the architecture but have p=0 and produce
    zero variance. Pass ``dropout_p > 0`` to override this.

References:
    Gal, Y. & Ghahramani, Z. Dropout as a Bayesian Approximation:
    Representing Model Uncertainty in Deep Learning. ICML 2016.
    https://arxiv.org/abs/1506.02142
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from pymatgen.core import Structure

    from chgnet.graph import CrystalGraph
    from chgnet.model.model import CHGNet


class MCDropoutPredictor:
    """Uncertainty-aware CHGNet predictor using Monte Carlo Dropout.

    Wraps a ``CHGNet`` model and enables stochastic inference by keeping the
    MLP readout head in ``train()`` mode during forward passes. The backbone
    conv layers remain in ``eval()`` mode (no stochasticity, no gradient tape
    during inference), which keeps memory overhead low.

    Args:
        model (CHGNet): A loaded CHGNet model instance.
        dropout_p (float): Dropout probability to apply in the MLP head.
            Overrides whatever value is stored in the pretrained weights.
            Pretrained models have ``mlp_dropout=0``; set this to e.g. 0.1–0.3
            to obtain meaningful variance across passes. Default = 0.1.

    Example::

        from chgnet.model import CHGNet
        from chgnet.model.uncertainty import MCDropoutPredictor
        from pymatgen.core import Structure

        chgnet = CHGNet.load()
        predictor = MCDropoutPredictor(chgnet, dropout_p=0.1)

        structure = Structure(...)
        result = predictor.predict_structure(structure, n_passes=20)
        print(result["energy_mean"], result["energy_std"])
    """

    def __init__(self, model: CHGNet, dropout_p: float = 0.1) -> None:
        if dropout_p < 0 or dropout_p >= 1:
            raise ValueError(f"{dropout_p=} must be in [0, 1)")
        self.model = model
        self.dropout_p = dropout_p
        self._set_mlp_dropout(dropout_p)

    def _set_mlp_dropout(self, p: float) -> None:
        """Override dropout probability in the MLP readout head."""
        for mod in self.model.mlp.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = p

    def predict_structure(
        self,
        structure: Structure | Sequence[Structure],
        *,
        n_passes: int = 20,
        task: str = "e",
        batch_size: int = 16,
    ) -> dict[str, np.ndarray] | list[dict[str, np.ndarray]]:
        """Predict with uncertainty from pymatgen Structure(s).

        Args:
            structure: One or more pymatgen ``Structure`` objects.
            n_passes (int): Number of stochastic forward passes. Higher values
                give more stable estimates at the cost of compute.
                Default = 20.
            task (str): Prediction targets. ``"e"`` for energy only (fast;
                runs under ``torch.no_grad()``). Include ``"f"`` for forces,
                ``"s"`` for stress, ``"m"`` for magnetic moments.
                Default = ``"e"``.
            batch_size (int): Structures per forward pass batch.
                Default = 16.

        Returns:
            dict or list of dicts with keys ``energy_mean``, ``energy_std``
            (and ``forces_mean``/``forces_std``, ``stress_mean``/``stress_std``,
            ``magmom_mean``/``magmom_std`` when included in ``task``).
            Returns a single dict when one structure is given, a list otherwise.
        """
        if self.model.graph_converter is None:
            raise ValueError("graph_converter cannot be None!")
        from pymatgen.core import Structure as _Structure  # local to avoid circular
        if isinstance(structure, _Structure):
            graph = self.model.graph_converter(structure)
            return self.predict_graph(graph, n_passes=n_passes, task=task,
                                      batch_size=batch_size)
        graphs = [self.model.graph_converter(s) for s in structure]
        return self.predict_graph(graphs, n_passes=n_passes, task=task,
                                  batch_size=batch_size)

    def predict_graph(
        self,
        graph: CrystalGraph | Sequence[CrystalGraph],
        *,
        n_passes: int = 20,
        task: str = "e",
        batch_size: int = 16,
    ) -> dict[str, np.ndarray] | list[dict[str, np.ndarray]]:
        """Predict with uncertainty from pre-computed CrystalGraph(s).

        Using pre-computed graphs avoids repeated graph construction when
        predicting the same structures multiple times (e.g., in an active
        learning loop).

        Args:
            graph: One or more ``CrystalGraph`` objects.
            n_passes (int): Number of stochastic forward passes.
                Default = 20.
            task (str): Prediction targets; same options as
                ``predict_structure``. Default = ``"e"``.
            batch_size (int): Graphs per forward pass batch.
                Default = 16.

        Returns:
            dict or list of dicts with ``*_mean`` and ``*_std`` keys.
        """
        from chgnet.graph import CrystalGraph  # local to avoid circular import

        # Re-apply dropout_p so this predictor works correctly even if another
        # MCDropoutPredictor sharing the same model object changed it.
        self._set_mlp_dropout(self.dropout_p)

        graphs = [graph] if isinstance(graph, CrystalGraph) else list(graph)
        n = len(graphs)
        energy_only = "f" not in task and "s" not in task

        # n_passes × n arrays collected across all forward passes
        all_energies: list[np.ndarray] = []
        all_forces: list[list[np.ndarray]] = [[] for _ in range(n)]
        all_stresses: list[list[np.ndarray]] = [[] for _ in range(n)]
        all_magmoms: list[list[np.ndarray]] = [[] for _ in range(n)]

        model_device = next(self.model.parameters()).device

        # Backbone in eval (deterministic); only MLP head is stochastic.
        self.model.eval()
        self.model.mlp.train()

        context = torch.no_grad() if energy_only else torch.enable_grad()
        with context:
            for _ in range(n_passes):
                pass_energies: list[float] = []
                for step in range(0, n, batch_size):
                    batch = [g.to(model_device)
                             for g in graphs[step: step + batch_size]]
                    pred = self.model(batch, task=task)

                    # energy: tensor of shape (batch,) after forward()
                    batch_e = pred["e"].cpu().detach().numpy()
                    pass_energies.extend(batch_e.tolist())

                    if "f" in pred:
                        for rel_idx, f in enumerate(pred["f"]):
                            all_forces[step + rel_idx].append(
                                f.cpu().detach().numpy()
                            )
                    if "s" in pred:
                        for rel_idx, s in enumerate(pred["s"]):
                            all_stresses[step + rel_idx].append(
                                s.cpu().detach().numpy()
                            )
                    if "m" in pred:
                        for rel_idx, m in enumerate(pred["m"]):
                            all_magmoms[step + rel_idx].append(
                                m.cpu().detach().numpy()
                            )

                all_energies.append(np.array(pass_energies))

        # Restore full eval mode
        self.model.eval()

        energy_arr = np.stack(all_energies, axis=0)  # (n_passes, n)
        energy_mean = energy_arr.mean(axis=0)         # (n,)
        energy_std = energy_arr.std(axis=0)            # (n,)

        results: list[dict[str, np.ndarray]] = []
        for idx in range(n):
            r: dict[str, np.ndarray] = {
                "energy_mean": energy_mean[idx],
                "energy_std": energy_std[idx],
            }
            if all_forces[idx]:
                forces_stack = np.stack(all_forces[idx], axis=0)  # (passes, atoms, 3)
                r["forces_mean"] = forces_stack.mean(axis=0)
                r["forces_std"] = forces_stack.std(axis=0)
            if all_stresses[idx]:
                stress_stack = np.stack(all_stresses[idx], axis=0)
                r["stress_mean"] = stress_stack.mean(axis=0)
                r["stress_std"] = stress_stack.std(axis=0)
            if all_magmoms[idx]:
                magmom_stack = np.stack(all_magmoms[idx], axis=0)
                r["magmom_mean"] = magmom_stack.mean(axis=0)
                r["magmom_std"] = magmom_stack.std(axis=0)
            results.append(r)

        return results[0] if n == 1 else results
