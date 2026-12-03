"""Helpers for plots that run f3dasm code.

A plot shows what the code of its page produces. The page code and the
figure module use the same seeds. Where the page code has no seed (the
built-in ``tpesampler`` takes none), these helpers give one, so that the
committed SVG is stable.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np

from f3dasm import Block, ExperimentData

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def seeded_tpe(output_name: str, seed: int = 0) -> Block:
    """Return the TPE update step of ``tpesampler`` with a fixed seed."""
    import optuna

    from f3dasm._src.optimization.optuna_implementations import (
        optuna_optimizer,
    )

    optuna.logging.set_verbosity(logging.WARNING)
    return optuna_optimizer(
        optuna_sampler=optuna.samplers.TPESampler(seed=seed),
        output_name=output_name,
    )


def inputs_outputs(data: ExperimentData) -> tuple[np.ndarray, np.ndarray]:
    """Return the inputs and outputs of ``data`` as float arrays."""
    df_in, df_out = data.to_pandas()
    return df_in.to_numpy(dtype=float), df_out.to_numpy(dtype=float)
