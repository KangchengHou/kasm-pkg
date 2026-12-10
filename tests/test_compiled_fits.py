"""The compiled alternating fits against their Python twin on awkward systems.

Production runs every fit without PSD constraints in C++, and the Python solver
only for PSD-constrained ones, so the solver branches that degenerate data
reaches (a coefficient on the simplex boundary, zero curvature, a singular KKT
system, a near-singular or rank-deficient moment system) must agree here.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from kasm import fitting
from kasm.fitting import (
    RandomEffectsInput,
    alternating_fit,
    alternating_fit_deletes,
)

MODES = (
    "plain",
    "null_annotation_signal",
    "uncurved_annotation",
    "duplicate_annotation",
    "near_duplicate_kernel",
    "duplicate_kernel",
)


def degenerate_fit_inputs(seed, mode, n_genes=30, n_blocks=3):
    """Moments of a random gene set, made degenerate in one way.

    Kernels are scaled LD matrices; the last one is an overdispersion
    (identity) kernel. Annotations weight the genes. ``mode`` breaks one thing
    the fit must handle.
    """
    rng = np.random.default_rng(seed)
    n_heritable = 3 if mode in ("near_duplicate_kernel", "duplicate_kernel") else 2
    n_kernels, n_annotations = n_heritable + 1, 3
    annotation = rng.uniform(0.0, 1.0, (n_genes, n_annotations))
    annotation[:, 0] = 1.0
    if mode == "duplicate_annotation":
        annotation[:, 2] = annotation[:, 1]
    block = rng.permutation(np.arange(n_genes) % n_blocks)
    shapes = {
        "pt0": (n_kernels, n_kernels),
        "pt1": (n_kernels, n_kernels, n_annotations),
        "tr0": (n_kernels,),
        "tr1": (n_kernels, n_annotations),
        "qf0": (n_kernels,),
        "qf1": (n_kernels, n_annotations),
    }
    blocks = {key: np.zeros((n_blocks, *shape)) for key, shape in shapes.items()}
    for gene in range(n_genes):
        size = int(rng.integers(2, 7))
        factor = rng.normal(size=(size, size + 1))
        ld = factor @ factor.T
        ld /= np.sqrt(np.outer(np.diag(ld), np.diag(ld)))
        kernels = []
        for _ in range(2):
            scale = rng.uniform(0.2, 2.0, size)
            kernels.append(scale[:, None] * ld * scale[None, :])
        if mode == "near_duplicate_kernel":
            kernels.append(kernels[1] * (1 + 3e-5 * rng.normal(size=(size, size))))
            kernels[2] = (kernels[2] + kernels[2].T) / 2
        elif mode == "duplicate_kernel":
            kernels.append(kernels[1].copy())
        kernels.append(np.eye(size))
        effect = rng.normal(size=size) * (
            0.05 if mode != "null_annotation_signal" else 0
        )
        beta = ld @ effect + np.linalg.cholesky(ld + 1e-9 * np.eye(size)) @ rng.normal(
            size=size
        ) * np.sqrt(1e-3)
        weights = annotation[gene]
        b = block[gene]
        for i, left in enumerate(kernels):
            quadratic = beta @ left @ beta
            blocks["tr0"][b, i] += np.trace(left)
            blocks["qf0"][b, i] += quadratic
            blocks["tr1"][b, i] += weights * np.trace(left)
            blocks["qf1"][b, i] += weights * quadratic
            for j, right in enumerate(kernels):
                pair = np.sum(left * right)
                blocks["pt0"][b, i, j] += pair
                blocks["pt1"][b, i, j] += weights * pair
    if mode == "uncurved_annotation":
        blocks["pt1"][..., 2] = 0.0
    if mode == "null_annotation_signal":
        blocks["qf1"][..., 1] *= 0.01
    totals = {key: value.sum(axis=0) for key, value in blocks.items()}
    item = RandomEffectsInput(
        totals=totals,
        kernel_group=np.zeros(n_kernels, dtype=int),
        overdispersion=np.array([n_kernels - 1]),
        sample_size=1e4,
        kernel_coef_loc=np.arange(n_kernels),
    )
    return [item], [blocks], n_blocks


def _outcome(run):
    try:
        return run()
    except (np.linalg.LinAlgError, RuntimeError, ValueError) as error:
        return type(error), str(error)


def _solve(inputs, block_moments, n_blocks, caplog):
    caplog.clear()
    point = _outcome(lambda: alternating_fit(inputs))
    start = (
        [np.ones((3, 1))]
        if isinstance(point, tuple)
        else [result["gene_coef"] for result in point]
    )
    deletes = _outcome(
        lambda: alternating_fit_deletes(inputs, block_moments, n_blocks, start)
    )
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "near_singular" in record.getMessage()
    ]
    return point, deletes, warnings


def _assert_same(compiled, python, rtol, same_path):
    if isinstance(python, tuple):
        assert compiled == python
        return
    assert isinstance(compiled, list) and len(compiled) == len(python)
    for ours, theirs in zip(compiled, python, strict=True):
        if isinstance(theirs, list):
            _assert_same(ours, theirs, rtol, same_path)
            continue
        assert ours["converged"] == theirs["converged"]
        if not theirs["converged"]:
            # An oscillating fit amplifies rounding; its last iterate is a
            # diagnostic, not an answer.
            assert ours["n_iter"] == theirs["n_iter"]
            continue
        np.testing.assert_allclose(
            ours["theta"], theirs["theta"], rtol=rtol, atol=1e-12
        )
        np.testing.assert_allclose(
            ours["gene_coef"], theirs["gene_coef"], rtol=rtol, atol=1e-10
        )
        if same_path:
            assert ours["n_iter"] == theirs["n_iter"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", range(6))
def test_compiled_fits_match_the_python_solver(monkeypatch, caplog, mode, seed):
    caplog.set_level(logging.WARNING, logger="kasm")
    inputs, block_moments, n_blocks = degenerate_fit_inputs(seed, mode)
    solved = {}
    for python in (False, True):
        monkeypatch.setattr(fitting, "_uses_python_solver", lambda _, p=python: p)
        solved[python] = _solve(inputs, block_moments, n_blocks, caplog)
    (point, deletes, warnings), (py_point, py_deletes, py_warnings) = (
        solved[False],
        solved[True],
    )
    # Near-collinear kernels (condition ~1e10) leave their thetas determined to
    # ~1e-6, where Cholesky and LU differ, and so the iteration that meets the
    # tolerance; both solvers must still warn.
    if mode == "near_duplicate_kernel":
        _assert_same(point, py_point, 1e-5, same_path=False)
        _assert_same(deletes, py_deletes, 1e-5, same_path=False)
        assert warnings and py_warnings
    else:
        _assert_same(point, py_point, 1e-9, same_path=True)
        _assert_same(deletes, py_deletes, 1e-9, same_path=True)
        assert len(warnings) == len(py_warnings)


# ---------------------------------------------------------------------------
# The two solver steps alone
# ---------------------------------------------------------------------------


def _simplex_cases():
    """Constrained gene-coefficient systems, including the solver's corners."""
    duplicate = np.array([[1.0, 1.0], [1.0, 1.0]])
    yield "interior", np.eye(2), np.array([0.8, 1.2]), [[0, 1]]
    yield "boundary", np.eye(2), np.array([3.0, -1.0]), [[0, 1]]
    # Two identical columns make the KKT system singular (least squares), and
    # unequal right-hand sides leave a zero-curvature descent to a bound.
    yield "singular_kkt_descent", duplicate, np.array([0.3, 0.1]), [[0, 1]]
    yield "singular_kkt_flat", duplicate, np.array([0.2, 0.2]), [[0, 1]]
    yield (
        "descent_with_free_column",
        np.block([[duplicate, np.full((2, 1), 0.5)], [np.full((1, 2), 0.5), 1.0]]),
        np.array([0.1, 0.4, 0.2]),
        [[0, 1]],
    )
    yield (
        "uncurved_column",
        np.diag([1.0, 0.0, 2.0]),
        np.array([1.0, 5.0, 1.0]),
        [[0, 1, 2]],
    )
    rng = np.random.default_rng(7)
    for seed in range(12):
        n = int(rng.integers(3, 7))
        rank = int(rng.integers(1, n + 1))
        factor = rng.normal(size=(n, rank))
        pair = factor @ factor.T
        if seed % 3 == 0:
            pair[:, 1] = pair[:, 0]
            pair[1, :] = pair[0, :]
        right = rng.normal(size=n)
        split = int(rng.integers(1, n))
        groups = [list(range(split))] + ([list(range(split, n))] if seed % 2 else [])
        yield f"random{seed}", pair, right, groups


@pytest.mark.parametrize("case", list(_simplex_cases()), ids=lambda case: case[0])
def test_compiled_simplex_solve_matches_python(case):
    from kasm import _core

    _, pair, right, groups = case
    try:
        expected = fitting._constrained_grouped_simplex_solve(
            pair, right, [np.asarray(group) for group in groups]
        )
    except RuntimeError as error:
        with pytest.raises(RuntimeError, match=str(error)):
            _core.simplex_solve_step(pair, right, groups)
        return
    actual = _core.simplex_solve_step(pair, right, groups)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


def _gram_cases():
    rng = np.random.default_rng(3)
    for seed in range(8):
        n = int(rng.integers(2, 6))
        factor = rng.normal(size=(n, n + 2))
        yield f"random{seed}", factor @ factor.T, rng.normal(size=n)
    nearly = np.array([[1.0, 1.0 - 1e-11], [1.0 - 1e-11, 1.0]])
    yield "near_singular", nearly, np.array([1.0, 0.5])
    yield "rank_deficient", np.ones((3, 3)) + np.diag([0, 0, 1.0]), np.ones(3)


@pytest.mark.parametrize("case", list(_gram_cases()), ids=lambda case: case[0])
def test_compiled_gram_solve_matches_python(case, caplog):
    from kasm import _core

    _, system, right = case
    caplog.set_level(logging.WARNING, logger="kasm")
    expected, expected_rank = fitting._gram_solve(system, right)
    warned = any("near_singular" in record.getMessage() for record in caplog.records)
    actual, rank, near_singular = _core.gram_solve_step(system, right)
    assert rank == expected_rank
    assert bool(near_singular) == warned
    np.testing.assert_allclose(actual, expected, rtol=1e-6 if warned else 1e-10)


def test_compiled_fits_read_inputs_as_the_python_solver_does():
    """Broadcast moments and negative kernel indices mean what NumPy makes of
    them; a delete block without moments is refused, not read past."""
    inputs, block_moments, n_blocks = degenerate_fit_inputs(0, "plain")
    (item,) = inputs
    expected = alternating_fit(inputs)[0]

    negative = RandomEffectsInput(**{**vars(item), "overdispersion": np.array([-1])})
    np.testing.assert_array_equal(
        alternating_fit([negative])[0]["theta"], expected["theta"]
    )
    constant = {**item.totals, "qf1": item.totals["qf1"][:, :1]}
    broadcast = {**item.totals, "qf1": np.repeat(constant["qf1"], 3, axis=1)}
    np.testing.assert_array_equal(
        alternating_fit([RandomEffectsInput(**{**vars(item), "totals": constant})])[0][
            "theta"
        ],
        alternating_fit([RandomEffectsInput(**{**vars(item), "totals": broadcast})])[0][
            "theta"
        ],
    )
    with pytest.raises(ValueError, match="block out of range"):
        alternating_fit_deletes(
            inputs, block_moments, n_blocks + 1, [expected["gene_coef"]]
        )
