"""
test_strategies.py
------------------
Pytest tests for all selection strategies.

Checks per strategy:
  1. Returns exactly n_seq sequences.
  2. Each sequence has exactly seq_length boxes.
  3. All boxes in a sequence are valid (1 … grid_size²).
  4. No duplicates within a sequence (selections are without replacement).
"""

import sys
import importlib
from pathlib import Path

import pytest

# Make sure strategies/ and utils/ are on the path
_ROOT = Path(__file__).parent.parent
for _d in (_ROOT / "strategies", _ROOT / "utils"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

# ── Non-image strategies ──────────────────────────────────────────────────────
NON_IMAGE_STRATEGIES = [
    "strategy_random",
    "strategy_rowwise",
    "strategy_rowwise_sequential",
    "strategy_center_out_radial",
    "strategy_center_out_spiral",
    "strategy_neighbor_first",
    "strategy_nearest_first",
    "strategy_farthest_first",
    "strategy_checkerboard",
    "strategy_knights_move",
    "strategy_snake",
    "strategy_perimeter_crawl",
    "strategy_islands",
    "strategy_random_walk",
    "strategy_diagonal_sweep",
    "strategy_weighted_center_bias",
    "strategy_hilbert_curve",
]

# ── Image-guided strategies ───────────────────────────────────────────────────
IMAGE_STRATEGIES = [
    "strategy_image_salience",
    "strategy_image_salience_neighbors",
    "strategy_image_contrast",
    "strategy_image_contrast_neighbors",
    "strategy_image_color_concentration",
    "strategy_image_color_concentration_neighbors",
    "strategy_image_texture",
    "strategy_image_texture_neighbors",
]

GRID_SIZE  = 4
SEQ_LENGTH = 6
N_SEQ      = 50   # smaller for speed in CI


def _check_sequences(seqs, grid_size, seq_length, n_seq):
    assert len(seqs) == n_seq, f"Expected {n_seq} sequences, got {len(seqs)}"
    for i, seq in enumerate(seqs):
        assert len(seq) == seq_length, f"Seq {i}: length {len(seq)} ≠ {seq_length}"
        assert len(set(seq)) == len(seq), f"Seq {i}: duplicate boxes {seq}"
        for b in seq:
            assert 1 <= b <= grid_size ** 2, f"Seq {i}: invalid box {b}"


# ── Non-image strategy tests ──────────────────────────────────────────────────

@pytest.mark.parametrize("name", NON_IMAGE_STRATEGIES)
def test_non_image_strategy_basic(name):
    mod = importlib.import_module(name)
    seqs = mod.generate_sequences(
        grid_size=GRID_SIZE, seq_length=SEQ_LENGTH, n_seq=N_SEQ
    )
    _check_sequences(seqs, GRID_SIZE, SEQ_LENGTH, N_SEQ)


@pytest.mark.parametrize("name", NON_IMAGE_STRATEGIES)
def test_non_image_strategy_larger_grid(name):
    mod = importlib.import_module(name)
    seqs = mod.generate_sequences(grid_size=5, seq_length=8, n_seq=20)
    _check_sequences(seqs, 5, 8, 20)


def test_checkerboard_single_color():
    """All boxes in each checkerboard sequence share the same color."""
    mod = importlib.import_module("strategy_checkerboard")
    N = GRID_SIZE
    seqs = mod.generate_sequences(grid_size=N, seq_length=SEQ_LENGTH, n_seq=N_SEQ)
    for i, seq in enumerate(seqs):
        colors = {((b - 1) // N + (b - 1) % N) % 2 for b in seq}
        assert len(colors) == 1, f"Seq {i}: mixed checkerboard colors {seq}"


def test_hilbert_curve_order():
    """Internal Hilbert order covers all boxes exactly once."""
    from strategy_hilbert_curve import _build_hilbert_order
    N = GRID_SIZE
    order = _build_hilbert_order(N)
    assert len(order) == N * N
    assert set(order) == set(range(1, N * N + 1))


# ── Image strategy tests ──────────────────────────────────────────────────────

@pytest.mark.parametrize("name", IMAGE_STRATEGIES)
def test_image_strategy_basic(name):
    mod = importlib.import_module(name)
    seqs = mod.generate_sequences(
        grid_size=GRID_SIZE, seq_length=SEQ_LENGTH, n_seq=N_SEQ, img_index=1
    )
    _check_sequences(seqs, GRID_SIZE, SEQ_LENGTH, N_SEQ)


@pytest.mark.parametrize("name", IMAGE_STRATEGIES)
def test_image_strategy_larger_grid(name):
    mod = importlib.import_module(name)
    seqs = mod.generate_sequences(grid_size=5, seq_length=8, n_seq=10, img_index=1)
    _check_sequences(seqs, 5, 8, 10)
