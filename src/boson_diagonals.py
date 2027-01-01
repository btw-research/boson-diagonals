"""Exact Bose–Hubbard diagonal on an open path at J = 0, with no chemical potential."""

from dataclasses import dataclass
from itertools import pairwise
from math import comb


@dataclass(frozen=True, slots=True)
class Diagonal:
    """Interaction energies including their couplings, with zero-based locations."""

    onsite: int
    nearest_neighbor: int
    risk_sites: tuple[int, ...]
    risk_edges: tuple[tuple[int, int], ...]

    @property
    def total(self) -> int:
        return self.onsite + self.nearest_neighbor


def audit_diagonal(
    state: list[int] | tuple[int, ...],
    *,
    n_max: int,
    index_bits: int,
    U: int,
    V: int,
) -> Diagonal:
    """Count pairs exactly and flag active products too large for a signed index.

    Pass the observed local index width. Occupations must be the local indices
    0 through n_max. Only the largest index has to fit here. An implementation
    may use a wider type to hold the number of levels, n_max + 1.

    Flags assume n*(n-1) and left*right are evaluated in the observed index
    type before scaling by U/2 or V. They cover individual products only.
    A backend may widen first, and errors can cancel in the total.
    """
    if type(state) not in (list, tuple):
        raise TypeError("state must be a list or tuple of occupations")
    if not state:
        raise ValueError("an open path needs at least one site")
    if any(type(x) is not int for x in (n_max, index_bits, U, V)):
        raise TypeError("n_max, index_bits, U and V must be plain integers")
    if index_bits not in (8, 16, 32, 64):
        raise ValueError("index_bits must be 8, 16, 32 or 64")
    limit = (1 << (index_bits - 1)) - 1
    if not 0 <= n_max <= limit:
        raise ValueError(f"n_max must be between 0 and {limit} for int{index_bits}")

    onsite = 0
    risk_sites = []
    for i, n in enumerate(state):
        if type(n) is not int:
            raise TypeError(f"state[{i}] must be a plain integer")
        if not 0 <= n <= n_max:
            raise ValueError(f"state[{i}] must be between 0 and {n_max}")
        onsite += U * comb(n, 2)
        if U and n * (n - 1) > limit:
            risk_sites.append(i)

    nearest_neighbor = 0
    risk_edges = []
    for i, (left, right) in enumerate(pairwise(state)):
        product = left * right
        nearest_neighbor += V * product
        if V and product > limit:
            risk_edges.append((i, i + 1))

    return Diagonal(onsite, nearest_neighbor, tuple(risk_sites), tuple(risk_edges))
