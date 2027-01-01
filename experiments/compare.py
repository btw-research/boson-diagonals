"""Compare public NetKet CPU diagonals against integer pair counts.

Run in the pinned environment with
    JAX_PLATFORMS=cpu PYTHONPATH=src python experiments/compare.py

Each CSV row covers one term. Counts cover the whole batch. The sample
columns show a single state chosen before measuring either implementation.
Disagreements use absolute error alone. The risk/JAX mismatch count compares
the two masks state by state, so equal counts can still disagree.
"""

import csv
from itertools import product
import sys

import jax
import netket as nk
import numpy as np

from boson_diagonals import audit_diagonal


ATOL = 1e-5


def diagonal(operator, states):
    connected, elements = map(np.asarray, operator.get_conn_padded(states))
    if elements.ndim != 2 or elements.shape[0] != len(states):
        raise ValueError("expected one padded row per input state")
    if connected.shape != (*elements.shape, states.shape[1]):
        raise ValueError("connected states and matrix elements do not align")
    if not np.all(np.isfinite(elements)) or not np.all(np.isreal(elements)):
        raise ValueError("expected finite real matrix elements")
    changed = np.any(connected != states[:, None, :], axis=-1)
    if np.any(elements[changed] != 0):
        raise ValueError("found a nonzero off-diagonal element at J = 0")
    return elements.real.sum(axis=1, dtype=np.float64)


def compare(rows, sample, n_max, U, V):
    sites, particles = len(sample), sum(sample)
    states = np.array(rows, dtype=np.float64 if sites == 2 else np.int32)
    space = nk.hilbert.Fock(N=sites, n_particles=particles, n_max=n_max)
    graph = nk.graph.Chain(sites, pbc=False)
    indices = np.asarray(space.states_to_local_indices(states))
    if indices.dtype.kind != "i" or not np.array_equal(indices, states):
        raise ValueError("expected signed local indices equal to occupations")

    bits = indices.dtype.itemsize * 8
    audits = [
        audit_diagonal(row, n_max=n_max, index_bits=bits, U=U, V=V)
        for row in rows
    ]
    exact = np.array([a.total for a in audits])
    risk = np.array([bool(a.risk_sites or a.risk_edges) for a in audits])

    couplings = dict(J=0.0, U=float(U), V=float(V))
    default = nk.operator.BoseHubbard(space, graph, **couplings)
    numba = nk.operator.BoseHubbardNumba(space, graph, **couplings)
    jax_values = diagonal(default, states)
    numba_values = diagonal(numba, states)
    jax_bad = np.abs(jax_values - exact) > ATOL
    numba_bad = np.abs(numba_values - exact) > ATOL

    i = rows.index(sample)
    return {
        "sites": sites,
        "particles": particles,
        "n_max": n_max,
        "term": "onsite" if U else "nearest_neighbor",
        "U": U,
        "V": V,
        "input_dtype": states.dtype.name,
        "index_dtype": indices.dtype.name,
        "rows": len(rows),
        "atol": ATOL,
        "risk_rows": np.count_nonzero(risk),
        "jax_disagreements": np.count_nonzero(jax_bad),
        "numba_disagreements": np.count_nonzero(numba_bad),
        "risk_jax_mismatches": np.count_nonzero(risk != jax_bad),
        "sample_state": " ".join(map(str, sample)),
        "sample_risk": int(risk[i]),
        "sample_exact": int(exact[i]),
        "sample_jax": float(jax_values[i]),
        "sample_numba": float(numba_values[i]),
    }


def cases():
    # The dimer probes one state per run, including two cap-only controls.
    for state, cap, U, V in (
        ((11, 0), 12, 4, 0),
        ((12, 0), 12, 4, 0),
        ((12, 0), 127, 4, 0),
        ((11, 11), 23, 0, 1),
        ((11, 12), 23, 0, 1),
        ((11, 12), 127, 0, 1),
        ((181, 0), 182, 2, 0),
        ((182, 0), 182, 2, 0),
    ):
        yield compare([state], state, cap, U, V)

    # Test every legal triple at the sample's particle number, once per term.
    for sample, cap in (
        ((9, 9, 9), 11),
        ((11, 12, 0), 12),
        ((12, 12, 0), 12),
        ((12, 12, 0), 127),
    ):
        particles = sum(sample)
        occupations = range(min(cap, particles) + 1)
        rows = [s for s in product(occupations, repeat=3) if sum(s) == particles]
        yield compare(rows, sample, cap, U=2, V=0)
        yield compare(rows, sample, cap, U=0, V=1)


if __name__ == "__main__":
    if jax.default_backend() != "cpu":
        raise RuntimeError("set JAX_PLATFORMS=cpu for this experiment")
    if nk.operator.BoseHubbard.__name__ != "BoseHubbardJax":
        raise RuntimeError("expected the JAX default in the pinned NetKet version")
    results = list(cases())
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
