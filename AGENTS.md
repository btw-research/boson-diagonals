# Verify one interaction energy in a caller

Use this check when a simulation gives a surprising diagonal energy
or you are changing the implementation that computes it. A floating-point
input can become a narrow integer index before multiplication. Separate
the two terms and keep the original state so a discrepancy leads to a
specific site or bond you can inspect.

## Establish the mapping

The [function](src/boson_diagonals.py) accepts one nonempty list or tuple
of plain Python integers in chain order. Each value counts particles at
that site and must equal its local index. Use zero-based positions.
A bond joins `i` to `i+1` once. Stop if the chain wraps or the numbering
differs. Supply these keyword arguments.

- `n_max` is the allowed occupancy at one site, from zero up to the
  largest representable nonnegative index. Every occupation must be in
  `0..n_max`. Check global constraints such as fixed particle number
  yourself.
- `index_bits` is the observed signed local index width, 8, 16, 32 or 64.
  In NetKet check the dtype and values of `space.states_to_local_indices(states)`
  as in [the comparison](experiments/compare.py). Do not infer the width
  from the input or final result type. A hypothetical width tests a
  condition only.
- `U` is the energy per pair within one site, `V` per pair across a
  bond. Use integers in the same units, with signs. All four arguments
  must be plain integers. Never round data to satisfy the checker.

Use this model at zero hopping and zero chemical potential. At `(12, 0)`
with `U=4, V=0`, the [pair count](README.md#what-the-function-counts)
gives `onsite=264` and `nearest_neighbor=0`. With 8-bit indices, 132
exceeds 127 at the first site. Expect `risk_sites=(0,)`. A flag is a
reason to compare actual results, even if the totals agree.

## Install the module

Use a disposable Python 3.12 or later environment. Run from the checkout
root. This writes to the environment and may fetch packaging tools.

```sh
python3 -m pip install .
```

The `btw-boson-diagonals` distribution installs `boson_diagonals`.
The module needs only the standard library. The examples, tests,
experiments and CSV are in the checkout.

## Check an external state

In another directory with the environment active, run this caller.
Keep the particle counts fixed and disable one interaction on the
second call. The independent count lists individual particles at
each site and enumerates pairs. Use it only for a small fixture.

```sh
python3 -B - <<'PY'
from itertools import combinations, product
from boson_diagonals import audit_diagonal

state = (12, 11, 1)
for v in (-1, 0):
    d = audit_diagonal(state, n_max=12, index_bits=8, U=2, V=v)
    inside = sum(1 for n in state for _ in combinations(range(n), 2))
    across = sum(1 for a, b in zip(state, state[1:])
                 for _ in product(range(a), range(b)))
    assert (d.onsite, d.nearest_neighbor) == (2*inside, v*across)
    assert d.total == 2*inside + v*across
    print(v, d.onsite, d.nearest_neighbor, d.total, d.risk_sites, d.risk_edges)
PY
```

Expect these two lines.

```text
-1 242 -143 99 (0,) ((0, 1),)
0 242 0 242 (0,) ()
```

Turning off the bond interaction leaves the site warning intact. If a
value differs, save the state, cap, width, units, operator, device and
versions. Compare each term separately and check whether the products
were widened before multiplication. A clean product check cannot rule
out a problem with sums or floating-point output. An invalid type or
value raises `TypeError` or `ValueError`. Stop and inspect the original
input before interpreting the energy.

## After a change

From the checkout root, run all twelve [tests](tests/test_diagonal.py).

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

Repeat the external caller after reinstalling changes to the module.
For a change to the boundary rule, include the 181 to 182 transition,
disabled terms and [cancellation](APPLICATIONS.md#look-for-cancellation).
For a change to the operator comparison, replay the
[CPU experiment](evidence/README.md#replay-on-cpu) in both modes.
Keep new observations separate from the pinned results.

See [citation](CITATION.cff), [software terms](LICENSE) and
[authorship, usage and dependency notices](NOTICE).
