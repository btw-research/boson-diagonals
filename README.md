# Boson Diagonals

Check a Bose–Hubbard energy before trusting a simulation. Give this small
Python function the particle counts along an open chain and get the exact
interaction energy, plus the sites and bonds to check for integer overflow.

## Why this exists

Before a long simulation, try a state whose energy you can count by hand.
For twelve particles on the first of two sites and none on the second,
[NetKet 3.24.0 on CPU](evidence/README.md) gave **−248 instead of 264**
with its default operator. We supplied double-precision numbers, but the
operator converted them to small integers before multiplying them.

## What's inside

- [`audit_diagonal`](src/boson_diagonals.py) counts pairs using Python
  integers. It needs only the standard library.
- [Four examples](examples/row.py) cross two product boundaries.
  [Twelve tests](tests/test_diagonal.py) cover signed widths from 8 to
  64 bits, disabled terms and errors that cancel.
- [A CPU comparison](experiments/compare.py) runs the default JAX and
  alternative Numba operators in NetKet 3.24.0 on the same states.
  [The table](evidence/rows.csv) records the disagreements and one
  example state per case.
- [Applications](APPLICATIONS.md) · [Integration guide](AGENTS.md)

## What changes at twelve

Each pair of particles at the same site contributes an energy `U`.
The twelfth particle joins eleven others. It adds eleven new pairs.

| Particles | Product before halving | Pairs | Energy at U = 4 |
| ---: | ---: | ---: | ---: |
| 11 | 11 × 10 = 110 | 55 | 220 |
| 12 | 12 × 11 = 132 | 66 | 264 |

A signed 8-bit integer holds at most 127. The particle count fits.
Even the pair count fits. **The product used to calculate it does not.**
In 8-bit arithmetic 132 wraps to −124. Multiplying by U/2 gives −248.

## Try two boundaries

From the checkout root with Python 3.12 or later. No install or download
needed.

```sh
PYTHONPATH=src python3 -B examples/row.py
```

```text
(11,)  U=4 V=0  exact=220  products fit int8
(12,)  U=4 V=0  exact=264  verify site 0
(11, 11)  U=0 V=1  exact=121  products fit int8
(11, 12)  U=0 V=1  exact=132  verify edge 0-1
```

The first two lines omit the empty second site. It contributes zero.
The last two lines count pairs across adjacent sites, each worth `V`.
Here 11 × 12 crosses the same boundary. The flags tell you which products
to check if the multiplication uses signed 8-bit indices. The example
runs the checker alone.

## When to use it

- [Investigate an unexpected sign](APPLICATIONS.md#check-a-single-state)
  by isolating the contribution from each interaction.
- [Compare two implementations](APPLICATIONS.md#compare-implementations)
  with the same state and a measured local index width.
- [Test for cancellation](APPLICATIONS.md#look-for-cancellation)
  when the final energy looks right.

## What we measured

On an open chain of three sites with 23 particles and at most 12 per
site, there are 102 possible states. On CPU, the default NetKet operator
disagreed with the exact count on **36 of 102** for the on-site term
alone and **4 of 102** for the adjacent term alone. Numba agreed on all
102 in both checks. With 27 particles and a cap of 11, both operators
agreed on all 28 states for each term.

These are complete counts for those tiny spaces, with an absolute error
tolerance of 0.00001 in the chosen energy units. The frequency in
other simulations is unknown. [Conditions and wider controls](evidence/README.md).

## What the function counts

A state lists occupations `n[i]` starting at site zero. For each site,
there are `n[i] × (n[i] − 1)` ordered pairs. Divide by two to count each
pair once. On each bond, every particle on the left can pair with every
particle on the right. Count each adjacent bond once, without connecting
the last site back to the first.

```text
onsite           = U × sum over sites of n[i] × (n[i] − 1) / 2
nearest_neighbor = V × sum over bonds of n[i] × n[i+1]
total            = onsite + nearest_neighbor
```

For an active term, a site or bond is flagged when its individual
product **before** division or scaling exceeds `2**(index_bits - 1) - 1`.
A zero coupling disables that term. A total above the limit alone
raises no flag. The function returns zero-based site and bond positions.

## Limits

Supply a nonempty list or tuple of occupations in site order. Use plain
integer counts from 0 through `n_max` and integer couplings. Assume an
open chain, zero hopping
(`J = 0`) and zero chemical potential. Supply the actual signed local
index width, which can differ from the type of your input array.
The flags assume the products use that width. An implementation that
widens first can be correct. Two errors can also cancel. The flags do
not cover sums, output rounding, other graph edges or an entire spectrum.

## Change the width

Keep the state and couplings fixed. Each of the eleven particles on
the left can pair with twelve on the right, so the energy stays 132.
Only the warning should change.

```sh
PYTHONPATH=src python3 -B - <<'PY'
from boson_diagonals import audit_diagonal
for bits in (8, 16):
    d = audit_diagonal((11, 12), n_max=23, index_bits=bits, U=0, V=1)
    print(bits, d.total, d.risk_edges)
PY
```

Expect `8 132 ((0, 1),)` then `16 132 ()`.
[Rebuild the CPU comparison](evidence/README.md#replay-on-cpu) or
[check an installed copy](AGENTS.md#check-an-external-state).

## Credit and use

Nick Oak, with research, implementation, testing and writing assistance
from OpenAI Codex. [Citation](CITATION.cff). Credit to the
[NetKet contributors](https://www.netket.org/) for the operators.
[Prior work](evidence/README.md#where-the-products-are-computed).

Software and code snippets are source-available under
[PolyForm Noncommercial 1.0.0](LICENSE). Original prose and measurements
use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[NOTICE](NOTICE) explains eligible institutions regardless of funding
and separate dependency terms. For [commercial software terms](https://github.com/btw-research/boson-diagonals/issues),
post only a non-confidential request to connect.
