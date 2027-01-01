# Checks for an open chain

## Check a single state

If a repulsive interaction produces a negative diagonal, save the state,
couplings, site order and index type from the failing run. Use
[`audit_diagonal`](src/boson_diagonals.py) first with the on-site term
alone, then with the adjacent term alone. Compare against the operator
on exactly that state.

In [the two-site comparison](evidence/rows.csv), state `(12, 0)` at
`U=4, V=0` and cap 12 gives 264 by pair counting and Numba. The JAX
result is −248. Check the product at site zero before investigating the
optimizer. If the model includes other energy terms, isolate the mapping
to these two terms first.

## Compare implementations

Before switching backends, save a state below and a state above the first
product boundary. Compare the two energies and the index widths on
the same inputs. [The CPU replay](evidence/README.md#replay-on-cpu)
includes `(11, 11)` and `(11, 12)` at `U=0, V=1`. Only the second
disagreed on the tested signed 8-bit path.

Changing the occupation cap can also change the set of states. The
[cap-only control](evidence/README.md#read-a-row) keeps the state fixed.
Do not treat a larger cap as a general fix.

## Look for cancellation

A regression check of only the total can miss two wrong terms.
At `(12, 11)` with `U=2, V=−1` the exact contributions are 242
and −132. Their sum is 110. If each product of 132 wraps to −124,
the contributions become −14 and 124. The sum is still 110.

The [cancellation test](tests/test_diagonal.py) checks that the site and
bond remain flagged. This is an arithmetic example. Measure the terms
separately before attributing cancellation to a specific backend.
