# A CPU comparison on open chains

We compared two unmodified NetKet 3.24.0 operators with exact integer
pair counts. Each run uses an open chain of two or three sites, a fixed
particle number, no hopping and no chemical potential. We turn on one
interaction at a time so that a wrong sign in one term cannot cancel an
error in another.

## Read a row

Each line in [rows.csv](rows.csv) compares the same states with both
operators. The two-site cases check one named state apiece. Each
three-site case includes every ordered triple of occupations at that
particle count and cap.

- `rows` counts the states. `risk_rows` counts states with at least
  one flagged product. A disagreement means absolute error greater than
  `atol` (0.00001) in the energy units of `U` and `V`.
- `risk_jax_mismatches` counts states on which the flag and the JAX
  disagreement test differ. This compares the two decisions for each
  state, even if the aggregate counts are equal. It is zero throughout
  this table. This coincidence need not hold for other calculations.
- `sample_` fields belong to one state chosen in the [case list](../experiments/compare.py)
  before the call. `input_dtype` is the NumPy array type at entry.
  `index_dtype` is the signed type observed after conversion to local
  indices. The comparison also checks that the index values are the
  actual particle counts.

The following controls change the occupation cap while holding each
two-site state fixed. The cap changes which local index type NetKet
uses here. It does not change the pair count for either state.

| State | U | V | Cap | Indices | Exact | JAX | Numba |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| (12, 0) | 4 | 0 | 12 | int8 | 264 | −248 | 264 |
| (12, 0) | 4 | 0 | 127 | int16 | 264 | 264 | 264 |
| (11, 12) | 0 | 1 | 23 | int8 | 132 | −124 | 132 |
| (11, 12) | 0 | 1 | 127 | int16 | 132 | 132 | 132 |

A larger type moves the boundary. At cap 182 and `U=2, V=0`,
181 × 180 fits in a signed 16-bit integer. With one more particle the
product is 32,942. The default operator returned −32,594 for `(182, 0)`.

## Count the triples

Here the on-site check uses `U=2, V=0` and the bond check uses `U=0, V=1`.
The last two columns give JAX disagreements per term. Numba had zero
in each of these comparisons.

| Particles | Cap | Indices | States per term | On site | Adjacent |
| ---: | ---: | --- | ---: | ---: | ---: |
| 27 | 11 | int8 | 28 | 0 | 0 |
| 23 | 12 | int8 | 102 | 36 | 4 |
| 24 | 12 | int8 | 91 | 36 | 6 |
| 24 | 127 | int16 | 325 | 0 | 0 |

For example, with 23 particles and a cap of 12, exactly one site can
reach 12 at a time. Choose that site in three ways, then split the
remaining 11 particles in twelve ways. That gives the 36 on-site flags.
A bond product above 127 requires 11 and 12 on neighbouring sites.
There are two bonds and two orders, hence four flags.

## Where the products are computed

The installed [JAX implementation](https://github.com/netket/netket/blob/bb87955dc9f10238b1efc38bc49395788a024491/netket/operator/_bose_hubbard/jax.py#L54-L65)
passes local indices into the operator. The [two products](https://github.com/netket/netket/blob/bb87955dc9f10238b1efc38bc49395788a024491/netket/operator/_bose_hubbard/jax.py#L110-L124)
are formed before summing and scaling. The installed file and the linked
revision have SHA-256
`bff644844ca800e512d118ce99a2304224bd5bfa9cf479d1facdc9f78577c064`.

Credit to [Z-Denis](https://github.com/netket/netket/pull/1773) for the
JAX implementation, [vigsterkr](https://github.com/netket/netket/pull/1994)
for earlier precision work on hopping and output, and
[PhilipVinc](https://github.com/netket/netket/pull/2089) for switching
the default operator. This check concerns the diagonal interaction products.

The [comparison](../experiments/compare.py) uses `get_conn_padded`.
It rejects nonfinite or nonreal matrix elements and any nonzero entry
connecting different states. At zero hopping the remaining row sum
gives the diagonal. No diagonal position in the padded row is assumed.

## Replay on CPU

Use Bash in the checkout root with `uv`. We used Ubuntu 24.04 x86-64
and CPython 3.13.11. These commands create a temporary environment,
download Python if needed and install the [pinned stack](../experiments/requirements.txt).
Allow several GB of disk for the installation and caches and a few
minutes for compilation. The two runs use fresh Python processes.

```sh
lab=$(mktemp -d)
uv venv --python 3.13.11 "$lab/env"
p="$lab/env/bin/python"
uv pip sync -p "$p" --strict experiments/requirements.txt
uv pip check -p "$p"
uv pip freeze -p "$p" | cmp - experiments/requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 JAX_PLATFORMS=cpu
export PYTHONPATH=src
JAX_ENABLE_X64=1 NETKET_ENABLE_X64=1 "$p" -B experiments/compare.py > "$lab/rows.csv"
cmp "$lab/rows.csv" evidence/rows.csv
JAX_ENABLE_X64=0 NETKET_ENABLE_X64=0 "$p" -B experiments/compare.py > "$lab/rows32.csv"
cmp "$lab/rows32.csv" evidence/rows.csv
```

We saw float64 truncation warnings with 64-bit mode disabled. The
incoming two-site arrays still start as NumPy float64 in that run.
Both output files matched the recorded table byte for byte. Expect each
`cmp` to exit successfully without output. Check any difference before
drawing conclusions. Remove the temporary directory when finished.

These observations cover this CPU setup only. They establish no rate
for other states, devices or versions. [Integration guide](../AGENTS.md)
and [credit and terms](../NOTICE).
