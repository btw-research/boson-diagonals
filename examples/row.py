# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Run from the project root with PYTHONPATH=src python3 -B examples/row.py."""

from boson_diagonals import audit_diagonal


def show(state: tuple[int, ...], U: int, V: int) -> None:
    # Assume we observed signed 8-bit local indices for this example.
    row = audit_diagonal(state, n_max=12, index_bits=8, U=U, V=V)
    checks = [f"site {i}" for i in row.risk_sites]
    checks.extend(f"edge {i}-{j}" for i, j in row.risk_edges)
    action = "verify " + ", ".join(checks) if checks else "products fit int8"
    print(f"{state}  U={U} V={V}  exact={row.total}  {action}")


if __name__ == "__main__":
    show((11,), U=4, V=0)
    show((12,), U=4, V=0)
    show((11, 11), U=0, V=1)
    show((11, 12), U=0, V=1)
