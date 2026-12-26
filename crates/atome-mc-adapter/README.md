# atome-mc-adapter

Quantization adapter for the `atome-mc` workspace.

Owns the `f64 -> int` boundary for hexagonal pin-lattice queries and multi-cell
tracking (`LatticeQuery`, `locate`, `center`, `distance_to_cell_boundary`,
`LatticeTracker`, `LatticeStep`) outside the Creusot-verified `atome-mc-kernel`
crate, because Creusot 0.16 cannot translate `FloatToInt` casts.

This follows the `atome-core` (`atome-mesh` <-> `atome-kernel`) separation
pattern: the adapter depends on `atome-mc-kernel`, never the reverse.

## Verification

- Intentionally excluded from `[workspace.metadata.creusot]`.
- Verified via analytic unit tests (full ring/sector roundtrips across
  `MAX_HEX_RINGS`, boundary queries, multi-cell tracking, fail-closed edge
  cases) and runnable doc-tests.
- Zero `unsafe`; scoped `as` conversion only inside `cube_round` after explicit
  finite envelope validation.

See `../../doc/PROOF-LAYERS.md` and `../../doc/BRIDGE-MAP.md`.
