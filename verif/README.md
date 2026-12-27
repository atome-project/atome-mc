# verif/ — replayed Creusot/Why3 verification modules

Generated directory (from MC-1): replayed Creusot 0.16 / Why3 `.coma`
modules for `atome-mc-kernel`, produced by `cargo creusot --replay`
(`make creusot`). Committed like `atome-core/verif/` so proof state is
reviewable in PRs.

**Status (2026-12-26):** Populated with `189` generated `.coma` files
under `verif/atome_mc_kernel_rlib/` (**`185/185` proved (`100%`, `0`
unproved)** in `cargo creusot --replay -p atome-mc-kernel`; `185/189`
backed by replayed `.json` sessions in `why3find.proofs/`, with `4`
derived `AssertEq` closure `.coma` files requiring no `.json`).

**Transparent non-derive breakdown:** Of the `189` total `.coma` files,
**`99`** are non-derive algorithmic/logic modules (excluding derived
`Clone`/`Debug`/`Default`/`PartialEq`/`DeepModel`/`Eq`/`AssertEq` impls),
covering **`83` contracted non-derive functions** (`181` user-written
contract attributes [`#[requires]`/`#[ensures]`/`#[invariant]`/`#[variant]`/
`#[logic]`] + `4` `Invariant` type invariants across `StreamAllocator`,
`TallyStore`, `HexLattice`, and `ValidatedGrid<'a>`), with **`0/0`
`#[trusted]`**, **`0` `extern_spec!`**, and **`0/0` Creusot frontend
warnings locked** in `scripts/check_creusot_warnings.sh`. Replayed live in
CI via `ghcr.io/atome-project/creusot-why3:0.16`. Do not edit files here by
hand.
