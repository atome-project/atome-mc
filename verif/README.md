# verif/ — replayed Creusot/Why3 verification modules

Generated directory (from MC-1): replayed Creusot 0.16 / Why3 `.coma`
modules for `atome-mc-kernel`, produced by `cargo creusot --replay`
(`make creusot`). Committed like `atome-core/verif/` so proof state is
reviewable in PRs.

**Status (2026-12-26):** Populated with `189` generated `.coma` files
under `verif/atome_mc_kernel_rlib/` (**`185/185` proved (`100%`, `0`
unproved)** in `cargo creusot --replay -p atome-mc-kernel`; `185/189`
backed by replayed `.json` sessions in `why3find.proofs/`, with `4`
derived `AssertEq` closure `.coma` files requiring no `.json`; includes
`TallyStore::with_capacity` and the `ValidatedGrid<'a>` witness in
`search.rs`; `0/0` `#[trusted]`, **`0/0` Creusot frontend warnings
locked**). Do not edit files here by hand.
