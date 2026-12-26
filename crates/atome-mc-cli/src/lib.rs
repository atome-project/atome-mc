// SPDX-License-Identifier: MIT

//! # atome-mc-cli library — benchmark deck registry
//!
//! Library companion to the `atome-mc` binary (`src/main.rs`). Kept separate so
//! the benchmark deck registry ([`decks`]) is unit-tested and reusable by
//! external runners without invoking the CLI binary.

// - modules section                                                                  - //

pub mod decks;
