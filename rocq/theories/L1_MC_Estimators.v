(* SPDX-License-Identifier: MIT *)
(* - estimator proofs section                                               - *)
(* AtomeMc -- Layer 1: estimator unbiasedness & surface current.
 *
 * Status: FINITE-MODEL THEOREMS PROVED (MC-EST-1..3 in the finite
 * slab discretization, with reflection non-vacuity witnesses and
 * zero axioms). The general measure-theoretic statements remain
 * post-MVP; see the mandatory caveats at the end of this file.
 * Rust artifacts: kernel/src/estimator.rs and transport/src/tally.rs.
 *
 * Finite model (the discretization the theorems are stated in):
 * one-speed pure-absorber slab cut into N cells. A source particle
 * enters cell 0 moving +x. In each cell, analog capture occurs with
 * probability p and survival with q = 1 - p, independently per cell;
 * surviving all N cells means leakage. The per-cell track-length
 * contribution is p itself -- the discrete analog of Sigma_a * cell
 * width (continuum limit: p = 1 - exp(-Sigma_a d) -> Sigma_a d and
 * q^N -> exp(-Sigma_a L)). All quantities stay rational, so
 * expectations compute by reflection (vm_compute) on concrete
 * parameters.
 *
 * The recursive expectations below ARE computations over the finite
 * path space (dynamic programming over capture-cell / leak paths);
 * the closed forms are proved against them by induction.
 *
 * Proof engineering notes: Qeq is a Z cross-product equality, so
 * `simpl` must never touch Q operations (it unfolds them into
 * Qnum/QDen arithmetic); unfolding steps use definitional equation
 * lemmas proved by reflexivity, and ring algebra is closed by nsatz
 * (QNsatz provides the Q ring instance). Empirically verified
 * 2026-12-25: nsatz DOES use Qeq hypotheses in context (induction
hypotheses), so inductive steps need no rewrite chains -- unfold the
 * definitions in goal and IH, then nsatz. *)


From Stdlib Require Import QArith QNsatz Arith Lia Bool.
Open Scope nat_scope.

(* - finite slab model section                                              - *)

(** Per-cell survival probability q = 1 - p. *)
Definition survival (p : Q) : Q := Qminus 1 p.

(** q^N as a nat-recursive power (Qpower takes a Z exponent, which
    does not reduce on variable nats; this Fixpoint does). *)
Fixpoint qpow (q : Q) (N : nat) : Q :=
  match N with
  | 0 => 1
  | S N' => Qmult q (qpow q N')
  end.

(** Sum of q^i for i = 0..N-1 (geometric series, q = survival p). *)
Fixpoint geom_sum_q (p : Q) (N : nat) : Q :=
  match N with
  | 0 => 0
  | S N' => Qplus 1 (Qmult (survival p) (geom_sum_q p N'))
  end.

(** Expected collision score over the finite path space: capture in
    the first cell scores 1 (probability p); survival (probability q)
    continues into the remaining N-1 cells. Empty slab scores 0.
    This is the collision estimator of MC-EST-2 in the finite model. *)
Fixpoint collision_expectation (p : Q) (N : nat) : Q :=
  match N with
  | 0 => 0
  | S N' => Qplus p (Qmult (survival p) (collision_expectation p N'))
  end.

(** Expected track-length score in the finite model: linearity over
    cells gives p * P(reach cell i) summed over i = 0..N-1, and
    P(reach cell i) = q^i, hence p times the geometric sum.
    This is the track-length estimator of MC-EST-1 in the finite
    model. *)
Definition track_length_expectation (p : Q) (N : nat) : Q :=
  Qmult p (geom_sum_q p N).

(** True capture probability of the finite slab (closed form):
    1 - q^N, the discrete analog of 1 - exp(-Sigma_a L). *)
Definition capture_probability (p : Q) (N : nat) : Q :=
  Qminus 1 (qpow (survival p) N).

(** Crossing orientation on an exit surface, mirroring Sense in
    crates/atome-mc-kernel/src/estimator.rs. *)
Inductive surface_sense : Type :=
  | SensePositive
  | SenseNegative.

(** Signed crossing contribution: +w for SensePositive (+x outgoing),
    -w for SenseNegative (-x incoming). *)
Definition signed_crossing (w : Q) (s : surface_sense) : Q :=
  match s with
  | SensePositive => w
  | SenseNegative => Qopp w
  end.

(** Expected signed net outgoing current at x = L in the finite slab
    model: a particle surviving all N cells crosses x = L moving +x
    with unit weight (SensePositive, score +1); capture in any cell
    terminates the history before x = L (score 0). *)
Fixpoint surface_current_expectation (p : Q) (N : nat) : Q :=
  match N with
  | 0 => signed_crossing 1 SensePositive
  | S N' => Qplus (Qmult p 0)
                  (Qmult (survival p) (surface_current_expectation p N'))
  end.

(* - equation lemmas section                                                - *)

Lemma qpow_zero : forall q, qpow q 0 = (1 : Q).
Proof. intros. reflexivity. Qed.

Lemma qpow_succ : forall q N, qpow q (S N) = Qmult q (qpow q N).
Proof. intros. reflexivity. Qed.

Lemma geom_sum_q_zero : forall p, geom_sum_q p 0 = (0 : Q).
Proof. intros. reflexivity. Qed.

Lemma geom_sum_q_succ : forall p N,
  geom_sum_q p (S N) = Qplus 1 (Qmult (survival p) (geom_sum_q p N)).
Proof. intros. reflexivity. Qed.

Lemma collision_expectation_zero : forall p,
  collision_expectation p 0 = (0 : Q).
Proof. intros. reflexivity. Qed.

Lemma collision_expectation_succ : forall p N,
  collision_expectation p (S N) =
    Qplus p (Qmult (survival p) (collision_expectation p N)).
Proof. intros. reflexivity. Qed.

Lemma surface_current_zero : forall p,
  surface_current_expectation p 0 = (1 : Q).
Proof.
  intros. reflexivity.
Qed.

Lemma surface_current_succ : forall p N,
  surface_current_expectation p (S N) =
    Qplus (Qmult p 0)
          (Qmult (survival p) (surface_current_expectation p N)).
Proof.
  intros. reflexivity.
Qed.

Lemma signed_crossing_cancel : forall w : Q,
  Qeq (Qplus (signed_crossing w SensePositive)
             (signed_crossing w SenseNegative)) 0.
Proof.
  intro w. unfold signed_crossing. nsatz.
Qed.

(* - geometric identity section                                             - *)

(** Geometric series identity: p * (1 + q + ... + q^(N-1)) = 1 - q^N.
    Holds for every p (no side conditions). *)
Lemma geom_identity : forall p N,
  Qeq (Qmult p (geom_sum_q p N)) (capture_probability p N).
Proof.
  intros p N. induction N as [|N IH].
  - rewrite geom_sum_q_zero. unfold capture_probability. rewrite qpow_zero.
    nsatz.
  - rewrite geom_sum_q_succ. unfold capture_probability. rewrite qpow_succ.
    unfold capture_probability in IH. unfold survival in *.
    nsatz.
Qed.

(* - headline theorems section                                              - *)

(** MC-EST-2 (finite model): the collision estimator is unbiased --
    its expectation equals the true capture probability 1 - q^N. *)
Theorem collision_unbiased : forall p N,
  Qeq (collision_expectation p N) (capture_probability p N).
Proof.
  intros p N. induction N as [|N IH].
  - rewrite collision_expectation_zero. unfold capture_probability.
    rewrite qpow_zero. nsatz.
  - rewrite collision_expectation_succ. unfold capture_probability.
    rewrite qpow_succ. unfold capture_probability in IH.
    unfold survival in *. nsatz.
Qed.

(** MC-EST-1 (finite model): the track-length estimator is unbiased --
    its expectation equals the collision estimator's expectation
    (both equal the true capture probability). *)
Theorem track_length_unbiased : forall p N,
  Qeq (track_length_expectation p N) (collision_expectation p N).
Proof.
  intros p N.
  unfold track_length_expectation.
  rewrite geom_identity.
  rewrite collision_unbiased.
  reflexivity.
Qed.

(* - normalization section                                                  - *)

(** Non-vacuity / normalization: capture expectation plus leakage
    probability q^N sums to 1 -- the finite path space is exhaustive. *)
Theorem total_probability : forall p N,
  Qeq (Qplus (collision_expectation p N) (qpow (survival p) N)) 1.
Proof.
  intros p N. rewrite collision_unbiased. unfold capture_probability.
  nsatz.
Qed.

(* - surface current balance section                                        - *)

(** Expected signed net outgoing current at x = L equals the exact
    slab survival / leakage probability q^N. *)
Theorem surface_current_eq_leakage : forall p N,
  Qeq (surface_current_expectation p N) (qpow (survival p) N).
Proof.
  intros p N. induction N as [|N IH].
  - rewrite surface_current_zero, qpow_zero. nsatz.
  - rewrite surface_current_succ, qpow_succ.
    unfold survival in *. nsatz.
Qed.

(** MC-EST-3 (finite slab model): exact particle conservation --
    slab capture probability plus expected signed net outgoing
    surface current at x = L equals unit incoming source current 1. *)
Theorem surface_current_consistent : forall p N,
  Qeq (Qplus (capture_probability p N)
             (surface_current_expectation p N)) 1.
Proof.
  intros p N.
  rewrite surface_current_eq_leakage.
  unfold capture_probability.
  nsatz.
Qed.

(** Particle balance against the collision estimator expectation. *)
Theorem collision_surface_balance : forall p N,
  Qeq (Qplus (collision_expectation p N)
             (surface_current_expectation p N)) 1.
Proof.
  intros p N.
  rewrite collision_unbiased.
  apply surface_current_consistent.
Qed.

(** Particle balance against the track-length estimator expectation. *)
Theorem track_length_surface_balance : forall p N,
  Qeq (Qplus (track_length_expectation p N)
             (surface_current_expectation p N)) 1.
Proof.
  intros p N.
  rewrite track_length_unbiased.
  apply collision_surface_balance.
Qed.

(* - reflection witness section                                             - *)

(** Concrete witness: p = 1/2, N = 4 cells. Both estimator
    expectations compute by reflection to 15/16 = 1 - (1/2)^4, and
    are equal -- the finite-model analog of the analytic
    1 - exp(-Sigma_a L) exercised by the Rust integration tests
    (which are supporting evidence, not a proof). *)
Example witness_estimator_equality :
  Qeq (track_length_expectation (Qdiv 1 2) 4)
      (collision_expectation (Qdiv 1 2) 4).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

Example witness_collision_value :
  Qeq (collision_expectation (Qdiv 1 2) 4) (Qdiv 15 16).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

Example witness_track_length_value :
  Qeq (track_length_expectation (Qdiv 1 2) 4) (Qdiv 15 16).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(** Concrete MC-EST-3 witnesses at p = 1/2, N = 4: capture = 15/16,
    net outgoing surface current = 1/16, sum = 1 (by vm_compute). *)
Example witness_capture_value :
  Qeq (capture_probability (Qdiv 1 2) 4) (Qdiv 15 16).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

Example witness_surface_current_value :
  Qeq (surface_current_expectation (Qdiv 1 2) 4) (Qdiv 1 16).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

Example witness_surface_current_balance :
  Qeq (Qplus (capture_probability (Qdiv 1 2) 4)
             (surface_current_expectation (Qdiv 1 2) 4)) 1.
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

Example witness_surface_current_via_theorem :
  Qeq (Qplus (capture_probability (Qdiv 1 2) 4)
             (surface_current_expectation (Qdiv 1 2) 4)) 1.
Proof.
  apply surface_current_consistent.
Qed.

(* - remaining obligations section                                          - *)

(* Post-MVP, still open:
   - General measure-theoretic unbiasedness and multi-region oriented
     surface-current balance (continuous phase space, Flocq
     realization bounds, batch statistics): needs a measure-theoretic
     probability development (mathcomp-analysis is installed in the
     locked switch since 2026-12-25; the development itself is future
     work); the finite model above discharges MC-EST-1..3 in the
     finite slab discretization.

   Mandatory caveats (must be preserved by every citing document):
   1. Unbiasedness is an EXPECTATION statement, not a finite-sample
      convergence proof. Every reported value carries sigma.
   2. The finite model discretizes the slab; the continuum statements
      (exp(-Sigma_a L) leakage) are recovered only in the limit
      p = 1 - exp(-Sigma_a d), q^N -> exp(-Sigma_a L).
   3. The per-cell track-length contribution is the per-cell capture
      probability p (discrete analog of Sigma_a * d); this is the
      modeling choice that makes the finite-model equality exact. *)
