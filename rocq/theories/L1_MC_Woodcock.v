(* SPDX-License-Identifier: MIT *)
(* - woodcock proofs section                                                - *)
(* AtomeMc -- Layer 1: delta-tracking (Woodcock) proofs in a finite model.
 *
 * Status: FINITE-MODEL THEOREMS PROVED 2026-12-25 (MC-WOOD-1..4 in the
 * finite discretization, with reflection non-vacuity witnesses).
 * The general measure-theoretic statements remain post-MVP; see the
 * mandatory caveats at the end of this file.
 * Rust artifact: crates/atome-mc-kernel/src/woodcock.rs.
 *
 * Finite model (the discretization the theorems are stated in):
 * one-speed slab cut into N cells; cell i has total xs (xs i : Q).
 * A source particle enters cell 0 moving +x. Analog model: per-cell
 * real-capture probability (xs i), survival 1 - xs i. Delta model:
 * per-cell candidate probability maj (the majorant value itself, as
 * a probability -- the discrete analog of maj * d in the continuum
 * limit), conditional acceptance a i (the discrete analog of
 * xs i / maj); real probability maj * a i, virtual probability
 * maj * (1 - a i), survival 1 - maj * a i. One candidate draw per
 * cell: the same first-order discretization philosophy as
 * L1_MC_Estimators.v (per-cell probabilities are the discrete
 * analogs; the continuum statements are recovered in the limit).
 *
 * All quantities stay rational, so expectations compute by reflection
 * (vm_compute) on concrete parameters. The recursive expectations
 * below ARE computations over the finite path space (dynamic
 * programming from the last cell backwards); the closed forms are
 * proved against them by induction.
 *
 * Proof engineering notes: Qeq is a Z cross-product equality, so
 * `simpl` must never touch Q operations; unfolding steps use
 * definitional equation lemmas proved by reflexivity; ring algebra on
 * Qeq goals is closed by nsatz, which DOES use Qeq hypotheses in
 * context (empirically verified 2026-12-25); Qle goals are proved
 * manually via the QArith order lemmas (nsatz does NOT close Qle
 * goals); setoid rewriting works inside both Qeq and Qle goals
 * (Qle_comp instance); the local qmin avoids Qminmax, whose lemmas
 * use a Qcompare-based relation rather than Qle.
 *)

From Stdlib Require Import QArith QNsatz Arith Lia Bool.
Open Scope nat_scope.

(* - finite model section                                                   - *)

(** Per-cell minimum of a finite family (own definition: Qminmax's
    lemmas use a Qcompare-based relation, not Qle). *)
Definition qmin (x y : Q) : Q := if Qle_bool x y then x else y.

(** Minimum acceptance ratio over cells 0..N-1 (1 for the empty
    family). *)
Fixpoint min_accept (a : nat -> Q) (N : nat) : Q :=
  match N with
  | 0 => 1
  | S N' => qmin (a N') (min_accept a N')
  end.

(** Delta-tracking expected real-collision score over cells
    i..i+k-1, given the particle enters cell i: real collision in
    cell i scores 1 with probability maj * a i; otherwise (virtual
    collision or no candidate) the particle continues into the
    remaining cells with probability 1 - maj * a i. *)
Fixpoint delta_exp_k (a : nat -> Q) (maj : Q) (i k : nat) : Q :=
  match k with
  | 0 => 0
  | S k' => Qplus (Qmult maj (a i))
               (Qmult (Qminus 1 (Qmult maj (a i)))
                      (delta_exp_k a maj (S i) k'))
  end.

(** Analog expected real-collision score over cells i..i+k-1:
    real capture in cell i with probability xs i, survival
    1 - xs i continues. *)
Fixpoint analog_exp_k (xs : nat -> Q) (i k : nat) : Q :=
  match k with
  | 0 => 0
  | S k' => Qplus (xs i)
               (Qmult (Qminus 1 (xs i)) (analog_exp_k xs (S i) k'))
  end.

(** Survival product over cells i..i+k-1 (probability of passing
    all k cells without capture). *)
Fixpoint surv_prod (xs : nat -> Q) (i k : nat) : Q :=
  match k with
  | 0 => 1
  | S k' => Qmult (Qminus 1 (xs i)) (surv_prod xs (S i) k')
  end.

(** Delta expectation over the whole slab (cells 0..N-1). *)
Definition delta_expectation (a : nat -> Q) (maj : Q) (N : nat) : Q :=
  delta_exp_k a maj 0 N.

(** Analog expectation over the whole slab. *)
Definition analog_expectation (xs : nat -> Q) (N : nat) : Q :=
  analog_exp_k xs 0 N.

(** True capture probability of the finite slab (closed form):
    1 - product of per-cell survivals. *)
Definition capture_prob (xs : nat -> Q) (N : nat) : Q :=
  Qminus 1 (surv_prod xs 0 N).

(** Majorant validity in the finite model: every per-cell total xs
    is dominated by the majorant. *)
Definition majorant_valid (xs : nat -> Q) (maj : Q) (N : nat) : Prop :=
  forall i, (i < N)%nat -> Qle (xs i) maj.

(** Linear interpolation on a bracket at parameter t in [0,1]:
    (1-t)*a + t*b. *)
Definition lerp (t a b : Q) : Q :=
  Qplus (Qmult (Qminus 1 t) a) (Qmult t b).

(* - equation lemmas section                                                - *)

Lemma min_accept_succ : forall a N,
  min_accept a (S N) = qmin (a N) (min_accept a N).
Proof. intros. reflexivity. Qed.

Lemma delta_exp_k_succ : forall a maj i k,
  delta_exp_k a maj i (S k) =
  Qplus (Qmult maj (a i))
        (Qmult (Qminus 1 (Qmult maj (a i)))
               (delta_exp_k a maj (S i) k)).
Proof. intros. reflexivity. Qed.

Lemma analog_exp_k_succ : forall xs i k,
  analog_exp_k xs i (S k) =
  Qplus (xs i) (Qmult (Qminus 1 (xs i)) (analog_exp_k xs (S i) k)).
Proof. intros. reflexivity. Qed.

Lemma surv_prod_succ : forall xs i k,
  surv_prod xs i (S k) =
  Qmult (Qminus 1 (xs i)) (surv_prod xs (S i) k).
Proof. intros. reflexivity. Qed.

(* - helper lemmas section                                                  - *)

(** Cell-by-cell equality of the delta and analog dynamic-programming
    recursions under the per-cell rejection identity. *)
Lemma delta_analog_k : forall k i a xs maj,
  (forall j, (j < i + k)%nat -> Qeq (Qmult maj (a j)) (xs j)) ->
  Qeq (delta_exp_k a maj i k) (analog_exp_k xs i k).
Proof.
  induction k as [|k IH]; intros i a xs maj H.
  - reflexivity.
  - rewrite delta_exp_k_succ. rewrite analog_exp_k_succ.
    assert (Hi : Qeq (Qmult maj (a i)) (xs i)).
    { apply H. lia. }
    assert (Hrest : Qeq (delta_exp_k a maj (S i) k)
                        (analog_exp_k xs (S i) k)).
    { apply IH. intros j Hj. apply H. lia. }
    rewrite Hi. rewrite Hrest. reflexivity.
Qed.

(** Analog recursion against the closed-form survival product. *)
Lemma analog_capture_k : forall k i xs,
  Qeq (analog_exp_k xs i k) (Qminus 1 (surv_prod xs i k)).
Proof.
  induction k as [|k IH]; intros i xs.
  - nsatz.
  - rewrite analog_exp_k_succ. rewrite surv_prod_succ.
    rewrite IH. nsatz.
Qed.

(** Antitonicity of 1 - x (per-cell virtual fraction bound step). *)
Lemma virtual_fraction_cell : forall (a r : Q), Qle r a ->
  Qle (Qminus 1 a) (Qminus 1 r).
Proof.
  intros a r H.
  assert (Hopp : Qle (Qopp a) (Qopp r)).
  { apply Qopp_le_compat. exact H. }
  apply (Qplus_le_compat 1 1 (Qopp a) (Qopp r)).
  - apply Qle_refl.
  - exact Hopp.
Qed.

(** qmin lower-bounds both arguments. *)
Lemma qmin_le_l : forall x y, Qle (qmin x y) x.
Proof.
  intros x y. unfold qmin. destruct (Qle_bool x y) eqn:E.
  - apply Qle_refl.
  - assert (Hn : ~ Qle x y).
    { intro Hle. apply (proj2 (Qle_bool_iff x y)) in Hle.
      rewrite E in Hle. discriminate. }
    apply Qlt_le_weak. apply Qnot_le_lt. exact Hn.
Qed.

Lemma qmin_le_r : forall x y, Qle (qmin x y) y.
Proof.
  intros x y. unfold qmin. destruct (Qle_bool x y) eqn:E.
  - apply (proj1 (Qle_bool_iff x y)). exact E.
  - apply Qle_refl.
Qed.

(** min_accept lower-bounds every cell acceptance. *)
Lemma min_accept_lower : forall a N i, (i < N)%nat ->
  Qle (min_accept a N) (a i).
Proof.
  intros a N. induction N as [|N IH]; intros i Hi.
  - lia.
  - rewrite min_accept_succ.
    destruct (Nat.eq_dec i N) as [Heq | Hne].
    + subst i. apply qmin_le_l.
    + assert (i < N)%nat by lia.
      eapply Qle_trans. apply qmin_le_r. apply IH. assumption.
Qed.

(** Majorant validity follows from the rejection identity when
    acceptances lie in [0,1] and the majorant is nonnegative. *)
Lemma majorant_valid_of_rejection : forall (xs a : nat -> Q)
  (maj : Q) (i : nat),
  Qeq (Qmult maj (a i)) (xs i) -> Qle (a i) 1 -> Qle 0 maj ->
  Qle (xs i) maj.
Proof.
  intros xs a maj i Heq Ha1 Hmaj.
  rewrite <- Heq.
  assert (Hmul : Qle (Qmult maj (a i)) (Qmult maj 1)).
  { rewrite (Qmult_comm maj (a i)). rewrite (Qmult_comm maj 1).
    apply Qmult_le_compat_r. exact Ha1. exact Hmaj. }
  rewrite (Qmult_1_r maj) in Hmul.
  exact Hmul.
Qed.

(* - rejection correctness section                                          - *)

(** MC-WOOD-2: rejection correctness -- a candidate accepted with
    probability xs/maj reproduces the target flow: maj * (xs/maj)
    == xs whenever maj != 0. This is the algebraic content of
    "acceptance_probability = xs / maj". *)
Theorem rejection_correct : forall (xs maj : Q), ~ Qeq maj 0 ->
  Qeq (Qmult maj (Qdiv xs maj)) xs.
Proof.
  intros xs maj H. unfold Qdiv.
  rewrite (Qmult_assoc maj xs (/ maj)).
  rewrite (Qmult_comm maj xs).
  rewrite <- (Qmult_assoc xs maj (/ maj)).
  rewrite (Qmult_inv_r maj H).
  apply Qmult_1_r.
Qed.

(** Positive-majorant variant (the physically meaningful case). *)
Theorem rejection_correct_pos : forall (xs maj : Q), Qlt 0 maj ->
  Qeq (Qmult maj (Qdiv xs maj)) xs.
Proof.
  intros xs maj Hpos. apply rejection_correct.
  intro Heq. apply (Qlt_not_eq 0 maj Hpos). apply Qeq_sym. exact Heq.
Qed.

(* - headline theorems section                                              - *)

(** MC-WOOD-1 (finite model): delta tracking is unbiased -- the
    delta expectation equals the analog expectation, conditional on
    the per-cell rejection identity maj * a j == xs j (acceptance
    a j = xs j / maj). The operative hypothesis is the rejection
    identity; majorant_valid follows from it given 0 <= a j <= 1
    and 0 <= maj (see majorant_valid_of_rejection_all). *)
Theorem woodcock_unbiased : forall (xs a : nat -> Q) (maj : Q) (N : nat),
  (forall j, (j < N)%nat -> Qeq (Qmult maj (a j)) (xs j)) ->
  Qeq (delta_expectation a maj N) (analog_expectation xs N).
Proof.
  intros xs a maj N H.
  unfold delta_expectation, analog_expectation.
  apply delta_analog_k. intros j Hj. apply H. lia.
Qed.

(** Analog closed form: the analog expectation equals the true
    capture probability 1 - product of survivals. *)
Theorem analog_unbiased : forall (xs : nat -> Q) (N : nat),
  Qeq (analog_expectation xs N) (capture_prob xs N).
Proof.
  intros xs N. unfold analog_expectation, capture_prob.
  apply analog_capture_k.
Qed.

(** Corollary: under the rejection identity the delta expectation
    equals the true capture probability (both estimators unbiased
    for the same quantity). *)
Theorem delta_capture : forall (xs a : nat -> Q) (maj : Q) (N : nat),
  (forall j, (j < N)%nat -> Qeq (Qmult maj (a j)) (xs j)) ->
  Qeq (delta_expectation a maj N) (capture_prob xs N).
Proof.
  intros xs a maj N H.
  eapply Qeq_trans.
  - apply woodcock_unbiased. exact H.
  - apply analog_unbiased.
Qed.

(** MC-WOOD-3 (finite model): per-cell virtual fraction bound. The
    per-cell virtual fraction is 1 - a i; it is bounded by 1 minus
    the minimum acceptance ratio over the slab. The path-space
    expected virtual fraction is a candidate-weighted average of
    per-cell fractions and inherits the bound (post-MVP: needs the
    full path-space measure). *)
Theorem virtual_fraction_bound : forall (a : nat -> Q) (N i : nat),
  (i < N)%nat ->
  Qle (Qminus 1 (a i)) (Qminus 1 (min_accept a N)).
Proof.
  intros a N i Hi. apply virtual_fraction_cell.
  apply min_accept_lower. exact Hi.
Qed.

(** MC-WOOD-4 (positive part): endpoint domination proves bracket
    validity WHEN both xs and the majorant are linear on the bracket
    (lerp). Cross sections are nonnegative (Qle 0 x0, Qle 0 x1). *)
Theorem majorant_construction_sound : forall (t x0 x1 m0 m1 : Q),
  Qle 0 t -> Qle t 1 ->
  Qle x0 m0 -> Qle x1 m1 ->
  Qle 0 x0 -> Qle 0 x1 ->
  Qle (lerp t x0 x1) (lerp t m0 m1).
Proof.
  intros t x0 x1 m0 m1 Ht0 Ht1 Hx0 Hx1 Hx0n Hx1n.
  unfold lerp.
  assert (Hn1t : Qle 0 (Qminus 1 t)).
  { exact (proj1 (Qle_minus_iff t 1) Ht1). }
  apply Qplus_le_compat.
  - apply Qmult_le_compat_nonneg.
    + split. exact Hn1t. apply Qle_refl.
    + split. exact Hx0n. exact Hx0.
  - apply Qmult_le_compat_nonneg.
    + split. exact Ht0. apply Qle_refl.
    + split. exact Hx1n. exact Hx1.
Qed.

(** Majorant validity over the whole slab from the rejection
    identity (wraps majorant_valid_of_rejection). *)
Lemma majorant_valid_of_rejection_all : forall (xs a : nat -> Q)
  (maj : Q) (N : nat),
  (forall j, (j < N)%nat -> Qeq (Qmult maj (a j)) (xs j)) ->
  (forall j, (j < N)%nat -> Qle (a j) 1) ->
  Qle 0 maj ->
  majorant_valid xs maj N.
Proof.
  intros xs a maj N Hrej Ha1 Hmaj.
  unfold majorant_valid. intros i Hi.
  apply (majorant_valid_of_rejection xs a maj i).
  - apply Hrej. exact Hi.
  - apply Ha1. exact Hi.
  - exact Hmaj.
Qed.

(* - witnesses section                                                      - *)

(** Two-region one-speed slab, N = 4 cells: region A (cells 0,1)
    has xs = 1/4, region B (cells 2,3) has xs = 1/2; the majorant
    is constant at the larger region total 1/2. Acceptances:
    a = (1/4)/(1/2) = 1/2 in region A, a = (1/2)/(1/2) = 1 in
    region B. *)
Definition witness_xs (i : nat) : Q :=
  if Nat.ltb i 2 then Qdiv 1 4 else Qdiv 1 2.

Definition witness_a (i : nat) : Q :=
  if Nat.ltb i 2 then Qdiv 1 2 else 1.

Definition witness_maj : Q := Qdiv 1 2.

(** The witness satisfies the per-cell rejection identity. *)
Example witness_rejection : forall j, (j < 4)%nat ->
  Qeq (Qmult witness_maj (witness_a j)) (witness_xs j).
Proof.
  intros j Hj.
  assert (j = 0%nat \/ j = 1%nat \/ j = 2%nat \/ j = 3%nat) by lia.
  destruct H as [Heq|[Heq|[Heq|Heq]]]; subst j;
    apply (proj1 (Qeq_bool_iff _ _)); vm_compute; reflexivity.
Qed.

(** Analog and delta expectations are equal on the witness
    (reflection over the finite path space). *)
Example witness_unbiased :
  Qeq (delta_expectation witness_a witness_maj 4)
      (analog_expectation witness_xs 4).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(** Both expectations compute to the closed-form capture probability
    1 - (3/4)^2 * (1/2)^2 = 55/64. *)
Example witness_capture_value :
  Qeq (analog_expectation witness_xs 4) (Qdiv 55 64).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

Example witness_delta_value :
  Qeq (delta_expectation witness_a witness_maj 4) (Qdiv 55 64).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(** MC-WOOD-4 (negative part): endpoint domination alone does NOT
    prove bracket validity for nonlinear xs. Witness: majorant
    constant 1/2, xs(t) = 4t(1-t) -- dominated at both endpoints
    (0 <= 1/2) but xs(1/2) = 1 > 1/2 at the midpoint. *)
Definition xs_nonlin (t : Q) : Q :=
  Qmult (Qmult 4 t) (Qminus 1 t).

Example majorant_nonlinear_counterexample :
  Qle (xs_nonlin 0) (Qdiv 1 2) /\
  Qle (xs_nonlin 1) (Qdiv 1 2) /\
  ~ Qle (xs_nonlin (Qdiv 1 2)) (Qdiv 1 2).
Proof.
  split.
  - apply (proj1 (Qle_bool_iff _ _)). vm_compute. reflexivity.
  - split.
    + apply (proj1 (Qle_bool_iff _ _)). vm_compute. reflexivity.
    + unfold xs_nonlin. intro Hle.
      apply (proj2 (Qle_bool_iff _ _)) in Hle.
      vm_compute in Hle. discriminate.
Qed.

(* - remaining obligations section                                          - *)

(* Post-MVP, still open:
   - General measure-theoretic unbiasedness (continuous phase space,
     exponential free paths, Flocq realization bounds): needs a
     measure-theoretic probability development (mathcomp-analysis is
     installed in the locked switch since 2026-12-25; the development
     itself is future work); the finite model above is the MVP
     witness required by the spec.
   - Path-space expected virtual fraction (candidate-weighted
     average of per-cell fractions): the per-cell bound is proved
     (MC-WOOD-3); the averaged form needs the path-space measure.
   - MC-WOOD-5 majorant validity check (Creusot, Layer 2): the
     implemented runtime check is only at sampled points; it does
     not prove majorant validity everywhere.

   Mandatory caveats (must be preserved by every citing document):
   1. Unbiasedness is conditional on the rejection identity
      (acceptance = xs/maj per cell) and on majorant validity; it
      is an EXPECTATION statement, not a finite-sample convergence
      proof. Every reported value carries sigma.
   2. The finite model discretizes the slab (one candidate draw per
      cell, per-cell probabilities as discrete analogs); the
      continuum statements (exponential free paths, maj * exp(-maj*s)
      candidate density) are recovered only in the limit.
   3. Endpoint domination proves bracket validity ONLY for linear
      xs and majorant on the bracket (MC-WOOD-4); grid-max
      construction alone says nothing about nonlinear between-grid
      behavior. *)
