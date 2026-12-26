(* SPDX-License-Identifier: MIT *)
(* - wilks proofs section                                                   - *)
(* AtomeMc -- Layer 1: Wilks coverage arithmetic (MC-WILKS-1..2).
 *
 * Status: arithmetic core + power monotonicity + finite-model
 * Bonferroni union bound proved 2026-12-25 (MC-3 proof slice).
 * The probabilistic coverage theorem itself remains post-MVP: it
 * needs a measure-theoretic probability development (IID model,
 * continuous CDF, order-statistic distribution). mathcomp-analysis
 * 1.20.0 is installed in the locked atome-rocq switch since
 * 2026-12-25 (see rocq/atome-rocq.opam.switch), so the library
 * prerequisite is met; the theorem development itself is future
 * work. The finite-model statements below are the proved MVP slice.
 * Rust artifact: crates/atome-mc-transport/src/tally.rs.
 *
 * Proved here:
 * - (reflection, vm_compute) the sample-size arithmetic that
 *   justifies n = 59 for one-sided 95/95 -- (95/100)^59 <= 1/20,
 *   equivalently 1 - (95/100)^59 >= 95/100.
 * - (induction) power monotonicity in the exponent: for all
 *   n >= 59, (95/100)^n <= 1/20 (base in [0,1]).
 * - (induction) a finite-model Bonferroni union bound: in a finite
 *   sample space with nonnegative rational weights, the probability
 *   of a union of events is bounded by the sum of the per-event
 *   probabilities, and hence by the sum of per-event budgets.
 *
 * Mandatory caveat preserved: Wilks coverage is PROBABILISTIC
 * (95/95), assumes the stated IID/continuous model, and is not an
 * unconditional guarantee for correlated batches. The union bound
 * below is a finite-model statement over explicitly weighted
 * outcomes, not a measure-theoretic theorem.
 *)

From Stdlib Require Import QArith QNsatz Arith Lia Bool.
Open Scope nat_scope.

(* - arithmetic core section                                                - *)

(** One-sided upper tolerance bound parameters: q = 95/100 of the
    population below the bound, confidence 95/100, so the failure
    probability budget is alpha = 1/20. *)
Definition WILKS_Q : Q := Qdiv 95 100.
Definition WILKS_ALPHA : Q := Qdiv 1 20.

(** (95/100)^59 <= 1/20: 59 samples suffice for one-sided 95/95. *)
Theorem wilks_59_power_bound : Qle (Qpower WILKS_Q 59) WILKS_ALPHA.
Proof.
  apply (proj1 (Qle_bool_iff (Qpower WILKS_Q 59) WILKS_ALPHA)).
  vm_compute. reflexivity.
Qed.

(** Equivalent form used by the Rust tally: 1 - (95/100)^59 >= 95/100. *)
Theorem wilks_59_coverage_arithmetic :
  Qle WILKS_Q (Qminus 1 (Qpower WILKS_Q 59)).
Proof.
  apply (proj1 (Qle_bool_iff WILKS_Q (Qminus 1 (Qpower WILKS_Q 59)))).
  vm_compute. reflexivity.
Qed.

(* - power monotonicity section                                             - *)

(** q^N as a nat-recursive power (Qpower takes a Z exponent, which
    does not reduce on variable nats; this Fixpoint does). *)
Fixpoint qpow (q : Q) (N : nat) : Q :=
  match N with
  | 0 => 1
  | S N' => Qmult q (qpow q N')
  end.

Lemma qpow_zero : forall q, qpow q 0 = (1 : Q).
Proof. intros. reflexivity. Qed.

Lemma qpow_succ : forall q N, qpow q (S N) = Qmult q (qpow q N).
Proof. intros. reflexivity. Qed.

(** Conversion-friendly step lemma: rewrite matching does not reduce
    Nat.add in the goal, so S m + k is exposed through this lemma
    (proved by reflexivity, i.e. definitional equality). *)
Lemma qpow_add_succ_l : forall q m k,
  qpow q (S m + k) = Qmult q (qpow q (m + k)).
Proof. intros. reflexivity. Qed.

Lemma qpow_nonneg : forall q N, Qle 0 q -> Qle 0 (qpow q N).
Proof.
  intros q N Hq. induction N as [|N IH].
  - rewrite qpow_zero.
    apply (proj1 (Qle_bool_iff _ _)). vm_compute. reflexivity.
  - rewrite qpow_succ. apply Qmult_le_0_compat. exact Hq. exact IH.
Qed.

Lemma qpow_le_one : forall q N, Qle 0 q -> Qle q 1 -> Qle (qpow q N) 1.
Proof.
  intros q N Hq0 Hq1. induction N as [|N IH].
  - rewrite qpow_zero. apply Qle_refl.
  - rewrite qpow_succ.
    assert (H : Qle (Qmult q (qpow q N)) (Qmult 1 1)).
    { apply Qmult_le_compat_nonneg.
      + split. exact Hq0. exact Hq1.
      + split. apply qpow_nonneg. exact Hq0. exact IH. }
    rewrite (Qmult_1_l 1) in H. exact H.
Qed.

Lemma qpow_add : forall q m k,
  Qeq (qpow q (m + k)) (Qmult (qpow q m) (qpow q k)).
Proof.
  intros q m k. induction m as [|m IH].
  - rewrite qpow_zero. rewrite (Qmult_1_l (qpow q k)). reflexivity.
  - rewrite (qpow_add_succ_l q m k). rewrite IH. rewrite (qpow_succ q m).
    nsatz.
Qed.

(** Power monotonicity in the exponent for a base in [0,1]:
    larger exponents give smaller powers. *)
Lemma qpow_monotone : forall q m n,
  Qle 0 q -> Qle q 1 -> (m <= n)%nat ->
  Qle (qpow q n) (qpow q m).
Proof.
  intros q m n Hq0 Hq1 Hmn.
  assert (Hadd : n = m + (n - m)) by lia.
  rewrite Hadd. rewrite (qpow_add q m (n - m)).
  assert (H : Qle (Qmult (qpow q m) (qpow q (n - m)))
                  (Qmult (qpow q m) 1)).
  { apply Qmult_le_compat_nonneg.
    + split. apply qpow_nonneg. exact Hq0. apply Qle_refl.
    + split. apply qpow_nonneg. exact Hq0.
      apply qpow_le_one. exact Hq0. exact Hq1. }
  rewrite (Qmult_1_r (qpow q m)) in H. exact H.
Qed.

(** Generalization of wilks_59_power_bound: every n >= 59 also
    satisfies (95/100)^n <= 1/20. *)
Theorem wilks_power_bound_general : forall n, (59 <= n)%nat ->
  Qle (qpow WILKS_Q n) WILKS_ALPHA.
Proof.
  intros n Hn.
  apply (Qle_trans (qpow WILKS_Q n) (qpow WILKS_Q 59) WILKS_ALPHA).
  - apply qpow_monotone.
    + apply (proj1 (Qle_bool_iff _ _)). vm_compute. reflexivity.
    + apply (proj1 (Qle_bool_iff _ _)). vm_compute. reflexivity.
    + exact Hn.
  - apply (proj1 (Qle_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(** Antitonicity of 1 - x (used for the coverage form). *)
Lemma antitone_one_minus : forall (a r : Q), Qle r a ->
  Qle (Qminus 1 a) (Qminus 1 r).
Proof.
  intros a r H.
  assert (Hopp : Qle (Qopp a) (Qopp r)).
  { apply Qopp_le_compat. exact H. }
  apply (Qplus_le_compat 1 1 (Qopp a) (Qopp r)).
  - apply Qle_refl.
  - exact Hopp.
Qed.

(** Generalization of wilks_59_coverage_arithmetic: for every
    n >= 59, 1 - (95/100)^n >= 95/100 (uses 95/100 = 1 - 1/20). *)
Theorem wilks_coverage_arithmetic_general : forall n, (59 <= n)%nat ->
  Qle WILKS_Q (Qminus 1 (qpow WILKS_Q n)).
Proof.
  intros n Hn.
  assert (Hbound : Qle (qpow WILKS_Q n) WILKS_ALPHA).
  { apply wilks_power_bound_general. exact Hn. }
  assert (Hanti : Qle (Qminus 1 WILKS_ALPHA)
                     (Qminus 1 (qpow WILKS_Q n))).
  { apply antitone_one_minus. exact Hbound. }
  assert (Heq : Qeq (Qminus 1 WILKS_ALPHA) WILKS_Q).
  { apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity. }
  rewrite Heq in Hanti. exact Hanti.
Qed.

(* - finite probability model section                                       - *)

(** Finite sample space {0..N-1} with rational weights w; an event
    is a boolean predicate on outcomes; its probability is the
    weight sum over the outcomes satisfying it. This is the finite
    model for the Bonferroni union bound (MC-WILKS-2). *)
Fixpoint weighted_sum (w : nat -> Q) (P : nat -> bool) (N : nat) : Q :=
  match N with
  | 0 => 0
  | S N' => Qplus (if P N' then w N' else 0) (weighted_sum w P N')
  end.

Lemma weighted_sum_succ : forall w P N,
  weighted_sum w P (S N) =
  Qplus (if P N then w N else 0) (weighted_sum w P N).
Proof. intros. reflexivity. Qed.

(** Bonferroni core, two events: P(A union B) <= P(A) + P(B) for
    nonnegative weights (outcomes in both events are counted twice
    on the right-hand side). *)
Theorem union_bound_two : forall w P Q N,
  (forall i, (i < N)%nat -> Qle 0 (w i)) ->
  Qle (weighted_sum w (fun i => orb (P i) (Q i)) N)
      (Qplus (weighted_sum w P N) (weighted_sum w Q N)).
Proof.
  intros w P Q N Hw. revert Hw.
  induction N as [|N IH]; intros Hw.
  - rewrite (Qplus_0_r 0). apply Qle_refl.
  - rewrite (weighted_sum_succ w (fun i => orb (P i) (Q i)) N).
    rewrite (weighted_sum_succ w P N).
    rewrite (weighted_sum_succ w Q N).
    assert (Hw' : forall i, (i < N)%nat -> Qle 0 (w i)).
    { intros i Hi. apply Hw. lia. }
    assert (IH' := IH Hw').
    destruct (P N); destruct (Q N).
    + (* P N = true, Q N = true *)
      assert (H1 : Qle (Qplus (w N)
                              (weighted_sum w (fun i => orb (P i) (Q i)) N))
                      (Qplus (w N) (Qplus (weighted_sum w P N)
                                         (weighted_sum w Q N)))).
      { apply Qplus_le_compat. apply Qle_refl. exact IH'. }
      assert (H2 : Qeq (Qplus (w N) (Qplus (weighted_sum w P N)
                                         (weighted_sum w Q N)))
                      (Qplus (Qplus (w N) (weighted_sum w P N))
                             (weighted_sum w Q N))).
      { nsatz. }
      rewrite H2 in H1.
      assert (Hwn : Qle 0 (w N)). { apply Hw. lia. }
      assert (H3 : Qle (weighted_sum w Q N)
                      (Qplus (w N) (weighted_sum w Q N))).
      { assert (H3' : Qle (Qplus 0 (weighted_sum w Q N))
                         (Qplus (w N) (weighted_sum w Q N))).
        { apply Qplus_le_compat. exact Hwn. apply Qle_refl. }
        rewrite (Qplus_0_l (weighted_sum w Q N)) in H3'. exact H3'. }
      assert (H4 : Qle (Qplus (Qplus (w N) (weighted_sum w P N))
                              (weighted_sum w Q N))
                      (Qplus (Qplus (w N) (weighted_sum w P N))
                             (Qplus (w N) (weighted_sum w Q N)))).
      { apply Qplus_le_compat. apply Qle_refl. exact H3. }
      exact (Qle_trans _ _ _ H1 H4).
    + (* P N = true, Q N = false *)
      assert (H1 : Qle (Qplus (w N)
                              (weighted_sum w (fun i => orb (P i) (Q i)) N))
                      (Qplus (w N) (Qplus (weighted_sum w P N)
                                         (weighted_sum w Q N)))).
      { apply Qplus_le_compat. apply Qle_refl. exact IH'. }
      assert (H2 : Qeq (Qplus (w N) (Qplus (weighted_sum w P N)
                                         (weighted_sum w Q N)))
                      (Qplus (Qplus (w N) (weighted_sum w P N))
                             (weighted_sum w Q N))).
      { nsatz. }
      rewrite H2 in H1.
      assert (H5 : Qle (weighted_sum w Q N)
                      (Qplus 0 (weighted_sum w Q N))).
      { rewrite (Qplus_0_l (weighted_sum w Q N)). apply Qle_refl. }
      assert (H6 : Qle (Qplus (Qplus (w N) (weighted_sum w P N))
                              (weighted_sum w Q N))
                      (Qplus (Qplus (w N) (weighted_sum w P N))
                             (Qplus 0 (weighted_sum w Q N)))).
      { apply Qplus_le_compat. apply Qle_refl. exact H5. }
      exact (Qle_trans _ _ _ H1 H6).
    + (* P N = false, Q N = true *)
      assert (H1 : Qle (Qplus (w N)
                              (weighted_sum w (fun i => orb (P i) (Q i)) N))
                      (Qplus (w N) (Qplus (weighted_sum w P N)
                                         (weighted_sum w Q N)))).
      { apply Qplus_le_compat. apply Qle_refl. exact IH'. }
      assert (H2 : Qeq (Qplus (w N) (Qplus (weighted_sum w P N)
                                         (weighted_sum w Q N)))
                      (Qplus (weighted_sum w P N)
                             (Qplus (w N) (weighted_sum w Q N)))).
      { nsatz. }
      rewrite H2 in H1.
      assert (H5 : Qle (weighted_sum w P N)
                      (Qplus 0 (weighted_sum w P N))).
      { rewrite (Qplus_0_l (weighted_sum w P N)). apply Qle_refl. }
      assert (H6 : Qle (Qplus (weighted_sum w P N)
                              (Qplus (w N) (weighted_sum w Q N)))
                      (Qplus (Qplus 0 (weighted_sum w P N))
                             (Qplus (w N) (weighted_sum w Q N)))).
      { apply Qplus_le_compat. exact H5. apply Qle_refl. }
      exact (Qle_trans _ _ _ H1 H6).
    + (* P N = false, Q N = false *)
      rewrite (Qplus_0_l (weighted_sum w (fun i => orb (P i) (Q i)) N)).
      rewrite (Qplus_0_l (weighted_sum w P N)).
      rewrite (Qplus_0_l (weighted_sum w Q N)).
      exact IH'.
Qed.

(* - family union bound section                                             - *)

(** Union predicate of the first K events of a family E. *)
Fixpoint union_pred (E : nat -> nat -> bool) (K : nat) (i : nat) : bool :=
  match K with
  | 0 => false
  | S K' => orb (E K' i) (union_pred E K' i)
  end.

(** Sum of the per-event probabilities of the first K events. *)
Fixpoint risk_sum (w : nat -> Q) (E : nat -> nat -> bool) (N K : nat) : Q :=
  match K with
  | 0 => 0
  | S K' => Qplus (weighted_sum w (E K') N) (risk_sum w E N K')
  end.

(** Sum of the first K per-event budgets. *)
Fixpoint alpha_sum (alpha : nat -> Q) (K : nat) : Q :=
  match K with
  | 0 => 0
  | S K' => Qplus (alpha K') (alpha_sum alpha K')
  end.

Lemma union_pred_succ : forall E K i,
  union_pred E (S K) i = orb (E K i) (union_pred E K i).
Proof. intros. reflexivity. Qed.

Lemma risk_sum_succ : forall w E N K,
  risk_sum w E N (S K) =
  Qplus (weighted_sum w (E K) N) (risk_sum w E N K).
Proof. intros. reflexivity. Qed.

Lemma alpha_sum_succ : forall alpha K,
  alpha_sum alpha (S K) = Qplus (alpha K) (alpha_sum alpha K).
Proof. intros. reflexivity. Qed.

Lemma weighted_sum_union_pred_zero : forall w E N,
  Qeq (weighted_sum w (union_pred E 0) N) 0.
Proof.
  intros w E N. induction N as [|N IH].
  - reflexivity.
  - rewrite (weighted_sum_succ w (union_pred E 0) N).
    rewrite IH. nsatz.
Qed.

Lemma weighted_sum_union_pred_succ : forall w E N K,
  Qeq (weighted_sum w (union_pred E (S K)) N)
      (weighted_sum w (fun i => orb (E K i) (union_pred E K i)) N).
Proof.
  intros w E N K. induction N as [|N IH].
  - reflexivity.
  - rewrite (weighted_sum_succ w (union_pred E (S K)) N).
    rewrite (weighted_sum_succ w (fun i => orb (E K i) (union_pred E K i)) N).
    rewrite IH. reflexivity.
Qed.

(** MC-WILKS-2 (finite model): the probability of the union of the
    first K events is bounded by the sum of their probabilities. *)
Theorem wilks_bonferroni_union : forall w E N K,
  (forall i, (i < N)%nat -> Qle 0 (w i)) ->
  Qle (weighted_sum w (union_pred E K) N) (risk_sum w E N K).
Proof.
  intros w E N K Hw. induction K as [|K IH].
  - rewrite (weighted_sum_union_pred_zero w E N). apply Qle_refl.
  - rewrite (weighted_sum_union_pred_succ w E N K).
    rewrite (risk_sum_succ w E N K).
    assert (Hub : Qle (weighted_sum w
                              (fun i => orb (E K i) (union_pred E K i)) N)
                     (Qplus (weighted_sum w (E K) N)
                            (weighted_sum w (union_pred E K) N))).
    { apply union_bound_two. exact Hw. }
    assert (Hsum : Qle (Qplus (weighted_sum w (E K) N)
                              (weighted_sum w (union_pred E K) N))
                      (Qplus (weighted_sum w (E K) N)
                             (risk_sum w E N K))).
    { apply Qplus_le_compat. apply Qle_refl. exact IH. }
    exact (Qle_trans _ _ _ Hub Hsum).
Qed.

(** Per-event risks bounded by per-event budgets imply the risk sum
    is bounded by the budget sum. *)
Lemma risk_sum_le_alpha_sum : forall w E N K alpha,
  (forall k, (k < K)%nat -> Qle (weighted_sum w (E k) N) (alpha k)) ->
  Qle (risk_sum w E N K) (alpha_sum alpha K).
Proof.
  intros w E N K alpha H. revert H.
  induction K as [|K IH]; intros H.
  - apply Qle_refl.
  - rewrite (risk_sum_succ w E N K). rewrite (alpha_sum_succ alpha K).
    apply Qplus_le_compat.
    + apply H. lia.
    + apply IH. intros k Hk. apply H. lia.
Qed.

(** MC-WILKS-2 budget form: if each per-event risk is within its
    budget, the union risk is within the sum of the budgets. *)
Theorem wilks_bonferroni_union_budget : forall w E N K alpha,
  (forall i, (i < N)%nat -> Qle 0 (w i)) ->
  (forall k, (k < K)%nat -> Qle (weighted_sum w (E k) N) (alpha k)) ->
  Qle (weighted_sum w (union_pred E K) N) (alpha_sum alpha K).
Proof.
  intros w E N K alpha Hw Hb.
  apply (Qle_trans (weighted_sum w (union_pred E K) N)
                  (risk_sum w E N K)
                  (alpha_sum alpha K)).
  - apply wilks_bonferroni_union. exact Hw.
  - apply risk_sum_le_alpha_sum. exact Hb.
Qed.

(* - witnesses section                                                      - *)

(** Concrete finite model: 4 equally weighted outcomes (weight 1/4
    each); event 0 = {0,1}, event 1 = {1,3}; per-event budgets 1/2.
    Union = {0,1,3} has probability 3/4 <= 1/2 + 1/2 = 1. *)
Definition witness_w (i : nat) : Q := Qdiv 1 4.

Definition witness_E (k i : nat) : bool :=
  match k with
  | 0 => Nat.ltb i 2
  | 1 => orb (Nat.eqb i 1) (Nat.eqb i 3)
  | _ => false
  end.

Definition witness_alpha (k : nat) : Q := Qdiv 1 2.

(** The per-event budget hypothesis is satisfiable. *)
Example witness_budget_holds : forall k, (k < 2)%nat ->
  Qle (weighted_sum witness_w (witness_E k) 4) (witness_alpha k).
Proof.
  intros k Hk.
  assert (k = 0%nat \/ k = 1%nat) by lia.
  destruct H as [Heq|Heq]; subst k;
    apply (proj1 (Qle_bool_iff _ _)); vm_compute; reflexivity.
Qed.

(** The union bound holds on the witness (reflection). *)
Example witness_union_bound :
  Qle (weighted_sum witness_w (union_pred witness_E 2) 4)
      (risk_sum witness_w witness_E 4 2).
Proof.
  apply (proj1 (Qle_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(** The budget form holds on the witness (reflection). *)
Example witness_union_budget :
  Qle (weighted_sum witness_w (union_pred witness_E 2) 4)
      (alpha_sum witness_alpha 2).
Proof.
  apply (proj1 (Qle_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(** Power monotonicity witness: n = 100 >= 59 also satisfies the
    bound (reflection). *)
Example witness_power_100 :
  Qle (qpow WILKS_Q 100) WILKS_ALPHA.
Proof.
  apply (proj1 (Qle_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(* - remaining obligations section                                          - *)

(* Post-MVP, requires a measure-theoretic probability development
   (mathcomp-analysis is installed in the locked switch since
   2026-12-25; the theorem development itself is future work --
   see header):

   Theorem wilks_95_95_coverage :
     forall F sample, ContinuousCDF F -> IID sample F ->
     length sample = 59 ->
       probability (F (maximum sample) >= 95/100) >= 95/100.

   The finite-model union bound above (MC-WILKS-2) is proved; the
   measure-theoretic union bound over continuous distributions
   remains post-MVP for the same reason. *)
