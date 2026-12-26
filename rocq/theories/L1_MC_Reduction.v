(* SPDX-License-Identifier: MIT *)
(* - reduction proofs section                                               - *)
(* AtomeMc -- Layer 1: deterministic two-pass reductions (MC-RED-1..2).
 *
 * Status: MC-RED-1 (exact rational CTA arrival invariance) and
 * MC-RED-2 (IEEE-754 binary64 two-pass rounding error bound +
 * bitwise CTA arrival invariance) are proved below.
 * GPU artifacts: kernels/reduce_tallies.cu and compact_queue.cu.
 *
 * Canonical order required by the upgraded CUDA spec:
 * Blocks contain at most 256 consecutive lanes. Pass 1 sums each
 * block sequentially in ascending lane order. Pass 2 sums block
 * partials sequentially in ascending BLOCK index, not arrival
 * order. The CPU reference and emulation must use this same order
 * before live GPU bitwise parity is claimed.
 *
 * Models:
 * 1. Exact rational model (MC-RED-1, pure QArith, zero axioms):
 *    arrival-schedule permutation invariance over Q.
 * 2. IEEE-754 binary64 model (MC-RED-2, Flocq FLT_exp (-1074) 53,
 *    mode_NE, --ftz=false, standard Rocq classical-reals axioms only):
 *    explicit-hypothesis Higham rounding error bound for sequential
 *    Pass 1 (<= max_block_len lanes) + sequential Pass 2 (length
 *    blocks), plus bitwise CTA-scatter arrival invariance.
 *)

From Stdlib Require Import QArith QNsatz Arith Lia Bool Lists.List
  Sorting.Permutation.
Import ListNotations.
Open Scope nat_scope.

(* - two pass model section                                                 - *)

(** Pass 1: sum one block in ascending lane order (the block list is
    already in lane order; this order is fixed). *)
Definition pass1_partial (block : list Q) : Q :=
  fold_right Qplus (0 : Q) block.

(** Two-pass reduction over an arrival schedule: pass 1 computes each
    block's partial (lane order fixed inside the block); pass 2 sums
    the partials in the order the blocks appear in the schedule. *)
Definition scheduled_reduce (schedule : list (list Q)) : Q :=
  fold_right Qplus (0 : Q) (map pass1_partial schedule).

(** Canonical two-pass reduction: blocks in ascending block-index
    order (the identity arrival schedule). *)
Definition canonical_reduce (blocks : list (list Q)) : Q :=
  scheduled_reduce blocks.

(* - fold invariance section                                                - *)

Lemma fold_right_Qplus_cons : forall x l,
  fold_right Qplus (0 : Q) (x :: l) =
  Qplus x (fold_right Qplus (0 : Q) l).
Proof. intros. reflexivity. Qed.

(** Exact rational sums are invariant under list permutation
    (Q addition is associative and commutative). *)
Lemma fold_right_Qplus_perm : forall l1 l2,
  Permutation l1 l2 ->
  Qeq (fold_right Qplus (0 : Q) l1) (fold_right Qplus (0 : Q) l2).
Proof.
  intros l1 l2 H.
  induction H as [|x l l' Hperm IH|x y l|l1 l2 l3 H1 IH1 H2 IH2].
  - reflexivity.
  - rewrite (fold_right_Qplus_cons x l).
    rewrite (fold_right_Qplus_cons x l').
    rewrite IH. reflexivity.
  - rewrite (fold_right_Qplus_cons x (y :: l)).
    rewrite (fold_right_Qplus_cons y l).
    rewrite (fold_right_Qplus_cons y (x :: l)).
    rewrite (fold_right_Qplus_cons x l).
    nsatz.
  - eapply Qeq_trans. exact IH1. exact IH2.
Qed.

(* - headline theorems section                                              - *)

(** MC-RED-1: the two-pass reduction result is independent of the
    CTA arrival schedule -- any permutation of the arrival order
    gives the same result in exact arithmetic. The schedule permutes
    EVALUATION ARRIVAL only: within-block lane order and the block
    multiset remain fixed. Arbitrary input-lane permutation is
    explicitly not claimed. *)
Theorem two_pass_cta_arrival_independent : forall s1 s2,
  Permutation s1 s2 ->
  Qeq (scheduled_reduce s1) (scheduled_reduce s2).
Proof.
  intros s1 s2 H. unfold scheduled_reduce.
  apply fold_right_Qplus_perm.
  apply Permutation_map. exact H.
Qed.

(** Corollary: any arrival schedule that is a permutation of the
    canonical block order gives the canonical result. *)
Theorem two_pass_canonical_arrival_independent : forall blocks s,
  Permutation s blocks ->
  Qeq (scheduled_reduce s) (canonical_reduce blocks).
Proof.
  intros blocks s H. unfold canonical_reduce.
  apply two_pass_cta_arrival_independent. exact H.
Qed.

(* - witnesses section                                                      - *)

(** Required witness: values = [1; 2; 3; 4; 5], block size 2, so
    blocks = [[1;2]; [3;4]; [5]] with pass-1 partials [3; 7; 5] and
    pass-2 result 15. Two different CTA arrival schedules are
    evaluated and proved equal. *)
Definition witness_blocks : list (list Q) :=
  [[(1 : Q); (2 : Q)]; [(3 : Q); (4 : Q)]; [(5 : Q)]].

(** Arrival schedule 1: canonical order (blocks 0, 1, 2). *)
Definition witness_sched1 : list (list Q) := witness_blocks.

(** Arrival schedule 2: blocks arrive in order 1, 2, 0. *)
Definition witness_sched2 : list (list Q) :=
  [[(3 : Q); (4 : Q)]; [(5 : Q)]; [(1 : Q); (2 : Q)]].

(** The two schedules are permutations of each other. *)
Example witness_permutation :
  Permutation witness_sched1 witness_sched2.
Proof.
  unfold witness_sched1, witness_sched2, witness_blocks.
  change (Permutation
            ([[(1 : Q); (2 : Q)]] ++ [[(3 : Q); (4 : Q)]; [(5 : Q)]])
            ([[(3 : Q); (4 : Q)]; [(5 : Q)]] ++ [[(1 : Q); (2 : Q)]])).
  apply Permutation_app_comm.
Qed.

(** Pass-1 partials compute to [3; 7; 5] (reflection). *)
Example witness_partials_value :
  Qeq (pass1_partial [(1 : Q); (2 : Q)]) 3 /\
  Qeq (pass1_partial [(3 : Q); (4 : Q)]) 7 /\
  Qeq (pass1_partial [(5 : Q)]) 5.
Proof.
  split.
  - apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
  - split.
    + apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
    + apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(** Both arrival schedules reduce to 15 (reflection). *)
Example witness_reduce_value :
  Qeq (scheduled_reduce witness_sched1) 15.
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

Example witness_reduce_value_sched2 :
  Qeq (scheduled_reduce witness_sched2) 15.
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(** The two schedules give equal results -- proved TWO ways: by
    reflection, and by applying the headline theorem MC-RED-1 to the
    witness permutation (the theorem is non-vacuous). *)
Example witness_arrival_independent_refl :
  Qeq (scheduled_reduce witness_sched1)
      (scheduled_reduce witness_sched2).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

Example witness_arrival_independent_via_theorem :
  Qeq (scheduled_reduce witness_sched1)
      (scheduled_reduce witness_sched2).
Proof.
  apply two_pass_cta_arrival_independent.
  apply witness_permutation.
Qed.

(* - binary64 reduction definitions section                                 - *)

From Stdlib Require Import Reals ZArith Lra.
From Flocq Require Import Core.Core Core.Generic_fmt Core.FLT
  IEEE754.BinarySingleNaN.
From Flocq.Prop Require Import Relative Plus_error.
Open Scope R_scope.

Definition binary64 : Type := binary_float 53 1024.
Definition fexp64 : Z -> Z := FLT_exp (-1074) 53.

#[local] Instance red_prec53_pos : Prec_gt_0 53 := eq_refl.
#[local] Instance red_prec53_lt_1024 : Prec_lt_emax 53 1024 := eq_refl.
#[local] Instance red_fexp64_valid : Valid_exp fexp64 :=
  FLT_exp_valid (-1074) 53.

(** IEEE-754 binary64 unit roundoff u = 2^-53 and subnormal floor
    eta = 2^-1075 (round-to-nearest-even, --ftz=false). *)
Definition u64 : R := bpow radix2 (-53).
Definition eta64 : R := bpow radix2 (-1075).
Definition fl64 (x : R) : R := round radix2 fexp64 ZnearestE x.
Definition b64_add (x y : binary64) : binary64 := Bplus mode_NE x y.

(** Multiplicative rounding factor (1 + u64)^k - 1 and Higham bound
    gamma_k = k*u / (1 - k*u). *)
Definition gamma_u (k : nat) : R := (1 + u64) ^ k - 1.
Definition higham_gamma (k : nat) : R :=
  (INR k * u64) / (1 - INR k * u64).

(** Sequential left-to-right binary64 sum matching reduce_tallies.cu
    (Pass 1 ascending lane order and Pass 2 ascending block order). *)
Fixpoint seq_sum_f64 (acc : binary64) (xs : list binary64) : binary64 :=
  match xs with
  | [] => acc
  | x :: rest => seq_sum_f64 (b64_add acc x) rest
  end.

(** Explicit finiteness / no-overflow precondition on every operand
    and intermediate accumulator (matching mc_isfinite guards in
    reduce_tallies.cu). *)
Fixpoint seq_sum_all_finite (acc : binary64)
    (xs : list binary64) : Prop :=
  is_finite acc = true /\
  match xs with
  | [] => True
  | x :: rest =>
      is_finite x = true /\ seq_sum_all_finite (b64_add acc x) rest
  end.

Definition pass1_f64 (block : list binary64) : binary64 :=
  seq_sum_f64 (B754_zero false) block.

Definition two_pass_f64 (blocks : list (list binary64)) : binary64 :=
  seq_sum_f64 (B754_zero false) (map pass1_f64 blocks).

Fixpoint sum_R (xs : list R) : R :=
  match xs with
  | [] => 0
  | x :: rest => x + sum_R rest
  end.

Definition block_sum_R (block : list binary64) : R :=
  sum_R (map B2R block).

Definition block_sum_abs_R (block : list binary64) : R :=
  sum_R (map (fun x => Rabs (B2R x)) block).

Definition two_pass_exact_R (blocks : list (list binary64)) : R :=
  sum_R (map block_sum_R blocks).

Definition two_pass_abs_R (blocks : list (list binary64)) : R :=
  sum_R (map block_sum_abs_R blocks).

(** CTA slot scatter matching reduce_tallies_pass1 writing partials[blk]
    in arbitrary arrival order perm. *)
Fixpoint scatter_blocks (perm : list nat) (slot : nat -> binary64)
    (buf : nat -> binary64) : nat -> binary64 :=
  match perm with
  | [] => buf
  | bid :: rest =>
      let buf' := fun j => if Nat.eqb j bid then slot bid else buf j in
      scatter_blocks rest slot buf'
  end.

Definition two_pass_scatter_f64 (n_blocks : nat) (perm : list nat)
    (block_lanes : nat -> list binary64)
    (init_buf : nat -> binary64) : binary64 :=
  let part :=
    scatter_blocks perm (fun b => pass1_f64 (block_lanes b)) init_buf in
  seq_sum_f64 (B754_zero false) (map part (seq 0 n_blocks)).

(* - binary64 rounding lemmas section                                       - *)

Lemma fl64_error_FLT : forall x : R,
  Rabs (fl64 x - x) <= u64 * Rabs x + eta64.
Proof.
  intro x.
  destruct (error_N_FLT radix2 (-1074) 53 (eq_refl _)
              (fun n => negb (Z.even n)) x)
    as [eps [eta [Heps [Heta [_ Heq]]]]].
  unfold fl64, fexp64, u64, eta64.
  replace (round radix2 (FLT_exp (-1074) 53) ZnearestE x)
    with (x * (1 + eps) + eta) by (symmetry; exact Heq).
  replace (x * (1 + eps) + eta - x) with (eps * x + eta) by ring.
  eapply Rle_trans; [apply Rabs_triang|].
  rewrite Rabs_mult.
  apply Rplus_le_compat.
  - apply Rmult_le_compat_r; [apply Rabs_pos|].
    eapply Rle_trans; [exact Heps|].
    change (bpow radix2 (- (53) + 1)) with (bpow radix2 (1 + -53)).
    rewrite bpow_plus. change (bpow radix2 1) with 2. lra.
  - eapply Rle_trans; [exact Heta|].
    replace (-1075)%Z with (-1 + -1074)%Z by lia.
    rewrite bpow_plus. change (bpow radix2 (-1)) with (/ 2). lra.
Qed.

(** IEEE-754 binary64 addition relative error bound: subnormal sums of
    binary64 operands are exact under --ftz=false (FLT_format_plus_small),
    yielding pure relative error <= u64 = 2^-53 whenever finite. *)
Lemma b64_plus_rel_error : forall x y : binary64,
  is_finite x = true ->
  is_finite y = true ->
  is_finite (b64_add x y) = true ->
  Rabs (B2R (b64_add x y) - (B2R x + B2R y)) <=
    u64 * Rabs (B2R x + B2R y).
Proof.
  intros x y Hfx Hfy Hfs.
  pose proof (Bplus_correct 53 1024 red_prec53_pos red_prec53_lt_1024
                mode_NE x y Hfx Hfy) as Hp.
  change (Bplus mode_NE x y) with (b64_add x y) in Hp.
  change (SpecFloat.fexp 53 1024) with fexp64 in Hp.
  change (round_mode mode_NE) with ZnearestE in Hp.
  fold (fl64 (B2R x + B2R y)) in Hp.
  assert (Hlt : Rabs (fl64 (B2R x + B2R y)) < bpow radix2 1024).
  { destruct (Rlt_le_dec (Rabs (fl64 (B2R x + B2R y)))
                         (bpow radix2 1024)) as [H|H]; [exact H|].
    rewrite (Rlt_bool_false _ _ H) in Hp.
    destruct Hp as [Hsf _].
    destruct (b64_add x y); simpl in Hsf, Hfs; discriminate. }
  rewrite (Rlt_bool_true _ _ Hlt) in Hp.
  destruct Hp as [Hval _].
  rewrite Hval.
  destruct (Rle_or_lt (bpow radix2 (-1022)) (Rabs (B2R x + B2R y)))
    as [Hnorm | Hsub].
  - pose proof (relative_error_N_FLT_ex radix2 (-1074) 53 (eq_refl _)
                  (fun n => negb (Z.even n)) (B2R x + B2R y)) as Hrel.
    assert (Hn' : bpow radix2 (-1074 + 53 - 1) <= Rabs (B2R x + B2R y)).
    { replace (-1074 + 53 - 1)%Z with (-1022)%Z by lia. exact Hnorm. }
    destruct (Hrel Hn') as [eps [Heps Heq]].
    unfold fl64, fexp64.
    replace (round radix2 (FLT_exp (-1074) 53) ZnearestE
               (B2R x + B2R y))
      with ((B2R x + B2R y) * (1 + eps)) by (symmetry; exact Heq).
    replace ((B2R x + B2R y) * (1 + eps) - (B2R x + B2R y))
      with (eps * (B2R x + B2R y)) by ring.
    rewrite Rabs_mult. apply Rmult_le_compat_r; [apply Rabs_pos|].
    eapply Rle_trans; [exact Heps|].
    change (bpow radix2 (- (53) + 1)) with (bpow radix2 (1 + -53)).
    rewrite bpow_plus. change (bpow radix2 1) with 2.
    unfold u64. lra.
  - assert (Hfx_fmt : generic_format radix2 fexp64 (B2R x))
      by apply generic_format_B2R.
    assert (Hfy_fmt : generic_format radix2 fexp64 (B2R y))
      by apply generic_format_B2R.
    assert (Hflt_s : generic_format radix2 fexp64 (B2R x + B2R y)).
    { unfold fexp64. apply FLT_format_plus_small; try assumption.
      - exact red_prec53_pos.
      - apply Rlt_le. eapply Rlt_le_trans; [exact Hsub|].
        apply bpow_le. lia. }
    unfold fl64.
    rewrite (round_generic radix2 fexp64 ZnearestE _ Hflt_s).
    rewrite Rminus_diag, Rabs_R0.
    apply Rmult_le_pos; [apply bpow_ge_0 | apply Rabs_pos].
Qed.

Lemma gamma_u_nonneg : forall k : nat, 0 <= gamma_u k.
Proof.
  intro k. unfold gamma_u, u64.
  assert (H1 : 1 <= (1 + bpow radix2 (-53)) ^ k).
  { induction k as [|k' IH]; [simpl; lra|].
    cbn [pow]. pose proof (bpow_ge_0 radix2 (-53)). nra. }
  lra.
Qed.

Lemma gamma_u_mono : forall k1 k2 : nat,
  (k1 <= k2)%nat -> gamma_u k1 <= gamma_u k2.
Proof.
  intros k1 k2 Hle. unfold gamma_u, u64.
  assert (Hstep : forall k,
    (1 + bpow radix2 (-53)) ^ k <= (1 + bpow radix2 (-53)) ^ S k).
  { intro k. cbn [pow]. pose proof (bpow_ge_0 radix2 (-53)).
    assert (0 <= (1 + bpow radix2 (-53)) ^ k) by (apply pow_le; lra).
    nra. }
  induction Hle; [lra | pose proof (Hstep m); lra].
Qed.

Lemma gamma_u_le_higham_gamma : forall k : nat,
  INR k * u64 < 1 -> gamma_u k <= higham_gamma k.
Proof.
  intros k Hlt. unfold gamma_u, higham_gamma.
  assert (Hu : 0 <= u64) by apply bpow_ge_0.
  assert (Hpow : forall j : nat,
    INR j * u64 < 1 -> (1 + u64) ^ j <= / (1 - INR j * u64)).
  { induction j as [|j' IH]; intro Hj; cbn [pow].
    - cbn [INR pow]. rewrite Rmult_0_l, Rminus_0_r, Rinv_1. lra.
    - rewrite S_INR in Hj |- *.
      assert (Hj' : INR j' * u64 < 1) by nra.
      specialize (IH Hj').
      apply Rle_trans with ((1 + u64) * / (1 - INR j' * u64)).
      + apply Rmult_le_compat_l; [lra | exact IH].
      + apply Rmult_le_reg_r with (1 - INR j' * u64); [lra|].
        apply Rmult_le_reg_r with (1 - (INR j' + 1) * u64); [lra|].
        assert (H1 :
          (1 + u64) * / (1 - INR j' * u64) * (1 - INR j' * u64)
          * (1 - (INR j' + 1) * u64) =
          (1 + u64) * (1 - (INR j' + 1) * u64)) by (field; lra).
        assert (H2 :
          / (1 - (INR j' + 1) * u64) * (1 - INR j' * u64)
          * (1 - (INR j' + 1) * u64) =
          1 - INR j' * u64) by (field; lra).
        rewrite H1, H2.
        assert (Hsq : 0 <= (INR j' + 1) * (u64 * u64)).
        { apply Rmult_le_pos; [pose proof (pos_INR j'); lra
                             | apply Rle_0_sqr]. }
        assert (Hexp :
          (1 + u64) * (1 - (INR j' + 1) * u64) =
          1 - INR j' * u64 - (INR j' + 1) * (u64 * u64)) by ring.
        lra. }
  specialize (Hpow k Hlt).
  apply Rle_trans with (/ (1 - INR k * u64) - 1); [lra|].
  assert (Heq :
    / (1 - INR k * u64) - 1 = (INR k * u64) / (1 - INR k * u64))
    by (field; lra).
  lra.
Qed.

(* - two pass error bound section                                           - *)

Lemma block_sum_abs_nonneg : forall block : list binary64,
  0 <= block_sum_abs_R block.
Proof.
  unfold block_sum_abs_R.
  induction block as [|x rest IH]; simpl; [lra|].
  pose proof (Rabs_pos (B2R x)). lra.
Qed.

Lemma block_sum_R_le_abs : forall block : list binary64,
  Rabs (block_sum_R block) <= block_sum_abs_R block.
Proof.
  unfold block_sum_R, block_sum_abs_R.
  induction block as [|x rest IH]; simpl.
  - rewrite Rabs_R0. lra.
  - eapply Rle_trans; [apply Rabs_triang | lra].
Qed.

Lemma two_pass_abs_nonneg : forall blocks : list (list binary64),
  0 <= two_pass_abs_R blocks.
Proof.
  unfold two_pass_abs_R.
  induction blocks as [|b rest IH]; simpl; [lra|].
  pose proof (block_sum_abs_nonneg b). lra.
Qed.

Lemma seq_sum_lanes_error_bound :
  forall (xs : list binary64) (acc : binary64)
    (acc_R acc_abs : R) (d_acc : nat),
    seq_sum_all_finite acc xs ->
    0 <= acc_abs ->
    Rabs acc_R <= acc_abs ->
    Rabs (B2R acc - acc_R) <= gamma_u d_acc * acc_abs ->
    Rabs (B2R (seq_sum_f64 acc xs) - (acc_R + block_sum_R xs)) <=
      gamma_u (d_acc + length xs) * (acc_abs + block_sum_abs_R xs).
Proof.
  unfold block_sum_R, block_sum_abs_R.
  induction xs as [|x rest IH];
    intros acc acc_R acc_abs d_acc Hfin Hnn Habs Hacc; simpl in *.
  - rewrite Rplus_0_r, Rplus_0_r, Nat.add_0_r. exact Hacc.
  - destruct Hfin as [Hacc_fin [Hx_fin Hrest_fin]].
    assert (Hnext_fin : is_finite (b64_add acc x) = true).
    { destruct rest; simpl in Hrest_fin; tauto. }
    pose proof (b64_plus_rel_error acc x Hacc_fin Hx_fin Hnext_fin)
      as Hadd.
    pose proof (Rabs_pos (B2R x)) as Hx_nn.
    pose proof (gamma_u_nonneg d_acc) as Hgnn.
    assert (Hu : 0 <= u64) by apply bpow_ge_0.
    assert (Hstep_lin :
      Rabs (B2R acc + B2R x - (acc_R + B2R x)) <=
        gamma_u d_acc * (acc_abs + Rabs (B2R x))).
    { replace (B2R acc + B2R x - (acc_R + B2R x))
        with (B2R acc - acc_R) by ring.
      nra. }
    assert (Habs_sum :
      Rabs (B2R acc + B2R x) <=
        (1 + gamma_u d_acc) * (acc_abs + Rabs (B2R x))).
    { replace (B2R acc + B2R x)
        with ((acc_R + B2R x) + (B2R acc - acc_R)) by ring.
      eapply Rle_trans; [apply Rabs_triang|].
      eapply Rle_trans; [apply Rplus_le_compat_r; apply Rabs_triang|].
      nra. }
    assert (Hnext_err :
      Rabs (B2R (b64_add acc x) - (acc_R + B2R x)) <=
        gamma_u (S d_acc) * (acc_abs + Rabs (B2R x))).
    { replace (B2R (b64_add acc x) - (acc_R + B2R x))
        with ((B2R (b64_add acc x) - (B2R acc + B2R x))
              + (B2R acc + B2R x - (acc_R + B2R x))) by ring.
      eapply Rle_trans; [apply Rabs_triang|].
      unfold gamma_u in *. cbn [pow]. nra. }
    assert (Hih := IH (b64_add acc x) (acc_R + B2R x)
                      (acc_abs + Rabs (B2R x)) (S d_acc)
                      Hrest_fin ltac:(lra)
                      ltac:(eapply Rle_trans; [apply Rabs_triang | lra])
                      Hnext_err).
    replace (acc_R + (B2R x + sum_R (map B2R rest)))
      with (acc_R + B2R x + sum_R (map B2R rest)) by ring.
    replace (acc_abs
             + (Rabs (B2R x)
                + sum_R (map (fun x0 => Rabs (B2R x0)) rest)))
      with (acc_abs + Rabs (B2R x)
            + sum_R (map (fun x0 => Rabs (B2R x0)) rest)) by ring.
    replace (d_acc + S (length rest))%nat
      with (S d_acc + length rest)%nat by lia.
    exact Hih.
Qed.

Lemma pass1_f64_error_bound : forall block : list binary64,
  seq_sum_all_finite (B754_zero false) block ->
  Rabs (B2R (pass1_f64 block) - block_sum_R block) <=
    gamma_u (length block) * block_sum_abs_R block.
Proof.
  intros block Hfin. unfold pass1_f64.
  assert (H0 : Rabs (B2R (B754_zero false : binary64) - 0) <=
               gamma_u 0%nat * 0).
  { simpl. rewrite Rminus_0_r, Rabs_R0, Rmult_0_r. lra. }
  pose proof (seq_sum_lanes_error_bound block (B754_zero false) 0 0 0%nat
                Hfin ltac:(lra) ltac:(rewrite Rabs_R0; lra) H0) as Hb.
  rewrite Rplus_0_l, Rplus_0_l, Nat.add_0_l in Hb.
  exact Hb.
Qed.

Lemma pass2_seq_error_bound :
  forall (blocks : list (list binary64)) (acc : binary64)
    (acc_R acc_abs : R) (d_acc max_len : nat),
    Forall (fun b => seq_sum_all_finite (B754_zero false) b) blocks ->
    Forall (fun b => (length b <= max_len)%nat) blocks ->
    seq_sum_all_finite acc (map pass1_f64 blocks) ->
    0 <= acc_abs ->
    Rabs acc_R <= acc_abs ->
    Rabs (B2R acc - acc_R) <= gamma_u d_acc * acc_abs ->
    Rabs (B2R (seq_sum_f64 acc (map pass1_f64 blocks))
          - (acc_R + two_pass_exact_R blocks)) <=
      gamma_u (Nat.max d_acc max_len + length blocks)
      * (acc_abs + two_pass_abs_R blocks).
Proof.
  unfold two_pass_exact_R, two_pass_abs_R.
  induction blocks as [|b rest IH];
    intros acc acc_R acc_abs d_acc max_len Hfin Hlen Hseq Hnn Habs Hacc;
    simpl in *.
  - rewrite Rplus_0_r, Rplus_0_r, Nat.add_0_r.
    eapply Rle_trans; [exact Hacc|].
    apply Rmult_le_compat_r; [exact Hnn | apply gamma_u_mono; lia].
  - inversion Hfin as [|? ? Hbf Hfin_r]; subst.
    inversion Hlen as [|? ? Hbl Hlen_r]; subst.
    destruct Hseq as [Hacc_fin [Hb_fin Hseq_r]].
    assert (Hnext_fin : is_finite (b64_add acc (pass1_f64 b)) = true).
    { destruct rest; simpl in Hseq_r; tauto. }
    pose proof (b64_plus_rel_error acc (pass1_f64 b)
                  Hacc_fin Hb_fin Hnext_fin) as Hadd.
    pose proof (pass1_f64_error_bound b Hbf) as Hbe.
    pose proof (block_sum_abs_nonneg b) as Hb_nn.
    pose proof (block_sum_R_le_abs b) as Hb_le.
    set (d0 := Nat.max d_acc max_len).
    assert (Hg_acc : gamma_u d_acc <= gamma_u d0)
      by (apply gamma_u_mono; lia).
    assert (Hg_b : gamma_u (length b) <= gamma_u d0)
      by (apply gamma_u_mono; lia).
    assert (Hg0_nn : 0 <= gamma_u d0) by apply gamma_u_nonneg.
    assert (Hu : 0 <= u64) by apply bpow_ge_0.
    assert (Hstep_lin :
      Rabs (B2R acc + B2R (pass1_f64 b) - (acc_R + block_sum_R b)) <=
        gamma_u d0 * (acc_abs + block_sum_abs_R b)).
    { replace (B2R acc + B2R (pass1_f64 b) - (acc_R + block_sum_R b))
        with ((B2R acc - acc_R)
              + (B2R (pass1_f64 b) - block_sum_R b)) by ring.
      eapply Rle_trans; [apply Rabs_triang | nra]. }
    assert (Habs_sum :
      Rabs (B2R acc + B2R (pass1_f64 b)) <=
        (1 + gamma_u d0) * (acc_abs + block_sum_abs_R b)).
    { replace (B2R acc + B2R (pass1_f64 b))
        with ((acc_R + block_sum_R b)
              + (B2R acc + B2R (pass1_f64 b)
                 - (acc_R + block_sum_R b))) by ring.
      eapply Rle_trans; [apply Rabs_triang|].
      eapply Rle_trans;
        [apply Rplus_le_compat_r; apply Rabs_triang | lra]. }
    assert (Hnext_err :
      Rabs (B2R (b64_add acc (pass1_f64 b)) - (acc_R + block_sum_R b)) <=
        gamma_u (S d0) * (acc_abs + block_sum_abs_R b)).
    { replace (B2R (b64_add acc (pass1_f64 b))
               - (acc_R + block_sum_R b))
        with ((B2R (b64_add acc (pass1_f64 b))
               - (B2R acc + B2R (pass1_f64 b)))
              + (B2R acc + B2R (pass1_f64 b)
                 - (acc_R + block_sum_R b))) by ring.
      eapply Rle_trans; [apply Rabs_triang|].
      unfold gamma_u in *. cbn [pow]. nra. }
    assert (Hih := IH (b64_add acc (pass1_f64 b))
                      (acc_R + block_sum_R b)
                      (acc_abs + block_sum_abs_R b)
                      (S d0) max_len Hfin_r Hlen_r Hseq_r
                      ltac:(lra)
                      ltac:(eapply Rle_trans; [apply Rabs_triang | lra])
                      Hnext_err).
    replace (acc_R + (block_sum_R b + sum_R (map block_sum_R rest)))
      with (acc_R + block_sum_R b + sum_R (map block_sum_R rest)) by ring.
    replace (acc_abs + (block_sum_abs_R b
                        + sum_R (map block_sum_abs_R rest)))
      with (acc_abs + block_sum_abs_R b
            + sum_R (map block_sum_abs_R rest)) by ring.
    eapply Rle_trans; [exact Hih|].
    apply Rmult_le_compat_r.
    + pose proof (two_pass_abs_nonneg rest).
      unfold two_pass_abs_R in *. lra.
    + apply gamma_u_mono. unfold d0. lia.
Qed.

(** MC-RED-2: IEEE-754 binary64 rounding error bound on canonical
    two-pass block-ordered reduction (Pass 1 sequential ascending
    lanes <= max_block_len; Pass 2 sequential ascending block index),
    under explicit finite-input, no-overflow, round-to-nearest-even,
    --ftz=false, and Higham small-count hypotheses. *)
Theorem two_pass_error_bound :
  forall (blocks : list (list binary64)) (max_block_len : nat),
    Forall (fun b => seq_sum_all_finite (B754_zero false) b) blocks ->
    Forall (fun b => (length b <= max_block_len)%nat) blocks ->
    seq_sum_all_finite (B754_zero false) (map pass1_f64 blocks) ->
    INR (max_block_len + length blocks) * u64 < 1 ->
    Rabs (B2R (two_pass_f64 blocks) - two_pass_exact_R blocks) <=
      gamma_u (max_block_len + length blocks)
      * two_pass_abs_R blocks /\
    Rabs (B2R (two_pass_f64 blocks) - two_pass_exact_R blocks) <=
      higham_gamma (max_block_len + length blocks)
      * two_pass_abs_R blocks.
Proof.
  intros blocks max_block_len Hfin Hlen Hseq Hsmall.
  unfold two_pass_f64.
  assert (H0 : Rabs (B2R (B754_zero false : binary64) - 0) <=
               gamma_u 0%nat * 0).
  { simpl. rewrite Rminus_0_r, Rabs_R0, Rmult_0_r. lra. }
  pose proof (pass2_seq_error_bound blocks (B754_zero false) 0 0 0%nat
                max_block_len Hfin Hlen Hseq ltac:(lra)
                ltac:(rewrite Rabs_R0; lra) H0) as Hbase.
  rewrite Rplus_0_l, Rplus_0_l, Nat.max_0_l in Hbase.
  pose proof (two_pass_abs_nonneg blocks) as Hnn.
  assert (Hhg : gamma_u (max_block_len + length blocks) <=
                higham_gamma (max_block_len + length blocks)).
  { apply gamma_u_le_higham_gamma. exact Hsmall. }
  split; [exact Hbase | nra].
Qed.

Lemma scatter_blocks_write_present :
  forall (perm : list nat) (slot buf : nat -> binary64) (bid : nat),
    In bid perm ->
    scatter_blocks perm slot buf bid = slot bid.
Proof.
  induction perm as [|h rest IH]; intros slot buf bid Hin;
    [contradiction|].
  simpl in Hin |- *.
  destruct Hin as [-> | Hin_rest].
  - assert (Hstay : forall l b,
      scatter_blocks l slot b bid = b bid \/
      scatter_blocks l slot b bid = slot bid).
    { clear. induction l as [|x xs IHx]; intro b; [left; reflexivity|].
      simpl.
      destruct (IHx (fun j => if Nat.eqb j x then slot x else b j))
        as [H|H]; [|right; exact H].
      rewrite H. destruct (Nat.eqb bid x) eqn:Heq.
      - apply Nat.eqb_eq in Heq; subst x. right; reflexivity.
      - left; reflexivity. }
    destruct (Hstay rest
                (fun j => if Nat.eqb j bid then slot bid else buf j))
      as [H|H]; [rewrite H, Nat.eqb_refl; reflexivity | exact H].
  - exact (IH slot (fun j => if Nat.eqb j h then slot h else buf j)
              bid Hin_rest).
Qed.

Lemma scatter_blocks_perm_exact :
  forall (n_blocks : nat) (perm : list nat)
    (slot init_buf : nat -> binary64) (bid : nat),
    Permutation perm (seq 0 n_blocks) ->
    (bid < n_blocks)%nat ->
    scatter_blocks perm slot init_buf bid = slot bid.
Proof.
  intros n_blocks perm slot init_buf bid Hperm Hlt.
  apply scatter_blocks_write_present.
  eapply Permutation_in; [apply Permutation_sym; exact Hperm|].
  apply in_seq. lia.
Qed.

(** Bitwise CTA-arrival invariance in IEEE-754 binary64: scattering
    Pass-1 partials into canonical block slots and summing in ascending
    block index order yields identical binary64 bits across all CTA
    arrival permutations and arbitrary scratch-buffer contents. *)
Theorem two_pass_f64_cta_perm_independent :
  forall (n_blocks : nat) (perm1 perm2 : list nat)
    (block_lanes : nat -> list binary64)
    (init1 init2 : nat -> binary64),
    Permutation perm1 (seq 0 n_blocks) ->
    Permutation perm2 (seq 0 n_blocks) ->
    two_pass_scatter_f64 n_blocks perm1 block_lanes init1 =
    two_pass_scatter_f64 n_blocks perm2 block_lanes init2.
Proof.
  intros n_blocks perm1 perm2 block_lanes init1 init2 Hp1 Hp2.
  unfold two_pass_scatter_f64.
  f_equal.
  apply map_ext_in. intros bid Hin.
  apply in_seq in Hin.
  rewrite (scatter_blocks_perm_exact n_blocks perm1 _ init1 bid Hp1
             ltac:(lia)).
  rewrite (scatter_blocks_perm_exact n_blocks perm2 _ init2 bid Hp2
             ltac:(lia)).
  reflexivity.
Qed.

(* - binary64 reduction witnesses section                                   - *)

Definition b64_1 : binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-52) eq_refl.
Definition b64_2 : binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-51) eq_refl.
Definition b64_3 : binary64 :=
  @B754_finite 53 1024 false 6755399441055744 (-51) eq_refl.
Definition b64_4 : binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-50) eq_refl.
Definition b64_5 : binary64 :=
  @B754_finite 53 1024 false 5629499534213120 (-50) eq_refl.
Definition b64_15 : binary64 :=
  @B754_finite 53 1024 false 8444249301319680 (-49) eq_refl.

Definition witness_f64_blocks : list (list binary64) :=
  [[b64_1; b64_2]; [b64_3; b64_4]; [b64_5]].

(** Computational IEEE-754 reflection witness:
    two_pass_f64 [[1; 2]; [3; 4]; [5]] has exact bit representation
    15.0 in IEEE-754 binary64. *)
Example witness_two_pass_f64_value :
  B2SF (two_pass_f64 witness_f64_blocks) = B2SF b64_15.
Proof.
  reflexivity.
Qed.

(** Non-vacuity witness: instantiates MC-RED-2 two_pass_error_bound
    on the concrete 3-block, max-2-lane fixture [[1; 2]; [3; 4]; [5]]. *)
Example witness_two_pass_error_bound_nonvac :
  Rabs (B2R (two_pass_f64 witness_f64_blocks)
        - two_pass_exact_R witness_f64_blocks) <=
    higham_gamma (2 + length witness_f64_blocks)
    * two_pass_abs_R witness_f64_blocks.
Proof.
  refine (proj2 (two_pass_error_bound witness_f64_blocks 2%nat _ _ _ _)).
  - unfold witness_f64_blocks.
    repeat constructor; repeat split; try exact I; reflexivity.
  - unfold witness_f64_blocks.
    repeat constructor; simpl; lia.
  - unfold witness_f64_blocks.
    repeat split; try exact I; reflexivity.
  - unfold witness_f64_blocks. simpl.
    assert (Hu : u64 <= / 16).
    { unfold u64.
      eapply Rle_trans; [apply bpow_le with (e2 := (-4)%Z); lia|].
      change (bpow radix2 (-4)) with (/ 16).
      lra. }
    pose proof (bpow_ge_0 radix2 (-53)) as Hu0.
    fold u64 in Hu0.
    lra.
Qed.

(* - remaining obligations section                                          - *)

(* Post-MVP, still open:
   - MC-RED-3/4 (Layer 3): tally reduction DAG equivalence and
     compaction scan DAG equivalence for reduce_tallies.cu and
     compact_queue.cu; opgraph DAG/branch traces, Faial DRF, NVRTC
     flags, and live compute-sanitizer/parity gates.

   Mandatory caveats (must be preserved by every citing document):
   1. MC-RED-1 is an exact-arithmetic statement over Q; MC-RED-2
      bounds IEEE-754 binary64 rounding error under explicit
      finiteness, no-overflow, round-to-nearest-even, --ftz=false,
      and Higham small-count hypotheses.
   2. The schedule permutes evaluation arrival only; within-block
      lane order and the block multiset are fixed. Arbitrary
      input-lane permutation is explicitly not claimed. *)
