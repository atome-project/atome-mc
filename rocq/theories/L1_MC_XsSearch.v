(* SPDX-License-Identifier: MIT *)
(* - xssearch proofs section                                                - *)
(* AtomeMc -- Layer 1 proofs: CE grid search brackets & interp error.
 *
 * Status: BRIDGE-MAP rows MC-XS-1..3 are proved below (MC-XS-1 and
 * MC-XS-2 landed 2026-12-25 in pure QArith with zero axioms; MC-XS-3
 * IEEE-754 binary64 linear interpolation error bound proved below
 * using Flocq error_N_FLT with explicit finiteness, boundedness, and
 * rounding hypotheses). Every theorem closes with Qed.
 * Rust artifact: crates/atome-mc-kernel/src/search.rs (C2).
 *
 * Model: the grid is a finite function g : nat -> Q with length
 * len, mirroring the Rust slice. Bracket search stays in Q so
 * reflection witnesses compute via vm_compute with zero axioms.
 * Linear interpolation rounding error (MC-XS-3) uses Flocq binary64
 * (FLT_exp (-1074) 53, mode_NE, --ftz=false, unit roundoff 2^-53)
 * with explicit finiteness / no-overflow and boundedness hypotheses
 * (standard Rocq stdlib classical-reals axioms only; zero custom
 * axioms). Log-log transcendental bounds remain post-MVP.
 *
 * StrictlyIncreasing is stated in transitive form (equivalent to
 * adjacent strict increase on a finite grid); this is the form the
 * proofs consume. InRange is an explicit hypothesis of the tie-rule
 * theorem (it follows from e == g i and the index bounds).
 *
 * Notation: nat_scope is open for index arithmetic; Q relations
 * and operations are written with explicit names (Qlt, Qle, Qminus,
 * Qdiv, Qeq) because Q_scope notations shadow nat notations.
 *)

From Stdlib Require Import QArith Arith Lia Bool.
Open Scope nat_scope.

(* - definitions section                                                    - *)

Definition StrictlyIncreasing (g : nat -> Q) (len : nat) : Prop :=
  forall i j : nat, i < j -> j < len -> Qlt (g i) (g j).

Definition InRange (g : nat -> Q) (len : nat) (e : Q) : Prop :=
  2 <= len /\ Qle (g 0) e /\ Qle e (g (len - 1)).

Definition BracketSpec (g : nat -> Q) (len : nat) (e : Q)
    (lo hi : nat) (t : Q) : Prop :=
  hi = lo + 1 /\
  hi < len /\
  Qle (g lo) e /\ Qle e (g hi) /\
  Qeq t (Qdiv (Qminus e (g lo)) (Qminus (g hi) (g lo))) /\
  Qle 0 t /\ Qle t 1.

(** f64 clamp(0,1) mirrored on Q. *)
Definition clamp01 (t : Q) : Q :=
  if Qle_bool t 0 then 0
  else if Qle_bool 1 t then 1
  else t.

(** Binary search mirror of Rust bracket(): invariant
    g lo <= e <= g hi, midpoint (lo+hi)/2, right-tie rule. *)
Fixpoint bracket_loop (g : nat -> Q) (e : Q) (lo hi fuel : nat) :
    nat * nat :=
  match fuel with
  | 0 => (lo, hi)
  | S fuel' =>
      if Nat.ltb (lo + 1) hi then
        if Qle_bool (g ((lo + hi) / 2)) e then
          bracket_loop g e ((lo + hi) / 2) hi fuel'
        else
          bracket_loop g e lo ((lo + hi) / 2) fuel'
      else (lo, hi)
  end.

Definition bracket (g : nat -> Q) (len : nat) (e : Q) :
    option (nat * nat * Q) :=
  if Nat.ltb 1 len then
    if Qle_bool (g 0) e && Qle_bool e (g (len - 1)) then
      let '(lo, hi) := bracket_loop g e 0 (len - 1) len in
      let span := Qminus (g hi) (g lo) in
      if Qle_bool span 0 then None
      else Some (lo, hi, clamp01 (Qdiv (Qminus e (g lo)) span))
    else None
  else None.

(* - q helper lemmas section                                                - *)

Lemma Qdiv_nonneg : forall (a b : Q),
  Qle 0 a -> Qlt 0 b -> Qle 0 (Qdiv a b).
Proof.
  intros a b Ha Hb. unfold Qdiv.
  setoid_rewrite <- (Qmult_0_l (Qinv b)).
  apply Qmult_le_compat_r.
  - exact Ha.
  - apply Qinv_le_0_compat. apply Qlt_le_weak. exact Hb.
Qed.

Lemma Qdiv_le_one : forall (a b : Q),
  Qle a b -> Qlt 0 b -> Qle (Qdiv a b) 1.
Proof.
  intros a b Hab Hb.
  assert (Hbne : ~ Qeq b 0).
  { intros Heq0. setoid_rewrite Heq0 in Hb.
    apply Qlt_irrefl in Hb. exact Hb. }
  apply (proj1 (Qmult_le_r (Qdiv a b) 1 b Hb)).
  setoid_rewrite (Qmult_comm (Qdiv a b) b).
  setoid_rewrite (Qmult_div_r a b Hbne).
  setoid_rewrite (Qmult_1_l b).
  exact Hab.
Qed.

Lemma Qsub_le_compat_r : forall (a b c : Q),
  Qle a b -> Qle (Qminus a c) (Qminus b c).
Proof.
  intros a b c H.
  apply (proj2 (Qle_minus_iff (Qminus a c) (Qminus b c))).
  assert (Hr : Qeq (Qminus (Qminus b c) (Qminus a c)) (Qminus b a))
    by ring.
  setoid_rewrite Hr.
  apply (proj1 (Qle_minus_iff a b)). exact H.
Qed.

Lemma clamp01_id : forall (t : Q),
  Qle 0 t -> Qle t 1 -> Qeq (clamp01 t) t.
Proof.
  intros t H0 H1. unfold clamp01.
  destruct (Qle_bool t 0) eqn:E1.
  - apply (proj1 (Qle_bool_iff t 0)) in E1.
    apply Qle_antisym; assumption.
  - destruct (Qle_bool 1 t) eqn:E2.
    + apply (proj1 (Qle_bool_iff 1 t)) in E2.
      apply Qle_antisym; assumption.
    + apply Qeq_refl.
Qed.

(* - loop specification section                                             - *)

(** The search loop exits with an adjacent bracket that still
    contains e. No monotonicity needed: the invariant is maintained
    by the branch conditions alone. *)
Lemma bracket_loop_spec : forall (g : nat -> Q) (e : Q)
    (len lo hi fuel : nat),
  lo < hi -> hi < len ->
  Qle (g lo) e -> Qle e (g hi) ->
  hi < lo + fuel ->
  let '(lo', hi') := bracket_loop g e lo hi fuel in
  hi' = lo' + 1 /\ hi' < len /\ Qle (g lo') e /\ Qle e (g hi').
Proof.
  intros g e len lo hi fuel Hlohi Hhi Hlo Heq Hfuel.
  revert lo hi Hlohi Hhi Hlo Heq Hfuel.
  induction fuel as [|fuel IH]; intros lo hi Hlohi Hhi Hlo Heq Hfuel.
  - lia.
  - cbv [bracket_loop].
    destruct (Nat.ltb_spec (lo + 1) hi) as [Hstep|Hdone].
    + assert (Hdiv : lo + hi = 2 * ((lo + hi) / 2) + (lo + hi) mod 2).
      { apply Nat.div_mod_eq. }
      assert (Hr : (lo + hi) mod 2 < 2).
      { pose proof (Nat.mod_bound_pos (lo + hi) 2
                      (ltac:(lia)) (ltac:(lia))) as Hm. lia. }
      assert (Hqlo : lo < (lo + hi) / 2) by lia.
      assert (Hqhi : (lo + hi) / 2 < hi) by lia.
      destruct (Qle_bool (g ((lo + hi) / 2)) e) eqn:Hb.
      * apply (proj1 (Qle_bool_iff _ _)) in Hb.
        apply IH.
        -- exact Hqhi.
        -- exact Hhi.
        -- exact Hb.
        -- exact Heq.
        -- lia.
      * assert (Heq' : Qlt e (g ((lo + hi) / 2))).
        { apply Qnot_le_lt. intro Hle.
          apply (proj2 (Qle_bool_iff _ _)) in Hle.
          rewrite Hle in Hb. discriminate. }
        apply IH.
        -- exact Hqlo.
        -- lia.
        -- exact Hlo.
        -- apply Qlt_le_weak. exact Heq'.
        -- lia.
    + cbv beta iota zeta.
      assert (Hhieq : hi = lo + 1) by lia.
      subst hi.
      refine (conj _ (conj _ (conj _ _))).
      * reflexivity.
      * lia.
      * exact Hlo.
      * exact Heq.
Qed.

(** Right-tie rule at the loop level: when e == g i, the loop
    converges exactly to (i, i + 1). *)
Lemma bracket_loop_tie : forall (g : nat -> Q) (e : Q)
    (len lo hi fuel i : nat),
  StrictlyIncreasing g len ->
  lo <= i -> i < hi -> hi < len ->
  Qeq e (g i) ->
  Qle (g lo) e -> Qle e (g hi) ->
  hi < lo + fuel ->
  let '(lo', hi') := bracket_loop g e lo hi fuel in
  lo' = i /\ hi' = i + 1.
Proof.
  intros g e len lo hi fuel i Hinc Hloi Hihi Hhi Heqi Hlo Heq Hfuel.
  revert lo hi Hloi Hihi Hhi Hlo Heq Hfuel.
  induction fuel as [|fuel IH]; intros lo hi Hloi Hihi Hhi Hlo Heq Hfuel.
  - lia.
  - cbv [bracket_loop].
    destruct (Nat.ltb_spec (lo + 1) hi) as [Hstep|Hdone].
    + assert (Hdiv : lo + hi = 2 * ((lo + hi) / 2) + (lo + hi) mod 2).
      { apply Nat.div_mod_eq. }
      assert (Hr : (lo + hi) mod 2 < 2).
      { pose proof (Nat.mod_bound_pos (lo + hi) 2
                      (ltac:(lia)) (ltac:(lia))) as Hm. lia. }
      assert (Hqlo : lo < (lo + hi) / 2) by lia.
      assert (Hqhi : (lo + hi) / 2 < hi) by lia.
      destruct (Qle_bool (g ((lo + hi) / 2)) e) eqn:Hb.
      * apply (proj1 (Qle_bool_iff _ _)) in Hb.
        assert (Hqi : (lo + hi) / 2 <= i).
        { destruct (Nat.le_gt_cases ((lo + hi) / 2) i) as [Hle|Hgt].
          - exact Hle.
          - assert (Hlt : Qlt (g i) (g ((lo + hi) / 2))).
            { apply Hinc; lia. }
            assert (Hb' := Hb).
            setoid_rewrite Heqi in Hb'.
            apply (Qlt_not_le _ _ Hlt) in Hb'. contradiction. }
        apply IH.
        -- exact Hqi.
        -- exact Hihi.
        -- exact Hhi.
        -- exact Hb.
        -- exact Heq.
        -- lia.
      * assert (Heq' : Qlt e (g ((lo + hi) / 2))).
        { apply Qnot_le_lt. intro Hle.
          apply (proj2 (Qle_bool_iff _ _)) in Hle.
          rewrite Hle in Hb. discriminate. }
        assert (HIq : i < (lo + hi) / 2).
        { destruct (Nat.le_gt_cases i ((lo + hi) / 2)) as [Hle|Hgt].
          - destruct (Nat.eq_dec i ((lo + hi) / 2)) as [Heqq|Hne].
            + subst i. setoid_rewrite Heqi in Heq'.
              apply Qlt_irrefl in Heq'. contradiction.
            + lia.
          - assert (Hlt : Qlt (g ((lo + hi) / 2)) (g i)).
            { apply Hinc; lia. }
            setoid_rewrite Heqi in Heq'.
            exfalso.
            apply (Qlt_not_le _ _ Hlt).
            apply Qlt_le_weak. exact Heq'. }
        apply IH.
        -- exact Hloi.
        -- exact HIq.
        -- lia.
        -- exact Hlo.
        -- apply Qlt_le_weak. exact Heq'.
        -- lia.
    + cbv beta iota zeta.
      assert (Hlo'eq : lo = i) by lia.
      assert (Hhieq : hi = i + 1) by lia.
      subst lo. subst hi. split; reflexivity.
Qed.

(* - headline theorems section                                              - *)

(** MC-XS-1: bracket correctness on strictly increasing grids. *)
Theorem bracket_correct : forall (g : nat -> Q) (len : nat) (e : Q),
  StrictlyIncreasing g len -> InRange g len e ->
  exists lo hi t, bracket g len e = Some (lo, hi, t) /\
    BracketSpec g len e lo hi t.
Proof.
  intros g len e Hinc Hin.
  unfold InRange in Hin. destruct Hin as [Hlen2 [Hlo0 Heqlast]].
  unfold bracket.
  assert (Hlenlt : Nat.ltb 1 len = true).
  { apply (proj2 (Nat.ltb_lt 1 len)). lia. }
  rewrite Hlenlt.
  assert (Hin1 : Qle_bool (g 0) e = true).
  { apply (proj2 (Qle_bool_iff (g 0) e)). exact Hlo0. }
  assert (Hin2 : Qle_bool e (g (len - 1)) = true).
  { apply (proj2 (Qle_bool_iff e (g (len - 1)))). exact Heqlast. }
  rewrite Hin1, Hin2. cbv [andb].
  destruct (bracket_loop g e 0 (len - 1) len) as [lo hi] eqn:Hloop.
  cbv beta iota zeta.
  assert (Hspec := bracket_loop_spec g e len 0 (len - 1) len
    (ltac:(lia)) (ltac:(lia)) Hlo0 Heqlast (ltac:(lia))).
  rewrite Hloop in Hspec. cbv beta iota zeta in Hspec.
  destruct Hspec as [Hadj [Hhi [Hglo Heghi]]].
  assert (Hlt : Qlt (g lo) (g hi)).
  { apply Hinc; lia. }
  assert (Hspan : Qlt 0 (Qminus (g hi) (g lo))).
  { apply (proj1 (Qlt_minus_iff (g lo) (g hi))). exact Hlt. }
  assert (Hspan0 : Qle_bool (Qminus (g hi) (g lo)) 0 = false).
  { destruct (Qle_bool (Qminus (g hi) (g lo)) 0) eqn:E.
    - apply (proj1 (Qle_bool_iff _ _)) in E.
      apply (Qlt_not_le _ _ Hspan) in E. contradiction.
    - reflexivity. }
  rewrite Hspan0. cbv beta iota zeta.
  set (t0 := Qdiv (Qminus e (g lo)) (Qminus (g hi) (g lo))) in *.
  assert (Ht0lo : Qle 0 t0).
  { unfold t0. apply Qdiv_nonneg.
    - apply (proj1 (Qle_minus_iff (g lo) e)). exact Hglo.
    - exact Hspan. }
  assert (Ht0hi : Qle t0 1).
  { unfold t0. apply Qdiv_le_one.
    - apply Qsub_le_compat_r. exact Heghi.
    - exact Hspan. }
  assert (Hcid : Qeq (clamp01 t0) t0) by (apply clamp01_id; assumption).
  refine (ex_intro _ lo (ex_intro _ hi (ex_intro _ (clamp01 t0) _))).
  split.
  - reflexivity.
  - unfold BracketSpec.
    refine (conj Hadj (conj Hhi (conj Hglo (conj Heghi
      (conj Hcid (conj _ _)))))).
    + setoid_rewrite Hcid. exact Ht0lo.
    + setoid_rewrite Hcid. exact Ht0hi.
Qed.

(** MC-XS-2: bracket determinism by functionality. *)
Theorem bracket_unique : forall (g : nat -> Q) (len : nat) (e : Q)
    (b1 b2 : nat * nat * Q),
  bracket g len e = Some b1 -> bracket g len e = Some b2 -> b1 = b2.
Proof.
  intros g len e b1 b2 H1 H2. congruence.
Qed.

(** MC-XS-2: right-tie rule — at an interior exact grid point the
    implemented search returns the right bracket with t = 0. *)
Theorem bracket_tie_rule : forall (g : nat -> Q) (len i : nat) (e : Q),
  StrictlyIncreasing g len -> InRange g len e ->
  Qeq e (g i) -> 0 < i -> i + 1 < len ->
  bracket g len e = Some (i, i + 1, (0 : Q)).
Proof.
  intros g len i e Hinc Hin Heqi Hi0 Hi1.
  unfold InRange in Hin. destruct Hin as [Hlen2 [Hlo0 Heqlast]].
  unfold bracket.
  assert (Hlenlt : Nat.ltb 1 len = true).
  { apply (proj2 (Nat.ltb_lt 1 len)). lia. }
  rewrite Hlenlt.
  assert (Hin1 : Qle_bool (g 0) e = true).
  { apply (proj2 (Qle_bool_iff (g 0) e)). exact Hlo0. }
  assert (Hin2 : Qle_bool e (g (len - 1)) = true).
  { apply (proj2 (Qle_bool_iff e (g (len - 1)))). exact Heqlast. }
  rewrite Hin1, Hin2. cbv [andb].
  destruct (bracket_loop g e 0 (len - 1) len) as [lo hi] eqn:Hloop.
  cbv beta iota zeta.
  assert (Htie := bracket_loop_tie g e len 0 (len - 1) len i
    Hinc (ltac:(lia)) (ltac:(lia)) (ltac:(lia)) Heqi Hlo0 Heqlast (ltac:(lia))).
  rewrite Hloop in Htie. cbv beta iota zeta in Htie.
  destruct Htie as [Hlo' Hhi'].
  subst lo. subst hi.
  assert (Hspan : Qlt 0 (Qminus (g (i + 1)) (g i))).
  { apply (proj1 (Qlt_minus_iff (g i) (g (i + 1)))).
    apply Hinc; lia. }
  assert (Hspan0 : Qle_bool (Qminus (g (i + 1)) (g i)) 0 = false).
  { destruct (Qle_bool (Qminus (g (i + 1)) (g i)) 0) eqn:E.
    - apply (proj1 (Qle_bool_iff _ _)) in E.
      apply (Qlt_not_le _ _ Hspan) in E. contradiction.
    - reflexivity. }
  rewrite Hspan0. cbv beta iota zeta.
  assert (Ht0 : Qeq (Qdiv (Qminus e (g i)) (Qminus (g (i + 1)) (g i))) 0).
  { assert (Hnum : Qeq (Qminus e (g i)) 0) by
      (setoid_rewrite Heqi; ring).
    unfold Qdiv. setoid_rewrite Hnum. apply Qmult_0_l. }
  assert (Hc : clamp01 (Qdiv (Qminus e (g i))
                            (Qminus (g (i + 1)) (g i))) = (0 : Q)).
  { unfold clamp01.
    destruct (Qle_bool (Qdiv (Qminus e (g i))
                              (Qminus (g (i + 1)) (g i))) 0) eqn:E.
    - reflexivity.
    - assert (Hle : Qle (Qdiv (Qminus e (g i))
                              (Qminus (g (i + 1)) (g i))) 0).
      { apply (proj2 (Qle_lteq _ _)). right. exact Ht0. }
      apply (proj2 (Qle_bool_iff _ _)) in Hle.
      rewrite Hle in E. discriminate. }
  rewrite Hc. reflexivity.
Qed.

(* - witnesses section                                                      - *)

(** Non-vacuity witnesses required by the MVP spec, proved by
    reflection (vm_compute; the locked switch builds Rocq without the
    native compiler, so native_compute falls back to vm_compute).
    Grid [1; 2; 4; 8] as a finite function. *)
Definition gw (n : nat) : Q :=
  match n with
  | 0 => (1 : Q)
  | 1 => (2 : Q)
  | 2 => (4 : Q)
  | 3 => (8 : Q)
  | _ => (0 : Q)
  end.

Example witness_e2 : bracket gw 4 (2 : Q) = Some (1, 2, (0 : Q)).
Proof. vm_compute. reflexivity. Qed.

Example witness_e3 : bracket gw 4 (3 : Q) = Some (1, 2, Qdiv 1 2).
Proof. vm_compute. reflexivity. Qed.

Example witness_e8 : bracket gw 4 (8 : Q) = Some (2, 3, (1 : Q)).
Proof. vm_compute. reflexivity. Qed.

(* - binary64 interpolation error section                                   - *)

From Stdlib Require Import Reals ZArith Lra.
From Flocq Require Import Core.Core Core.Generic_fmt Core.FLT
  IEEE754.BinarySingleNaN.
From Flocq.Prop Require Import Relative Plus_error.
Open Scope R_scope.

Definition binary64 : Type := binary_float 53 1024.
Definition fexp64 : Z -> Z := FLT_exp (-1074) 53.

#[local] Instance xs_prec53_pos : Prec_gt_0 53 := eq_refl.
#[local] Instance xs_prec53_lt_1024 : Prec_lt_emax 53 1024 := eq_refl.
#[local] Instance xs_fexp64_valid : Valid_exp fexp64 :=
  FLT_exp_valid (-1074) 53.

(** IEEE-754 binary64 unit roundoff u = 2^-53 and subnormal floor
    eta = 2^-1075 (round-to-nearest-even, --ftz=false). *)
Definition u64 : R := bpow radix2 (-53).
Definition eta64 : R := bpow radix2 (-1075).
Definition fl64 (x : R) : R := round radix2 fexp64 ZnearestE x.

(** Explicit no-underflow predicate for IEEE-754 binary64 normals. *)
Definition no_underflow64 (x : R) : Prop :=
  x = 0 \/ bpow radix2 (-1022) <= Rabs x.

(** Exact real linear interpolation v0 + t * (v1 - v0). *)
Definition exact_interp (v0 v1 t : R) : R := v0 + t * (v1 - v0).

(** Rounded binary64 linear interpolation fl(v0 + fl(t * fl(v1 - v0)))
    mirroring GridSearch::interpolate in search.rs (--fmad=false). *)
Definition fl_interp (v0 v1 t : R) : R :=
  fl64 (v0 + fl64 (t * fl64 (v1 - v0))).

Definition b64_add (x y : binary64) : binary64 := Bplus mode_NE x y.
Definition b64_sub (x y : binary64) : binary64 := Bminus mode_NE x y.
Definition b64_mul (x y : binary64) : binary64 := Bmult mode_NE x y.

(** Executable IEEE-754 binary64 linear interpolation. *)
Definition b64_interp (v0 v1 t : binary64) : binary64 :=
  b64_add v0 (b64_mul t (b64_sub v1 v0)).

Lemma fl64_error_FLT : forall x : R,
  exists eps eta : R,
    Rabs eps <= u64 /\ Rabs eta <= eta64 /\ eps * eta = 0 /\
    fl64 x = x * (1 + eps) + eta.
Proof.
  intro x.
  destruct (error_N_FLT radix2 (-1074) 53 (eq_refl _)
              (fun n => negb (Z.even n)) x)
    as [eps [eta [Heps [Heta [Horth Heq]]]]].
  exists eps, eta.
  repeat split.
  - eapply Rle_trans; [exact Heps|].
    unfold u64.
    change (bpow radix2 (- (53) + 1)) with (bpow radix2 (1 + -53)).
    rewrite bpow_plus. change (bpow radix2 1) with 2. lra.
  - eapply Rle_trans; [exact Heta|].
    unfold eta64.
    replace (-1075)%Z with (-1 + -1074)%Z by lia.
    rewrite bpow_plus. change (bpow radix2 (-1)) with (/ 2). lra.
  - exact Horth.
  - unfold fl64, fexp64. exact Heq.
Qed.

Lemma fl64_rel_error_no_underflow : forall x : R,
  no_underflow64 x ->
  exists eps : R, Rabs eps <= u64 /\ fl64 x = x * (1 + eps).
Proof.
  intros x [Hz | Hnorm].
  - subst x. exists 0. split.
    + rewrite Rabs_R0. apply bpow_ge_0.
    + unfold fl64. rewrite round_0; [ring | apply valid_rnd_N].
  - pose proof (relative_error_N_FLT_ex radix2 (-1074) 53 (eq_refl _)
                  (fun n => negb (Z.even n)) x) as Hrel.
    assert (Hn : bpow radix2 (-1074 + 53 - 1) <= Rabs x).
    { replace (-1074 + 53 - 1)%Z with (-1022)%Z by lia. exact Hnorm. }
    destruct (Hrel Hn) as [eps [Heps Heq]].
    exists eps. split.
    + eapply Rle_trans; [exact Heps|].
      unfold u64.
      change (bpow radix2 (- (53) + 1)) with (bpow radix2 (1 + -53)).
      rewrite bpow_plus. change (bpow radix2 1) with 2. lra.
    + unfold fl64, fexp64. exact Heq.
Qed.

Lemma fl64_plus_exact_subnormal : forall x y : R,
  generic_format radix2 fexp64 x ->
  generic_format radix2 fexp64 y ->
  exists eps : R, Rabs eps <= u64 /\ fl64 (x + y) = (x + y) * (1 + eps).
Proof.
  intros x y Hx Hy.
  destruct (Rle_or_lt (bpow radix2 (-1022)) (Rabs (x + y)))
    as [Hnorm | Hsub].
  - apply fl64_rel_error_no_underflow. right. exact Hnorm.
  - exists 0. split.
    + rewrite Rabs_R0. apply bpow_ge_0.
    + assert (Hflt : generic_format radix2 fexp64 (x + y)).
      { unfold fexp64. apply FLT_format_plus_small; try assumption.
        - exact xs_prec53_pos.
        - apply Rlt_le. eapply Rlt_le_trans; [exact Hsub|].
          apply bpow_le. lia. }
      unfold fl64.
      rewrite (round_generic radix2 fexp64 ZnearestE _ Hflt).
      ring.
Qed.

Lemma fl64_minus_exact_subnormal : forall x y : R,
  generic_format radix2 fexp64 x ->
  generic_format radix2 fexp64 y ->
  exists eps : R, Rabs eps <= u64 /\ fl64 (x - y) = (x - y) * (1 + eps).
Proof.
  intros x y Hx Hy.
  unfold Rminus.
  apply fl64_plus_exact_subnormal.
  - exact Hx.
  - apply generic_format_opp. exact Hy.
Qed.

Lemma b64_add_val : forall x y : binary64,
  is_finite x = true -> is_finite y = true ->
  is_finite (b64_add x y) = true ->
  B2R (b64_add x y) = fl64 (B2R x + B2R y).
Proof.
  intros x y Hfx Hfy Hfs.
  pose proof (Bplus_correct 53 1024 xs_prec53_pos xs_prec53_lt_1024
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
  exact (proj1 Hp).
Qed.

Lemma b64_sub_val : forall x y : binary64,
  is_finite x = true -> is_finite y = true ->
  is_finite (b64_sub x y) = true ->
  B2R (b64_sub x y) = fl64 (B2R x - B2R y).
Proof.
  intros x y Hfx Hfy Hfs.
  pose proof (Bminus_correct 53 1024 xs_prec53_pos xs_prec53_lt_1024
                mode_NE x y Hfx Hfy) as Hp.
  change (Bminus mode_NE x y) with (b64_sub x y) in Hp.
  change (SpecFloat.fexp 53 1024) with fexp64 in Hp.
  change (round_mode mode_NE) with ZnearestE in Hp.
  fold (fl64 (B2R x - B2R y)) in Hp.
  assert (Hlt : Rabs (fl64 (B2R x - B2R y)) < bpow radix2 1024).
  { destruct (Rlt_le_dec (Rabs (fl64 (B2R x - B2R y)))
                         (bpow radix2 1024)) as [H|H]; [exact H|].
    rewrite (Rlt_bool_false _ _ H) in Hp.
    destruct Hp as [Hsf _].
    destruct (b64_sub x y); simpl in Hsf, Hfs; discriminate. }
  rewrite (Rlt_bool_true _ _ Hlt) in Hp.
  exact (proj1 Hp).
Qed.

Lemma b64_mul_val : forall x y : binary64,
  is_finite (b64_mul x y) = true ->
  B2R (b64_mul x y) = fl64 (B2R x * B2R y).
Proof.
  intros x y Hfm.
  pose proof (Bmult_correct 53 1024 xs_prec53_pos xs_prec53_lt_1024
                mode_NE x y) as Hp.
  change (Bmult mode_NE x y) with (b64_mul x y) in Hp.
  change (SpecFloat.fexp 53 1024) with fexp64 in Hp.
  change (round_mode mode_NE) with ZnearestE in Hp.
  fold (fl64 (B2R x * B2R y)) in Hp.
  assert (Hlt : Rabs (fl64 (B2R x * B2R y)) < bpow radix2 1024).
  { destruct (Rlt_le_dec (Rabs (fl64 (B2R x * B2R y)))
                         (bpow radix2 1024)) as [H|H]; [exact H|].
    rewrite (Rlt_bool_false _ _ H) in Hp.
    destruct (b64_mul x y); simpl in Hp, Hfm; discriminate. }
  rewrite (Rlt_bool_true _ _ Hlt) in Hp.
  exact (proj1 Hp).
Qed.

Lemma prod3_rel_bound : forall e1 e2 e3 u : R,
  0 <= u -> Rabs e1 <= u -> Rabs e2 <= u -> Rabs e3 <= u ->
  Rabs ((1 + e1) * (1 + e2) * (1 + e3) - 1) <= (1 + u) ^ 3 - 1.
Proof.
  intros e1 e2 e3 u Hu H1 H2 H3.
  replace ((1 + e1) * (1 + e2) * (1 + e3) - 1)
    with (e1 + e2 + e3 + e1 * e2 + e1 * e3 + e2 * e3 + e1 * e2 * e3)
    by ring.
  replace ((1 + u) ^ 3 - 1)
    with (u + u + u + u * u + u * u + u * u + u * u * u) by ring.
  assert (H12 : Rabs (e1 * e2) <= u * u).
  { rewrite Rabs_mult. apply Rmult_le_compat; try apply Rabs_pos;
    assumption. }
  assert (H13 : Rabs (e1 * e3) <= u * u).
  { rewrite Rabs_mult. apply Rmult_le_compat; try apply Rabs_pos;
    assumption. }
  assert (H23 : Rabs (e2 * e3) <= u * u).
  { rewrite Rabs_mult. apply Rmult_le_compat; try apply Rabs_pos;
    assumption. }
  assert (H123 : Rabs (e1 * e2 * e3) <= u * u * u).
  { rewrite Rabs_mult. apply Rmult_le_compat; try apply Rabs_pos;
    assumption. }
  eapply Rle_trans; [apply Rabs_triang|].
  eapply Rle_trans; [apply Rplus_le_compat_r; apply Rabs_triang|].
  eapply Rle_trans;
    [apply Rplus_le_compat_r; apply Rplus_le_compat_r;
     apply Rabs_triang|].
  eapply Rle_trans;
    [apply Rplus_le_compat_r; apply Rplus_le_compat_r;
     apply Rplus_le_compat_r; apply Rabs_triang|].
  eapply Rle_trans;
    [apply Rplus_le_compat_r; apply Rplus_le_compat_r;
     apply Rplus_le_compat_r; apply Rplus_le_compat_r;
     apply Rabs_triang|].
  eapply Rle_trans;
    [apply Rplus_le_compat_r; apply Rplus_le_compat_r;
     apply Rplus_le_compat_r; apply Rplus_le_compat_r;
     apply Rplus_le_compat_r; apply Rabs_triang|].
  lra.
Qed.

Lemma u64_le_eighth : u64 <= / 8.
Proof.
  unfold u64.
  eapply Rle_trans; [apply bpow_le with (e2 := (-3)%Z); lia|].
  change (bpow radix2 (-3)) with (/ 8).
  lra.
Qed.

Lemma interp_coeff_le_8u :
  u64 + 2 * ((1 + u64) ^ 3 - 1) <= 8 * u64.
Proof.
  pose proof (bpow_ge_0 radix2 (-53)) as Hu0.
  fold u64 in Hu0.
  pose proof u64_le_eighth as Hu8.
  replace (u64 + 2 * ((1 + u64) ^ 3 - 1))
    with (7 * u64 + (6 * u64 + 2 * u64 * u64) * u64) by ring.
  assert (Hrem : 6 * u64 + 2 * u64 * u64 <= 1) by nra.
  nra.
Qed.

(** Flocq FLT rounding bound on real linear interpolation
    fl(v0 + fl(t * fl(v1 - v0))) using error_N_FLT directly
    (accounts explicitly for subnormal floor eta64 = 2^-1075). *)
Theorem interp_error_bound_flt : forall v0 v1 t : R,
  0 <= t <= 1 ->
  Rabs (fl_interp v0 v1 t - exact_interp v0 v1 t) <=
    u64 * Rabs v0
    + ((1 + u64) ^ 3 - 1) * (t * Rabs (v1 - v0))
    + ((1 + u64) ^ 2 + (1 + u64) + 1) * eta64.
Proof.
  intros v0 v1 t [Ht0 Ht1].
  unfold fl_interp, exact_interp.
  destruct (fl64_error_FLT (v1 - v0))
    as [e1 [n1 [He1 [Hn1 [_ Hd]]]]].
  destruct (fl64_error_FLT (t * fl64 (v1 - v0)))
    as [e2 [n2 [He2 [Hn2 [_ Hp]]]]].
  destruct (fl64_error_FLT (v0 + fl64 (t * fl64 (v1 - v0))))
    as [e3 [n3 [He3 [Hn3 [_ Hr]]]]].
  rewrite Hr, Hp, Hd.
  replace ((v0 + (t * ((v1 - v0) * (1 + e1) + n1) * (1 + e2) + n2))
             * (1 + e3) + n3 - (v0 + t * (v1 - v0)))
    with (v0 * e3
          + t * (v1 - v0) * ((1 + e1) * (1 + e2) * (1 + e3) - 1)
          + t * n1 * (1 + e2) * (1 + e3)
          + n2 * (1 + e3)
          + n3) by ring.
  assert (Hu : 0 <= u64) by apply bpow_ge_0.
  assert (Heta : 0 <= eta64) by apply bpow_ge_0.
  assert (H1e2 : Rabs (1 + e2) <= 1 + u64).
  { eapply Rle_trans; [apply Rabs_triang|].
    rewrite Rabs_R1. lra. }
  assert (H1e3 : Rabs (1 + e3) <= 1 + u64).
  { eapply Rle_trans; [apply Rabs_triang|].
    rewrite Rabs_R1. lra. }
  assert (Hterm1 : Rabs (v0 * e3) <= u64 * Rabs v0).
  { rewrite Rabs_mult, Rmult_comm.
    apply Rmult_le_compat_r; [apply Rabs_pos | exact He3]. }
  assert (Hterm2 :
    Rabs (t * (v1 - v0) * ((1 + e1) * (1 + e2) * (1 + e3) - 1)) <=
      ((1 + u64) ^ 3 - 1) * (t * Rabs (v1 - v0))).
  { rewrite !Rabs_mult, (Rabs_right t) by lra.
    rewrite Rmult_comm.
    apply Rmult_le_compat_r.
    - apply Rmult_le_pos; [exact Ht0 | apply Rabs_pos].
    - apply prod3_rel_bound; assumption. }
  assert (Hterm3 :
    Rabs (t * n1 * (1 + e2) * (1 + e3)) <= (1 + u64) ^ 2 * eta64).
  { rewrite !Rabs_mult, (Rabs_right t) by lra.
    replace ((1 + u64) ^ 2 * eta64)
      with (1 * eta64 * (1 + u64) * (1 + u64)) by ring.
    apply Rmult_le_compat; [| apply Rabs_pos | | exact H1e3].
    - apply Rmult_le_pos; [apply Rmult_le_pos; [exact Ht0 | apply Rabs_pos]
                         | apply Rabs_pos].
    - apply Rmult_le_compat; [| apply Rabs_pos | | exact H1e2].
      + apply Rmult_le_pos; [exact Ht0 | apply Rabs_pos].
      + apply Rmult_le_compat; try apply Rabs_pos; lra. }
  assert (Hterm4 : Rabs (n2 * (1 + e3)) <= (1 + u64) * eta64).
  { rewrite Rabs_mult, Rmult_comm.
    apply Rmult_le_compat; try apply Rabs_pos; assumption. }
  eapply Rle_trans; [apply Rabs_triang|].
  eapply Rle_trans; [apply Rplus_le_compat_r; apply Rabs_triang|].
  eapply Rle_trans;
    [apply Rplus_le_compat_r; apply Rplus_le_compat_r;
     apply Rabs_triang|].
  eapply Rle_trans;
    [apply Rplus_le_compat_r; apply Rplus_le_compat_r;
     apply Rplus_le_compat_r; apply Rabs_triang|].
  lra.
Qed.

(** Pure relative error bound on real linear interpolation under
    explicit no-underflow hypotheses on all three operations. *)
Theorem interp_error_bound_no_underflow : forall v0 v1 t : R,
  0 <= t <= 1 ->
  no_underflow64 (v1 - v0) ->
  no_underflow64 (t * fl64 (v1 - v0)) ->
  no_underflow64 (v0 + fl64 (t * fl64 (v1 - v0))) ->
  Rabs (fl_interp v0 v1 t - exact_interp v0 v1 t) <=
    u64 * Rabs v0 + ((1 + u64) ^ 3 - 1) * (t * Rabs (v1 - v0)).
Proof.
  intros v0 v1 t [Ht0 Ht1] Hnu1 Hnu2 Hnu3.
  unfold fl_interp, exact_interp.
  destruct (fl64_rel_error_no_underflow _ Hnu1) as [e1 [He1 Hd]].
  destruct (fl64_rel_error_no_underflow _ Hnu2) as [e2 [He2 Hp]].
  destruct (fl64_rel_error_no_underflow _ Hnu3) as [e3 [He3 Hr]].
  rewrite Hr, Hp, Hd.
  replace ((v0 + t * ((v1 - v0) * (1 + e1)) * (1 + e2)) * (1 + e3)
             - (v0 + t * (v1 - v0)))
    with (v0 * e3
          + t * (v1 - v0) * ((1 + e1) * (1 + e2) * (1 + e3) - 1))
    by ring.
  assert (Hu : 0 <= u64) by apply bpow_ge_0.
  eapply Rle_trans; [apply Rabs_triang|].
  apply Rplus_le_compat.
  - rewrite Rabs_mult, Rmult_comm.
    apply Rmult_le_compat_r; [apply Rabs_pos | exact He3].
  - rewrite !Rabs_mult, (Rabs_right t) by lra.
    rewrite Rmult_comm.
    apply Rmult_le_compat_r.
    + apply Rmult_le_pos; [exact Ht0 | apply Rabs_pos].
    + apply prod3_rel_bound; assumption.
Qed.

(** MC-XS-3: IEEE-754 binary64 linear interpolation rounding error
    bound under explicit finite-input, no-overflow, unit-fraction,
    and magnitude-boundedness hypotheses (round-to-nearest-even,
    --fmad=false, --ftz=false). Addition and subtraction of binary64
    operands are subnormal-exact, so only the product can incur eta64. *)
Theorem interp_error_bound : forall (v0 v1 t : binary64) (M : R),
  is_finite v0 = true ->
  is_finite v1 = true ->
  is_finite t = true ->
  is_finite (b64_sub v1 v0) = true ->
  is_finite (b64_mul t (b64_sub v1 v0)) = true ->
  is_finite (b64_interp v0 v1 t) = true ->
  0 <= B2R t <= 1 ->
  Rabs (B2R v0) <= M ->
  Rabs (B2R v1) <= M ->
  Rabs (B2R (b64_interp v0 v1 t)
        - exact_interp (B2R v0) (B2R v1) (B2R t)) <=
    u64 * Rabs (B2R v0)
    + ((1 + u64) ^ 3 - 1) * (B2R t * Rabs (B2R v1 - B2R v0))
    + (1 + u64) * eta64 /\
  Rabs (B2R (b64_interp v0 v1 t)
        - exact_interp (B2R v0) (B2R v1) (B2R t)) <=
    8 * u64 * M + 2 * eta64.
Proof.
  intros v0 v1 t M Hfv0 Hfv1 Hft Hfd Hfp Hfr [Ht0 Ht1] HM0 HM1.
  set (d := b64_sub v1 v0) in *.
  set (p := b64_mul t d) in *.
  assert (Hrd : B2R d = fl64 (B2R v1 - B2R v0))
    by (apply b64_sub_val; assumption).
  assert (Hrp : B2R p = fl64 (B2R t * B2R d))
    by (apply b64_mul_val; assumption).
  assert (Hrr : B2R (b64_interp v0 v1 t) = fl64 (B2R v0 + B2R p))
    by (unfold b64_interp; apply b64_add_val; assumption).
  destruct (fl64_minus_exact_subnormal (B2R v1) (B2R v0)
              (generic_format_B2R _ _ v1) (generic_format_B2R _ _ v0))
    as [e1 [He1 Heq1]].
  destruct (fl64_error_FLT (B2R t * B2R d))
    as [e2 [n2 [He2 [Hn2 [_ Heq2]]]]].
  destruct (fl64_plus_exact_subnormal (B2R v0) (B2R p)
              (generic_format_B2R _ _ v0) (generic_format_B2R _ _ p))
    as [e3 [He3 Heq3]].
  assert (Hsharp :
    Rabs (B2R (b64_interp v0 v1 t)
          - exact_interp (B2R v0) (B2R v1) (B2R t)) <=
      u64 * Rabs (B2R v0)
      + ((1 + u64) ^ 3 - 1) * (B2R t * Rabs (B2R v1 - B2R v0))
      + (1 + u64) * eta64).
  { unfold exact_interp.
    rewrite Hrr, Heq3, Hrp, Heq2, Hrd, Heq1.
    replace ((B2R v0
              + (B2R t * ((B2R v1 - B2R v0) * (1 + e1)) * (1 + e2) + n2))
               * (1 + e3)
             - (B2R v0 + B2R t * (B2R v1 - B2R v0)))
      with (B2R v0 * e3
            + B2R t * (B2R v1 - B2R v0)
              * ((1 + e1) * (1 + e2) * (1 + e3) - 1)
            + n2 * (1 + e3)) by ring.
    assert (Hu : 0 <= u64) by apply bpow_ge_0.
    assert (H1e3 : Rabs (1 + e3) <= 1 + u64).
    { eapply Rle_trans; [apply Rabs_triang|].
      rewrite Rabs_R1. lra. }
    eapply Rle_trans; [apply Rabs_triang|].
    eapply Rle_trans; [apply Rplus_le_compat_r; apply Rabs_triang|].
    apply Rplus_le_compat.
    - apply Rplus_le_compat.
      + rewrite Rabs_mult, Rmult_comm.
        apply Rmult_le_compat_r; [apply Rabs_pos | exact He3].
      + rewrite !Rabs_mult, (Rabs_right (B2R t)) by lra.
        rewrite Rmult_comm.
        apply Rmult_le_compat_r.
        * apply Rmult_le_pos; [exact Ht0 | apply Rabs_pos].
        * apply prod3_rel_bound; assumption.
    - rewrite Rabs_mult, Rmult_comm.
      apply Rmult_le_compat; try apply Rabs_pos; assumption. }
  split; [exact Hsharp|].
  eapply Rle_trans; [exact Hsharp|].
  assert (Hu : 0 <= u64) by apply bpow_ge_0.
  assert (Heta : 0 <= eta64) by apply bpow_ge_0.
  assert (HM : 0 <= M) by (pose proof (Rabs_pos (B2R v0)); lra).
  assert (Hdiff : Rabs (B2R v1 - B2R v0) <= 2 * M).
  { unfold Rminus. eapply Rle_trans; [apply Rabs_triang|].
    rewrite Rabs_Ropp. lra. }
  assert (Htdiff : B2R t * Rabs (B2R v1 - B2R v0) <= 2 * M).
  { eapply Rle_trans.
    - apply Rmult_le_compat_r; [apply Rabs_pos | exact Ht1].
    - rewrite Rmult_1_l. exact Hdiff. }
  assert (Hg3 : 0 <= (1 + u64) ^ 3 - 1) by nra.
  pose proof interp_coeff_le_8u as H8.
  pose proof u64_le_eighth as Hu8.
  nra.
Qed.

(** Corollary: when the intermediate product does not underflow, the
    subnormal floor eta64 vanishes completely. *)
Theorem interp_error_bound_normal : forall (v0 v1 t : binary64) (M : R),
  is_finite v0 = true ->
  is_finite v1 = true ->
  is_finite t = true ->
  is_finite (b64_sub v1 v0) = true ->
  is_finite (b64_mul t (b64_sub v1 v0)) = true ->
  is_finite (b64_interp v0 v1 t) = true ->
  0 <= B2R t <= 1 ->
  no_underflow64 (B2R t * B2R (b64_sub v1 v0)) ->
  Rabs (B2R v0) <= M ->
  Rabs (B2R v1) <= M ->
  Rabs (B2R (b64_interp v0 v1 t)
        - exact_interp (B2R v0) (B2R v1) (B2R t)) <=
    u64 * Rabs (B2R v0)
    + ((1 + u64) ^ 3 - 1) * (B2R t * Rabs (B2R v1 - B2R v0)) /\
  Rabs (B2R (b64_interp v0 v1 t)
        - exact_interp (B2R v0) (B2R v1) (B2R t)) <=
    8 * u64 * M.
Proof.
  intros v0 v1 t M Hfv0 Hfv1 Hft Hfd Hfp Hfr [Ht0 Ht1] Hnu HM0 HM1.
  set (d := b64_sub v1 v0) in *.
  set (p := b64_mul t d) in *.
  assert (Hrd : B2R d = fl64 (B2R v1 - B2R v0))
    by (apply b64_sub_val; assumption).
  assert (Hrp : B2R p = fl64 (B2R t * B2R d))
    by (apply b64_mul_val; assumption).
  assert (Hrr : B2R (b64_interp v0 v1 t) = fl64 (B2R v0 + B2R p))
    by (unfold b64_interp; apply b64_add_val; assumption).
  destruct (fl64_minus_exact_subnormal (B2R v1) (B2R v0)
              (generic_format_B2R _ _ v1) (generic_format_B2R _ _ v0))
    as [e1 [He1 Heq1]].
  destruct (fl64_rel_error_no_underflow (B2R t * B2R d) Hnu)
    as [e2 [He2 Heq2]].
  destruct (fl64_plus_exact_subnormal (B2R v0) (B2R p)
              (generic_format_B2R _ _ v0) (generic_format_B2R _ _ p))
    as [e3 [He3 Heq3]].
  assert (Hsharp :
    Rabs (B2R (b64_interp v0 v1 t)
          - exact_interp (B2R v0) (B2R v1) (B2R t)) <=
      u64 * Rabs (B2R v0)
      + ((1 + u64) ^ 3 - 1) * (B2R t * Rabs (B2R v1 - B2R v0))).
  { unfold exact_interp.
    rewrite Hrr, Heq3, Hrp, Heq2, Hrd, Heq1.
    replace ((B2R v0
              + B2R t * ((B2R v1 - B2R v0) * (1 + e1)) * (1 + e2))
               * (1 + e3)
             - (B2R v0 + B2R t * (B2R v1 - B2R v0)))
      with (B2R v0 * e3
            + B2R t * (B2R v1 - B2R v0)
              * ((1 + e1) * (1 + e2) * (1 + e3) - 1)) by ring.
    assert (Hu : 0 <= u64) by apply bpow_ge_0.
    eapply Rle_trans; [apply Rabs_triang|].
    apply Rplus_le_compat.
    - rewrite Rabs_mult, Rmult_comm.
      apply Rmult_le_compat_r; [apply Rabs_pos | exact He3].
    - rewrite !Rabs_mult, (Rabs_right (B2R t)) by lra.
      rewrite Rmult_comm.
      apply Rmult_le_compat_r.
      + apply Rmult_le_pos; [exact Ht0 | apply Rabs_pos].
      + apply prod3_rel_bound; assumption. }
  split; [exact Hsharp|].
  eapply Rle_trans; [exact Hsharp|].
  assert (Hu : 0 <= u64) by apply bpow_ge_0.
  assert (HM : 0 <= M) by (pose proof (Rabs_pos (B2R v0)); lra).
  assert (Hdiff : Rabs (B2R v1 - B2R v0) <= 2 * M).
  { unfold Rminus. eapply Rle_trans; [apply Rabs_triang|].
    rewrite Rabs_Ropp. lra. }
  assert (Htdiff : B2R t * Rabs (B2R v1 - B2R v0) <= 2 * M).
  { eapply Rle_trans.
    - apply Rmult_le_compat_r; [apply Rabs_pos | exact Ht1].
    - rewrite Rmult_1_l. exact Hdiff. }
  assert (Hg3 : 0 <= (1 + u64) ^ 3 - 1) by nra.
  pose proof interp_coeff_le_8u as H8.
  nra.
Qed.

(* - binary64 interpolation witnesses section                               - *)

(** Concrete binary64 witness matching search.rs test
    interpolate_linear_midpoint: grid [1; 2; 4], values [10; 20; 40],
    e = 3 -> t = 0.5, v0 = 20, v1 = 40, interpolated result = 30. *)
Definition b64_half : binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-53) eq_refl.
Definition b64_20 : binary64 :=
  @B754_finite 53 1024 false 5629499534213120 (-48) eq_refl.
Definition b64_30 : binary64 :=
  @B754_finite 53 1024 false 8444249301319680 (-48) eq_refl.
Definition b64_40 : binary64 :=
  @B754_finite 53 1024 false 5629499534213120 (-47) eq_refl.

(** Computational IEEE-754 reflection witness:
    b64_interp 20.0 40.0 0.5 has exact bit representation 30.0. *)
Example witness_b64_interp_midpoint :
  B2SF (b64_interp b64_20 b64_40 b64_half) = B2SF b64_30.
Proof.
  reflexivity.
Qed.

Lemma b64_half_B2R : B2R b64_half = / 2.
Proof.
  unfold b64_half, B2R, F2R. simpl (Defs.Fnum _). simpl (Defs.Fexp _).
  replace (4503599627370496)%Z with (radix2 ^ 52)%Z
    by (vm_compute; reflexivity).
  rewrite (IZR_Zpower radix2 52) by lia.
  rewrite <- bpow_plus.
  replace (52 + -53)%Z with (-1)%Z by lia.
  reflexivity.
Qed.

Lemma b64_20_B2R : B2R b64_20 = 20.
Proof.
  unfold b64_20, B2R, F2R. simpl (Defs.Fnum _). simpl (Defs.Fexp _).
  replace (5629499534213120)%Z with (5 * radix2 ^ 50)%Z
    by (vm_compute; reflexivity).
  rewrite mult_IZR, (IZR_Zpower radix2 50) by lia.
  rewrite Rmult_assoc, <- bpow_plus.
  replace (50 + -48)%Z with 2%Z by lia.
  change (bpow radix2 2) with 4. lra.
Qed.

Lemma b64_40_B2R : B2R b64_40 = 40.
Proof.
  unfold b64_40, B2R, F2R. simpl (Defs.Fnum _). simpl (Defs.Fexp _).
  replace (5629499534213120)%Z with (5 * radix2 ^ 50)%Z
    by (vm_compute; reflexivity).
  rewrite mult_IZR, (IZR_Zpower radix2 50) by lia.
  rewrite Rmult_assoc, <- bpow_plus.
  replace (50 + -47)%Z with 3%Z by lia.
  change (bpow radix2 3) with 8. lra.
Qed.

(** Non-vacuity witness: instantiates MC-XS-3 interp_error_bound on
    concrete binary64 values (v0 = 20, v1 = 40, t = 0.5, M = 40). *)
Example witness_interp_error_bound_nonvac :
  Rabs (B2R (b64_interp b64_20 b64_40 b64_half)
        - exact_interp (B2R b64_20) (B2R b64_40) (B2R b64_half)) <=
    8 * u64 * 40 + 2 * eta64.
Proof.
  refine (proj2 (interp_error_bound b64_20 b64_40 b64_half 40
                   eq_refl eq_refl eq_refl
                   eq_refl eq_refl eq_refl _ _ _)).
  - rewrite b64_half_B2R. lra.
  - rewrite b64_20_B2R, Rabs_right; lra.
  - rewrite b64_40_B2R, Rabs_right; lra.
Qed.
