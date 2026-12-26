(* SPDX-License-Identifier: MIT *)
(* - prng proofs section                                                    - *)
(* AtomeMc -- Layer 1 proofs: counter-based PRNG exactness & period.
 *
 * Status: BRIDGE-MAP rows MC-PRNG-1..4 are proved below (MC-PRNG-1,
 * MC-PRNG-3, MC-PRNG-4 landed 2026-12-25; MC-PRNG-2 full period 2^64
 * proved below). Zero unproved statements; every theorem closes with
 * Qed and zero axioms.
 * Rust artifact: crates/atome-mc-kernel/src/rng.rs (C19).
 *
 * Model: 64-bit words as Z, with every bijectivity and period
 * statement restricted to [0, 2^64), the faithful rendering of
 * Z/2^64Z. mix64 is decomposed into named steps; Rust wrapping_mul is
 * commutative, so the model writes the constant multiplier on the
 * left to match the odd_mul_inj lemma shape.
 *
 * Boundaries: no entropy-quality claim; checked allocation overflow
 * and bounded exhaustion are Layer 2 obligations; no theorem claims
 * disjointness across seeds or allocator layouts.
 *)

From Stdlib Require Import ZArith Lia Bool List.
From Stdlib Require Import ZArith.Znumtheory.
Open Scope Z_scope.

(* - definitions section                                                    - *)

Definition M64 : Z := 2^64.
Definition GOLDEN : Z := 0x9E3779B97F4A7C15.
Definition MIX_1 : Z := 0xBF58476D1CE4E5B9.
Definition MIX_2 : Z := 0x94D049BB133111EB.

Definition xs30 (z : Z) : Z := Z.lxor z (Z.shiftr z 30).
Definition xs27 (z : Z) : Z := Z.lxor z (Z.shiftr z 27).
Definition xs31 (z : Z) : Z := Z.lxor z (Z.shiftr z 31).
Definition mul1 (z : Z) : Z := (MIX_1 * z) mod M64.
Definition mul2 (z : Z) : Z := (MIX_2 * z) mod M64.

Definition mix64 (z : Z) : Z := xs31 (mul2 (xs27 (mul1 (xs30 z)))).

Definition step_state (s : Z) : Z := (s + GOLDEN) mod M64.

Definition iter_step (s k : Z) : Z := Z.iter k step_state s.

Definition splitmix64_step (s : Z) : Z := mix64 (step_state s).

Definition campaign_word (seed n : Z) : Z :=
  mix64 ((seed + (n + 1) * GOLDEN) mod M64).

Record stream_range := {
  sr_ordinal : Z;
  sr_base : Z;
  sr_stride : Z
}.

Definition owned (r : stream_range) (i : Z) : Prop :=
  sr_base r <= i < sr_base r + sr_stride r.

Definition ranges_disjoint (r1 r2 : stream_range) : Prop :=
  forall i : Z, ~ (owned r1 i /\ owned r2 i).

Definition same_layout (r1 r2 : stream_range) : Prop :=
  sr_stride r1 = sr_stride r2.

Definition stream_word (r : stream_range) (seed k : Z) : Z :=
  campaign_word seed (sr_base r + k).

(* - bit lemmas section                                                     - *)

Lemma testbit_ge_bound : forall (a n i : Z),
  0 <= a < 2^n -> 0 <= n -> n <= i -> Z.testbit a i = false.
Proof.
  intros a n i Ha Hn Hi.
  pose proof (Z.mod_small a (2^n) Ha) as Hsmall.
  rewrite <- Hsmall.
  rewrite Z.testbit_mod_pow2 by exact Hn.
  destruct (Z.ltb_spec i n) as [Hlt|Hge].
  - lia.
  - reflexivity.
Qed.

Lemma lxor_in_range : forall (a b n : Z),
  0 <= a < 2^n -> 0 <= b < 2^n -> 0 <= n ->
  0 <= Z.lxor a b < 2^n.
Proof.
  intros a b n Ha Hb Hn.
  pose proof (Z.mod_pos_bound (Z.lxor a b) (2^n) (ltac:(lia))) as Hmod.
  assert (Heq : Z.lxor a b = (Z.lxor a b) mod (2^n)).
  { apply Z.bits_inj'. intros i Hi.
    rewrite Z.testbit_mod_pow2 by exact Hn.
    rewrite Z.lxor_spec.
    destruct (Z.ltb_spec i n) as [Hlt|Hge].
    - reflexivity.
    - rewrite (testbit_ge_bound a n i Ha Hn Hge).
      rewrite (testbit_ge_bound b n i Hb Hn Hge).
      reflexivity. }
  rewrite Heq. exact Hmod.
Qed.

Lemma shiftr_in_range : forall (a k n : Z),
  0 <= a < 2^n -> 0 <= k -> 0 <= n ->
  0 <= Z.shiftr a k < 2^n.
Proof.
  intros a k n Ha Hk Hn.
  pose proof (Z.mod_pos_bound (Z.shiftr a k) (2^n) (ltac:(lia))) as Hmod.
  assert (Heq : Z.shiftr a k = (Z.shiftr a k) mod (2^n)).
  { apply Z.bits_inj'. intros i Hi.
    rewrite Z.testbit_mod_pow2 by exact Hn.
    rewrite (Z.shiftr_spec a k i Hi).
    destruct (Z.ltb_spec i n) as [Hlt|Hge].
    - reflexivity.
    - rewrite (testbit_ge_bound a n (i + k) Ha Hn (ltac:(lia))).
      reflexivity. }
  rewrite Heq. exact Hmod.
Qed.

Lemma modm_in_range : forall (z : Z), 0 <= z mod M64 < M64.
Proof.
  intros z. unfold M64. apply Z.mod_pos_bound. lia.
Qed.

Lemma xorshift_in_range : forall (z k : Z),
  0 <= z < M64 -> 0 <= k -> 0 <= Z.lxor z (Z.shiftr z k) < M64.
Proof.
  intros z k Hz Hk. unfold M64 in *.
  apply lxor_in_range.
  - exact Hz.
  - apply shiftr_in_range; lia.
  - lia.
Qed.

Lemma nat_z_mul_nonneg : forall (j : nat) (k : Z),
  0 <= k -> 0 <= Z.of_nat j * k.
Proof.
  intros j k Hk. apply Z.mul_nonneg_nonneg; lia.
Qed.

(* - xorshift injectivity section                                           - *)

(** Core lemma: x ^ (x >> k) is injective on [0, 2^64) for k > 0.
    Proof: from the equality, d = x ^ y satisfies d = d >> k bit-wise,
    so every bit of d equals a bit at index >= 64, which is false. *)
Lemma xorshift_inj : forall (x y k : Z),
  0 <= x < M64 -> 0 <= y < M64 -> 0 < k ->
  Z.lxor x (Z.shiftr x k) = Z.lxor y (Z.shiftr y k) -> x = y.
Proof.
  intros x y k Hx Hy Hk Heq. unfold M64 in *.
  assert (Hd_range : 0 <= Z.lxor x y < 2^64).
  { apply lxor_in_range with (n := 64); lia. }
  assert (Hbit : forall n : Z, 0 <= n ->
    Z.testbit (Z.lxor x y) n = Z.testbit (Z.lxor x y) (n + k)).
  { intros n Hn.
    assert (Heqbit : Z.testbit (Z.lxor x (Z.shiftr x k)) n =
                     Z.testbit (Z.lxor y (Z.shiftr y k)) n).
    { rewrite Heq. reflexivity. }
    rewrite !Z.lxor_spec in Heqbit.
    rewrite (Z.shiftr_spec x k n Hn) in Heqbit.
    rewrite (Z.shiftr_spec y k n Hn) in Heqbit.
    rewrite !Z.lxor_spec.
    destruct (Z.testbit x n); destruct (Z.testbit y n);
    destruct (Z.testbit x (n + k)); destruct (Z.testbit y (n + k));
    simpl in Heqbit |- *; congruence. }
  assert (Hiter : forall (j : nat) (n : Z), 0 <= n ->
    Z.testbit (Z.lxor x y) n =
    Z.testbit (Z.lxor x y) (n + Z.of_nat j * k)).
  { intros j. induction j as [|j IH]; intros n Hn.
    - replace (n + Z.of_nat 0 * k) with n by (simpl; ring).
      reflexivity.
    - assert (Hs : Z.of_nat (S j) = Z.of_nat j + 1) by lia.
      rewrite Hs.
      replace (n + (Z.of_nat j + 1) * k)
        with ((n + Z.of_nat j * k) + k) by ring.
      rewrite (IH n Hn).
      apply Hbit.
      apply Z.add_nonneg_nonneg.
      + exact Hn.
      + apply nat_z_mul_nonneg. lia. }
  assert (Hd_zero : Z.lxor x y = 0).
  { apply Z.bits_inj_0. intros n.
    destruct (Z.le_gt_cases 0 n) as [Hn|Hn].
    - destruct (Z.le_gt_cases 64 n) as [Hge|Hlt].
      + exact (testbit_ge_bound (Z.lxor x y) 64 n
                  Hd_range (ltac:(lia)) Hge).
      + rewrite (Hiter (64 : nat) n Hn).
        exact (testbit_ge_bound (Z.lxor x y) 64 (n + (64 : Z) * k)
                  Hd_range (ltac:(lia)) (ltac:(lia))).
    - apply Z.testbit_neg_r. exact Hn. }
  apply Z.bits_inj'. intros n Hn.
  assert (Hz : Z.testbit (Z.lxor x y) n = Z.testbit 0 n).
  { rewrite Hd_zero. reflexivity. }
  rewrite Z.lxor_spec in Hz.
  assert (H0 : Z.testbit 0 n = false) by (destruct n; reflexivity).
  rewrite H0 in Hz.
  destruct (Z.testbit x n); destruct (Z.testbit y n);
  simpl in Hz; congruence.
Qed.

(* - modular arithmetic section                                             - *)

Lemma odd_coprime_m64 : forall (a : Z),
  a mod 2 = 1 -> Z.coprime a M64.
Proof.
  intros a Ha. unfold M64.
  assert (Hcop2 : Z.coprime a 2).
  { apply Z.coprime_Bezout.
    exists 1. exists (-(a / 2)).
    pose proof (Z_div_mod_eq_full a 2) as Hdm.
    rewrite Ha in Hdm.
    lia. }
  apply Z.coprime_pow_r.
  - lia.
  - exact Hcop2.
Qed.

Lemma mod_eq_div : forall (a b m : Z),
  0 < m -> a mod m = b mod m -> (m | a - b).
Proof.
  intros a b m Hm Heq.
  pose proof (Z_div_mod_eq_full a m) as Ha'.
  pose proof (Z_div_mod_eq_full b m) as Hb'.
  rewrite Heq in Ha'.
  unfold Z.divide. exists (a / m - b / m).
  rewrite Ha' at 1. rewrite Hb' at 2.
  ring.
Qed.

Lemma odd_mul_inj : forall (a x y : Z),
  0 <= x < M64 -> 0 <= y < M64 -> a mod 2 = 1 ->
  (a * x) mod M64 = (a * y) mod M64 -> x = y.
Proof.
  intros a x y Hx Hy Ha Heq.
  assert (Hcop : Z.coprime a M64) by (apply odd_coprime_m64; exact Ha).
  assert (Hdiv : (M64 | a * (x - y))).
  { assert (H := mod_eq_div (a * x) (a * y) M64
                            (ltac:(unfold M64; lia)) Heq).
    assert (Hring : a * x - a * y = a * (x - y)) by ring.
    rewrite Hring in H. exact H. }
  assert (Hgcd : Z.gcd M64 a = 1) by (rewrite Z.gcd_comm; exact Hcop).
  assert (Hdivxy : (M64 | x - y)).
  { apply (Z.gauss M64 a (x - y)); assumption. }
  unfold Z.divide in Hdivxy. destruct Hdivxy as [q Hq].
  unfold M64 in *. lia.
Qed.

(* - step injectivity section                                               - *)

Lemma xs30_inj : forall (a b : Z),
  0 <= a < M64 -> 0 <= b < M64 -> xs30 a = xs30 b -> a = b.
Proof.
  intros a b Ha Hb Heq. unfold xs30 in Heq.
  apply (xorshift_inj a b 30 Ha Hb (ltac:(lia))).
  exact Heq.
Qed.

Lemma xs27_inj : forall (a b : Z),
  0 <= a < M64 -> 0 <= b < M64 -> xs27 a = xs27 b -> a = b.
Proof.
  intros a b Ha Hb Heq. unfold xs27 in Heq.
  apply (xorshift_inj a b 27 Ha Hb (ltac:(lia))).
  exact Heq.
Qed.

Lemma xs31_inj : forall (a b : Z),
  0 <= a < M64 -> 0 <= b < M64 -> xs31 a = xs31 b -> a = b.
Proof.
  intros a b Ha Hb Heq. unfold xs31 in Heq.
  apply (xorshift_inj a b 31 Ha Hb (ltac:(lia))).
  exact Heq.
Qed.

Lemma mul1_inj : forall (a b : Z),
  0 <= a < M64 -> 0 <= b < M64 -> mul1 a = mul1 b -> a = b.
Proof.
  intros a b Ha Hb Heq. unfold mul1 in Heq.
  apply (odd_mul_inj MIX_1 a b Ha Hb).
  - vm_compute. reflexivity.
  - exact Heq.
Qed.

Lemma mul2_inj : forall (a b : Z),
  0 <= a < M64 -> 0 <= b < M64 -> mul2 a = mul2 b -> a = b.
Proof.
  intros a b Ha Hb Heq. unfold mul2 in Heq.
  apply (odd_mul_inj MIX_2 a b Ha Hb).
  - vm_compute. reflexivity.
  - exact Heq.
Qed.

(* - headline theorems section                                              - *)

(** MC-PRNG-1: the SplitMix64 finalizer is bijective on Z/2^64Z. *)
Theorem mix64_bijective : forall (x y : Z),
  0 <= x < M64 -> 0 <= y < M64 -> mix64 x = mix64 y -> x = y.
Proof.
  intros x y Hx Hy Heq. unfold mix64 in Heq.
  assert (Rx30 : 0 <= xs30 x < M64) by (apply xorshift_in_range; lia).
  assert (Ry30 : 0 <= xs30 y < M64) by (apply xorshift_in_range; lia).
  assert (Rx1 : 0 <= mul1 (xs30 x) < M64) by (apply modm_in_range).
  assert (Ry1 : 0 <= mul1 (xs30 y) < M64) by (apply modm_in_range).
  assert (Rx27 : 0 <= xs27 (mul1 (xs30 x)) < M64).
  { apply xorshift_in_range; lia. }
  assert (Ry27 : 0 <= xs27 (mul1 (xs30 y)) < M64).
  { apply xorshift_in_range; lia. }
  assert (Rx2 : 0 <= mul2 (xs27 (mul1 (xs30 x))) < M64).
  { apply modm_in_range. }
  assert (Ry2 : 0 <= mul2 (xs27 (mul1 (xs30 y))) < M64).
  { apply modm_in_range. }
  apply (xs30_inj x y Hx Hy).
  apply (mul1_inj (xs30 x) (xs30 y) Rx30 Ry30).
  apply (xs27_inj (mul1 (xs30 x)) (mul1 (xs30 y)) Rx1 Ry1).
  apply (mul2_inj (xs27 (mul1 (xs30 x))) (xs27 (mul1 (xs30 y)))
                  Rx27 Ry27).
  apply (xs31_inj (mul2 (xs27 (mul1 (xs30 x))))
                  (mul2 (xs27 (mul1 (xs30 y)))) Rx2 Ry2).
  exact Heq.
Qed.

(** MC-PRNG-1: the counter step is bijective on Z/2^64Z. *)
Theorem splitmix64_step_bijective : forall (x y : Z),
  0 <= x < M64 -> 0 <= y < M64 ->
  splitmix64_step x = splitmix64_step y -> x = y.
Proof.
  intros x y Hx Hy Heq. unfold splitmix64_step, step_state in Heq.
  assert (Hmix : (x + GOLDEN) mod M64 = (y + GOLDEN) mod M64).
  { apply (mix64_bijective ((x + GOLDEN) mod M64)
                          ((y + GOLDEN) mod M64)
                          (modm_in_range _) (modm_in_range _)).
    exact Heq. }
  assert (Hdiv : (M64 | (x + GOLDEN) - (y + GOLDEN))).
  { apply mod_eq_div.
    - unfold M64. lia.
    - exact Hmix. }
  unfold Z.divide in Hdiv. destruct Hdiv as [q Hq].
  unfold M64 in *. lia.
Qed.

(** Distinct in-range campaign indices give distinct words. *)
Lemma campaign_word_inj : forall (seed n1 n2 : Z),
  0 <= n1 < M64 -> 0 <= n2 < M64 ->
  campaign_word seed n1 = campaign_word seed n2 -> n1 = n2.
Proof.
  intros seed n1 n2 Hn1 Hn2 Heq. unfold campaign_word in Heq.
  assert (Hmix : (seed + (n1 + 1) * GOLDEN) mod M64 =
                 (seed + (n2 + 1) * GOLDEN) mod M64).
  { apply (mix64_bijective ((seed + (n1 + 1) * GOLDEN) mod M64)
                          ((seed + (n2 + 1) * GOLDEN) mod M64)
                          (modm_in_range _) (modm_in_range _)).
    exact Heq. }
  assert (Hdiv : (M64 | (seed + (n1 + 1) * GOLDEN) -
                     (seed + (n2 + 1) * GOLDEN))).
  { apply mod_eq_div.
    - unfold M64. lia.
    - exact Hmix. }
  assert (Hring : (seed + (n1 + 1) * GOLDEN) -
                  (seed + (n2 + 1) * GOLDEN) = GOLDEN * (n1 - n2))
    by ring.
  rewrite Hring in Hdiv.
  assert (Hcop : Z.coprime GOLDEN M64).
  { apply odd_coprime_m64. vm_compute. reflexivity. }
  assert (Hgcd : Z.gcd M64 GOLDEN = 1) by (rewrite Z.gcd_comm; exact Hcop).
  assert (Hdivny : (M64 | n1 - n2)).
  { apply (Z.gauss M64 GOLDEN (n1 - n2)); assumption. }
  unfold Z.divide in Hdivny. destruct Hdivny as [q Hq].
  unfold M64 in *. lia.
Qed.

(** Allocator invariant: distinct ordinals (one layout) leave a gap
    of at least one stride between the owned base intervals. *)
Lemma base_gap : forall (r1 r2 : stream_range),
  same_layout r1 r2 -> sr_stride r1 > 0 ->
  sr_base r1 = sr_ordinal r1 * sr_stride r1 ->
  sr_base r2 = sr_ordinal r2 * sr_stride r2 ->
  sr_ordinal r1 <> sr_ordinal r2 ->
  sr_base r1 + sr_stride r1 <= sr_base r2 \/
  sr_base r2 + sr_stride r2 <= sr_base r1.
Proof.
  intros r1 r2 Hlay Hs Hb1 Hb2 Hord.
  unfold same_layout in Hlay.
  destruct (Z.le_gt_cases (sr_ordinal r1 + 1) (sr_ordinal r2))
    as [Hle|Hgt].
  - left.
    rewrite Hb1, Hb2, Hlay.
    assert (Hring : sr_ordinal r1 * sr_stride r2 + sr_stride r2 =
                    (sr_ordinal r1 + 1) * sr_stride r2) by ring.
    rewrite Hring.
    apply Z.mul_le_mono_nonneg_r; lia.
  - right.
    assert (Ho : sr_ordinal r2 + 1 <= sr_ordinal r1) by lia.
    rewrite Hb2, Hb1, Hlay.
    assert (Hring : sr_ordinal r2 * sr_stride r2 + sr_stride r2 =
                    (sr_ordinal r2 + 1) * sr_stride r2) by ring.
    rewrite Hring.
    apply Z.mul_le_mono_nonneg_r; lia.
Qed.

(** MC-PRNG-3: owned counter ranges of distinct histories are disjoint. *)
Theorem stream_range_disjoint : forall (r1 r2 : stream_range),
  same_layout r1 r2 -> sr_stride r1 > 0 ->
  sr_base r1 = sr_ordinal r1 * sr_stride r1 ->
  sr_base r2 = sr_ordinal r2 * sr_stride r2 ->
  sr_ordinal r1 <> sr_ordinal r2 ->
  ranges_disjoint r1 r2.
Proof.
  intros r1 r2 Hlay Hs Hb1 Hb2 Hord i [Hi1 Hi2].
  unfold owned in Hi1, Hi2.
  destruct (base_gap r1 r2 Hlay Hs Hb1 Hb2 Hord) as [Hg|Hg].
  - unfold same_layout in Hlay. lia.
  - unfold same_layout in Hlay. lia.
Qed.

(** MC-PRNG-3: distinct histories produce distinct output words. *)
Theorem stream_word_disjoint : forall (r1 r2 : stream_range)
    (seed k1 k2 : Z),
  same_layout r1 r2 -> sr_stride r1 > 0 ->
  sr_base r1 = sr_ordinal r1 * sr_stride r1 ->
  sr_base r2 = sr_ordinal r2 * sr_stride r2 ->
  sr_ordinal r1 <> sr_ordinal r2 ->
  0 <= k1 < sr_stride r1 -> 0 <= k2 < sr_stride r2 ->
  0 <= sr_base r1 + k1 < M64 -> 0 <= sr_base r2 + k2 < M64 ->
  stream_word r1 seed k1 <> stream_word r2 seed k2.
Proof.
  intros r1 r2 seed k1 k2 Hlay Hs Hb1 Hb2 Hord Hk1 Hk2 Hn1 Hn2 Heq.
  unfold stream_word in Heq.
  assert (Hidx : sr_base r1 + k1 = sr_base r2 + k2).
  { apply (campaign_word_inj seed (sr_base r1 + k1) (sr_base r2 + k2)
                            Hn1 Hn2).
    exact Heq. }
  destruct (base_gap r1 r2 Hlay Hs Hb1 Hb2 Hord) as [Hg|Hg].
  - unfold same_layout in Hlay. lia.
  - unfold same_layout in Hlay. lia.
Qed.

(** MC-PRNG-4: seeded replay is deterministic by functionality. *)
Theorem stream_deterministic : forall (r : stream_range) (seed k1 k2 : Z),
  k1 = k2 -> stream_word r seed k1 = stream_word r seed k2.
Proof.
  intros r seed k1 k2 H. subst k2. reflexivity.
Qed.

(* - full period section                                                    - *)

Lemma golden_odd : GOLDEN mod 2 = 1.
Proof.
  vm_compute. reflexivity.
Qed.

(** GOLDEN is odd and M64 = 2^64, so gcd(GOLDEN, M64) = 1. *)
Lemma golden_gcd_m64 : Z.gcd GOLDEN M64 = 1.
Proof.
  apply odd_coprime_m64. exact golden_odd.
Qed.

Lemma iter_step_pos : forall (s : Z) (p : positive),
  Pos.iter step_state s p = (s + Z.pos p * GOLDEN) mod M64.
Proof.
  intros s p. revert s.
  induction p as [p IH|p IH|]; intro s.
  - change (Pos.iter step_state s p~1)
      with (step_state (Pos.iter step_state (Pos.iter step_state s p) p)).
    rewrite IH, IH. unfold step_state.
    rewrite Zplus_mod_idemp_l.
    rewrite <- Z.add_assoc.
    rewrite Zplus_mod_idemp_l.
    rewrite Pos2Z.inj_xI.
    replace (s + Z.pos p * GOLDEN + (Z.pos p * GOLDEN + GOLDEN))
      with (s + (2 * Z.pos p + 1) * GOLDEN) by ring.
    reflexivity.
  - change (Pos.iter step_state s p~0)
      with (Pos.iter step_state (Pos.iter step_state s p) p).
    rewrite IH, IH.
    rewrite Zplus_mod_idemp_l.
    rewrite Pos2Z.inj_xO.
    replace (s + Z.pos p * GOLDEN + Z.pos p * GOLDEN)
      with (s + 2 * Z.pos p * GOLDEN) by ring.
    reflexivity.
  - change (Pos.iter step_state s 1) with (step_state s).
    unfold step_state.
    replace (s + GOLDEN) with (s + 1 * GOLDEN) by ring.
    reflexivity.
Qed.

Lemma iter_step_closed_form : forall (s k : Z),
  0 <= s < M64 -> 0 <= k ->
  iter_step s k = (s + k * GOLDEN) mod M64.
Proof.
  intros s k Hs Hk. unfold iter_step.
  destruct k as [|p|p].
  - change (Z.iter 0 step_state s) with s.
    replace (s + 0 * GOLDEN) with s by ring.
    symmetry. apply Z.mod_small. exact Hs.
  - change (Z.iter (Z.pos p) step_state s) with (Pos.iter step_state s p).
    apply iter_step_pos.
  - lia.
Qed.

Lemma iter_step_in_range : forall (s k : Z),
  0 <= s < M64 -> 0 <= k -> 0 <= iter_step s k < M64.
Proof.
  intros s k Hs Hk.
  rewrite (iter_step_closed_form s k Hs Hk).
  apply modm_in_range.
Qed.

Lemma iter_step_period : forall (s : Z),
  0 <= s < M64 -> iter_step s M64 = s.
Proof.
  intros s Hs.
  rewrite (iter_step_closed_form s M64 Hs (ltac:(unfold M64; lia))).
  replace (s + M64 * GOLDEN) with (s + GOLDEN * M64) by ring.
  rewrite Z_mod_plus_full.
  apply Z.mod_small. exact Hs.
Qed.

Lemma iter_step_cycle_inj : forall (s j k : Z),
  0 <= s < M64 -> 0 <= j < M64 -> 0 <= k < M64 ->
  iter_step s j = iter_step s k -> j = k.
Proof.
  intros s j k Hs Hj Hk Heq.
  rewrite (iter_step_closed_form s j Hs (ltac:(lia))) in Heq.
  rewrite (iter_step_closed_form s k Hs (ltac:(lia))) in Heq.
  assert (Hdiv : (M64 | (s + j * GOLDEN) - (s + k * GOLDEN))).
  { apply mod_eq_div.
    - unfold M64. lia.
    - exact Heq. }
  assert (Hring : (s + j * GOLDEN) - (s + k * GOLDEN) = GOLDEN * (j - k))
    by ring.
  rewrite Hring in Hdiv.
  assert (Hgcd : Z.gcd M64 GOLDEN = 1).
  { rewrite Z.gcd_comm. exact golden_gcd_m64. }
  assert (Hdivjk : (M64 | j - k)).
  { apply (Z.gauss M64 GOLDEN (j - k)); assumption. }
  unfold Z.divide in Hdivjk. destruct Hdivjk as [q Hq].
  unfold M64 in *. lia.
Qed.

Lemma iter_step_no_shorter_period : forall (s k : Z),
  0 <= s < M64 -> 0 < k < M64 -> iter_step s k <> s.
Proof.
  intros s k Hs Hk Heq.
  assert (H0 : iter_step s 0 = s) by reflexivity.
  rewrite <- H0 in Heq.
  assert (Hkj : k = 0).
  { apply (iter_step_cycle_inj s k 0 Hs (ltac:(lia))
             (ltac:(unfold M64; lia)) Heq). }
  lia.
Qed.

(** MC-PRNG-2: exact full period 2^64 of the SplitMix64 Weyl state
    recurrence and pairwise distinctness of all 2^64 states and
    output words across a full cycle. *)
Theorem splitmix64_full_period : forall (s : Z),
  0 <= s < M64 ->
  iter_step s M64 = s /\
  (forall k : Z, 0 < k < M64 -> iter_step s k <> s) /\
  (forall j k : Z, 0 <= j < M64 -> 0 <= k < M64 -> j <> k ->
    iter_step s j <> iter_step s k /\
    mix64 (iter_step s j) <> mix64 (iter_step s k)).
Proof.
  intros s Hs.
  split.
  - apply iter_step_period. exact Hs.
  - split.
    + intros k Hk. apply iter_step_no_shorter_period; assumption.
    + intros j k Hj Hk Hne.
      assert (Hst : iter_step s j <> iter_step s k).
      { intro Heq. apply Hne.
        apply (iter_step_cycle_inj s j k Hs Hj Hk Heq). }
      split.
      * exact Hst.
      * intro Hmix. apply Hst.
        apply (mix64_bijective (iter_step s j) (iter_step s k)).
        -- apply iter_step_in_range; lia.
        -- apply iter_step_in_range; lia.
        -- exact Hmix.
Qed.

(* - witnesses section                                                      - *)

(** Non-vacuity witnesses required by the MVP spec, proved by
    reflection (vm_compute; the locked switch builds Rocq without the
    native compiler, so native_compute falls back to vm_compute). *)

Example vector_0 : campaign_word 0 0 = 0xE220A8397B1DCDAF.
Proof. vm_compute. reflexivity. Qed.

Example vector_1 : campaign_word 0 1 = 0x6E789E6AA1B965F4.
Proof. vm_compute. reflexivity. Qed.

Example vector_2 : campaign_word 0 2 = 0x06C45D188009454F.
Proof. vm_compute. reflexivity. Qed.

Example vector_3 : campaign_word 0 3 = 0xF88BB8A8724C81EC.
Proof. vm_compute. reflexivity. Qed.

(** Allocated-offset vector from the spec: stride 4, two histories
    per batch, range (batch 0, history 1) has ordinal 1 and base 4,
    and reproduces canonical campaign words 4 through 7 for seed 0. *)
Definition witness_range : stream_range := Build_stream_range 1 4 4.

Example witness_base : sr_base witness_range = 4.
Proof. vm_compute. reflexivity. Qed.

Example witness_word_0 : stream_word witness_range 0 0 = campaign_word 0 4.
Proof. vm_compute. reflexivity. Qed.

Example witness_word_1 : stream_word witness_range 0 1 = campaign_word 0 5.
Proof. vm_compute. reflexivity. Qed.

Example witness_word_2 : stream_word witness_range 0 2 = campaign_word 0 6.
Proof. vm_compute. reflexivity. Qed.

Example witness_word_3 : stream_word witness_range 0 3 = campaign_word 0 7.
Proof. vm_compute. reflexivity. Qed.

Example witness_golden_gcd : Z.gcd GOLDEN M64 = 1.
Proof.
  vm_compute. reflexivity.
Qed.

Example witness_iter_step_1_word :
  mix64 (iter_step 0 1) = campaign_word 0 0.
Proof.
  vm_compute. reflexivity.
Qed.

Example witness_iter_step_4_word :
  mix64 (iter_step 0 4) = campaign_word 0 3.
Proof.
  vm_compute. reflexivity.
Qed.

Example witness_full_period_zero :
  iter_step 0 M64 = 0 /\
  (forall k : Z, 0 < k < M64 -> iter_step 0 k <> 0).
Proof.
  destruct (splitmix64_full_period 0 (ltac:(unfold M64; lia)))
    as [Hp [Hmin _]].
  split; assumption.
Qed.
