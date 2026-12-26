(* SPDX-License-Identifier: MIT *)
(* - compaction proofs section                                              - *)
(* AtomeMc -- Layer 1 MVP proofs: prefix-sum compaction.
 *
 * Status: proofs landed 2026-12-25 (MC-3 proof slice). BRIDGE-MAP
 * mvp-target rows MC-COMP-1..3 are proved below; zero unproved
 * statements, every theorem closes with Qed. and is audited by
 * Print Assumptions (scripts/check_rocq_assumptions.sh).
 * Rust artifact: crates/atome-mc-kernel/src/compact.rs (C16).
 *
 * Model: finite lists over nat and bool, mirroring the Rust
 * exclusive scan and stable gather. GPU schedule equivalence and
 * malformed-plan totality remain post-MVP (doc/PROOF-LAYERS.md).
 *)

From Stdlib Require Import List Bool Arith Lia.
From Stdlib Require Import Program.Basics.
Import ListNotations.

(* - definitions section                                                    - *)

(** Exclusive prefix scan with sentinel (MVP spec definition). *)
Fixpoint scan (flags : list bool) (acc : nat) : list nat :=
  match flags with
  | [] => [acc]
  | b :: rest => acc :: scan rest (acc + if b then 1 else 0)
  end.

Definition offsets (flags : list bool) : list nat := scan flags 0.

Definition keep_values {A : Type} (flags : list bool)
    (src : list A) : list A :=
  map snd (filter (fun p => fst p) (combine flags src)).

(** Stable gather: lane i is kept exactly when adjacent offsets
    differ by one, i.e. offsets[i+1] = offsets[i] + 1. *)
Fixpoint gather {A : Type} (src : list A) (offs : list nat) : list A :=
  match src, offs with
  | [], _ => []
  | x :: src', a :: b :: offs' =>
      (if Nat.eqb b (a + 1) then [x] else []) ++ gather src' (b :: offs')
  | _, _ => []
  end.

(* - scan lemmas section                                                    - *)

Lemma scan_length : forall flags acc,
  length (scan flags acc) = S (length flags).
Proof.
  induction flags as [|b rest IH]; intros acc; simpl.
  - reflexivity.
  - rewrite IH. reflexivity.
Qed.

Lemma offsets_length : forall flags,
  length (offsets flags) = S (length flags).
Proof.
  intros flags. unfold offsets. apply scan_length.
Qed.

Lemma scan_cons_acc : forall flags acc,
  exists t, scan flags acc = acc :: t.
Proof.
  intros flags acc. destruct flags as [|b rest].
  - exists []. reflexivity.
  - exists (scan rest (acc + if b then 1 else 0)). reflexivity.
Qed.

Lemma scan_nth : forall flags acc i,
  i < length flags ->
  nth i (scan flags acc) 0 = acc + length (filter id (firstn i flags)).
Proof.
  induction flags as [|b rest IH]; intros acc i Hi.
  - simpl in Hi. lia.
  - destruct i as [|j].
    + simpl. lia.
    + simpl in Hi. assert (Hj : j < length rest) by lia.
      simpl.
      rewrite (IH (acc + if b then 1 else 0) j Hj).
      destruct b; simpl; lia.
Qed.

(* - gather lemmas section                                                  - *)

Lemma eqb_acc_step : forall (acc : nat) (b : bool),
  Nat.eqb (acc + (if b then 1 else 0)) (acc + 1) = b.
Proof.
  intros acc b. destruct b.
  - simpl. apply (proj2 (Nat.eqb_eq (acc + 1) (acc + 1))). reflexivity.
  - simpl. rewrite Nat.add_0_r.
    destruct (Nat.eqb acc (acc + 1)) eqn:E.
    + apply (proj1 (Nat.eqb_eq acc (acc + 1))) in E. lia.
    + reflexivity.
Qed.

Lemma keep_values_cons : forall {A : Type} (b : bool) (x : A)
    (flags : list bool) (src : list A),
  keep_values (b :: flags) (x :: src) =
  (if b then [x] else []) ++ keep_values flags src.
Proof.
  intros A b x flags src. unfold keep_values. simpl.
  destruct b; reflexivity.
Qed.

Lemma gather_scan : forall {A : Type} (flags : list bool)
    (src : list A) acc,
  length flags = length src ->
  gather src (scan flags acc) = keep_values flags src.
Proof.
  intros A flags.
  induction flags as [|b rest IH]; intros src acc Hlen.
  - destruct src as [|x src'].
    + simpl. reflexivity.
    + simpl in Hlen. lia.
  - destruct src as [|x src'].
    + simpl in Hlen. lia.
    + simpl in Hlen. assert (Hlen' : length rest = length src') by lia.
      simpl scan.
      destruct (scan_cons_acc rest (acc + if b then 1 else 0))
        as [t Hscan].
      rewrite Hscan. simpl gather. rewrite <- Hscan.
      rewrite (IH src' (acc + if b then 1 else 0) Hlen').
      rewrite keep_values_cons. rewrite eqb_acc_step.
      destruct b; reflexivity.
Qed.

(* - headline theorems section                                              - *)

(** MC-COMP-1: exclusive prefix sums count kept flags. *)
Theorem prefix_sum_correct : forall flags i,
  i < length flags ->
  nth i (offsets flags) 0 = length (filter id (firstn i flags)).
Proof.
  intros flags i Hi. unfold offsets.
  rewrite (scan_nth flags 0 i Hi). lia.
Qed.

(** MC-COMP-2: the stable gather keeps exactly the flagged lanes. *)
Theorem stable_gather_exact : forall {A : Type} (flags : list bool)
    (src : list A),
  length flags = length src ->
  gather src (offsets flags) = keep_values flags src.
Proof.
  intros A flags src Hlen. unfold offsets.
  apply gather_scan. exact Hlen.
Qed.

(** MC-COMP-3: replay determinism by functionality. *)
Theorem compaction_deterministic : forall {A : Type}
    (flags : list bool) (src1 src2 : list A),
  src1 = src2 ->
  gather src1 (offsets flags) = gather src2 (offsets flags).
Proof.
  intros A flags src1 src2 H. subst src2. reflexivity.
Qed.

(* - witnesses section                                                      - *)

(** Non-vacuity witness required by the MVP spec, proved by
    reflection. The locked switch builds Rocq without the native
    compiler, so native_compute falls back to vm_compute; the
    reflection witnesses below use vm_compute directly. *)

Example offsets_witness :
  offsets [true; false; true; true] = [0; 1; 1; 2; 3].
Proof. vm_compute. reflexivity. Qed.

Example gather_witness :
  gather [10; 20; 30; 40] (offsets [true; false; true; true]) =
  [10; 30; 40].
Proof. vm_compute. reflexivity. Qed.
