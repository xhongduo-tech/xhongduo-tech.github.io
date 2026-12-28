def pay (cap u v : Nat) := min cap (u + 2 * v)

theorem exactGain (cap u v : Nat) :
    pay cap u (v + 1) = pay cap u v + 2 ↔ u + 2 * v + 2 ≤ cap := by
  unfold pay
  omega

#print axioms exactGain
#eval (pay 32 9 11, pay 32 9 12)

-- These ten numbers are the distinct allowed subtotals, not all naturals.
def stocked (n : Nat) : Prop :=
    n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 ∨
    n = 6 ∨ n = 8 ∨ n = 9 ∨ n = 12 ∨ n = 16

theorem shelfGain (u v : Nat) (hu : stocked u) (hv : stocked v)
    (below : u + 2 * v < 32) :
    pay 32 u (v + 1) = pay 32 u v + 2 := by
  apply (exactGain 32 u v).mpr
  unfold stocked at hu hv
  omega

#print axioms shelfGain
