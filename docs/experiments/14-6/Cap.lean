def pay (cap u v : Nat) := min cap (u + 2 * v)

theorem exactGain (cap u v : Nat) :
    pay cap u (v + 1) = pay cap u v + 2 ↔ u + 2 * v + 2 ≤ cap := by
  unfold pay
  omega

#print axioms exactGain
#eval (pay 32 9 11, pay 32 9 12)
