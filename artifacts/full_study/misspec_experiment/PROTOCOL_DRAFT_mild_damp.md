# DRAFT — Mild φ damp on mlsize (kuairec G4)

**Premise:** Random-mlsize already nearly works: kuairand G2∧G4 @0.5; kuairec ddp≈5.6 but drift≈1.38 (need ≤1.0). L1 null/center kills the gap. Try **global soft damp** `catalog_amp=0.7` (not C3 size-amp) so drift scales down ~30% → ~1.0 while ddp stays ≥2.5.

## Gates

| ID | Rule |
|---|---|
| M1 | ml ddp@0.5 ≥ 4.0 (softened vs 6.5) |
| M2 | kuairec drift_max≤1.0 **and** ddp_min≥2.5 at γ=0.5 |
| M3 | kuairand still G2∧G4 at γ=0.5 |

**ADOPT** if M1∧M2∧M3. Else try amp∈{0.6,0.8} once or close damp axis.
