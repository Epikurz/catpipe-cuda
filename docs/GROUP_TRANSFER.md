# Atom and group transfer

Use the transfer section of reactions.json to name the donor A, acceptor B and transferred fragment X. Specify both products explicitly.

```json
{
  "transfer": [
    {"A_is":"CH3CO","A_fs":"CO","B_is":"COH","B_fs":"CH3COH","X":"CH3"}
  ]
}
```

In the reaction menu, enter `CH3CO + COH = CO + CH3COH X=CH3`. An unqualified equation can also describe H transfer. The menu tries H and O first to preserve previous interpretations. For benchmark work use an explicit X based on the trajectory atom correspondence.

Supported X values are H, O, C, OH, NH, NH2, CH3 and CHO. Each group has one attachment atom, the first atom in the formula. It breaks one external bond and forms one new bond at that same atom. The transfer mapping preserves internal connectivity and both residual fragments. Equivalent atoms are permuted during path screening. The pair metadata records transferred_atoms and centers in zero-based IS order.

The new C and group modes currently use the O transfer settings. The defaults require one significant imaginary frequency below −50 cm⁻¹ with a noise threshold of 10 cm⁻¹. The donor and acceptor stretches must have opposite signs. Internal group bonds must remain intact. These thresholds require validation on each new chemistry. Double downhill verification still compares endpoint species.

The input slab should be relaxed before enumeration. If the bare slab fails the overlap check, inspect the surface geometry before changing any cutoff.
