# One-Wheel Cubli (sim)

**Underactuated corner balancer** — one reaction wheel, two tip axes, asymmetric inertia near the silver ratio.

Inspired by ETH Cubli / One-Wheel Cubli. Analytical plant + LQR; MuJoCo is the renderer only. Yaw omitted (uncontrolled on the real OWC).

| Phase | Status | Deliverable |
|-------|--------|-------------|
| **1 Plant + LQR** | **Done** | Tip–wheel model · controllability · upright recovery GIF |
| **2a Safety filter** | **Done** | Predict-next-step fences · wheel-speed demo |
| **2b Large-tip recovery** | **Done** | NMPC min-effort → LQR catch (`~28°`: LQR falls, hybrid catches) |
| **3 Package** | **Done** | Hero GIF + compare plot |
| **4 Inertia / controllability** | **Done** | \(I_2/I_1\) sweep · silver-ratio volume · ratio 1 vs 6 |

## Pitch

One wheel must stabilize two unstable tips. That only works when the tip inertias differ enough for timescale separation. This plant uses \(I_2/I_1 = 6\) (near \((1+\sqrt{2})^2 \approx 5.83\)). Equal inertia loses rank / CARE fails; the silver-ratio split maximizes the unit-energy reachable tip volume \(\mathrm{vol}(X)\).

**Resume line:** One-wheel 3D balancer sim — NMPC→LQR recovers ~28° tips where saturated LQR falls; \(I_2/I_1\!\approx\!(1+\sqrt{2})^2\) maximizes recoverable tip set under a fixed effort budget.

Hero: `results/phase2b_recovery.gif` · compare: `results/phase2b_recovery_compare.png` · inertia: `results/phase4_ratio_compare.png`, `phase4_reachable_tip_map.png`.

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_phase1.py --gif
python scripts/run_phase2b.py --gif
python scripts/run_phase4_inertia.py
```

## Limits

- Control on analytical tip + wheel model (MuJoCo = viz)
- Safety filter is predict-next-step, not a full HOCBF stack
- NMPC is plan-once scipy SLSQP (not embedded / CasADi)
- Controllability volume follows the silver-ratio note; not a hardware ID of ETH’s beam
- No jump-up / free contact / yaw–friction / motor thermal
- Numbers from this sim only
