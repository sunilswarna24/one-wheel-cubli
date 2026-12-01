# Cube-Corner One-Wheel Balancer

**Underactuated lean recovery** — one reaction wheel, two tip axes, silver-ratio inertia (\(I_2/I_1\approx 5.83\)).

Inspired by ETH Cubli / One-Wheel Cubli. Analytical plant + LQR; MuJoCo is viz only. Yaw omitted.

| Phase | Status | Deliverable |
|-------|--------|-------------|
| **1 Plant + LQR** | **Done** | Tip–wheel model · upright recovery |
| **2a Safety filter** | **Done** | Predict-next-step tip/wheel fences |
| **2b Large-lean recovery** | **Done** | NMPC→LQR catch (~28°: LQR falls, hybrid catches) |
| **3 Package** | **Done** | Hero GIF + compare plot |
| **4 Inertia / controllability** | **Done** | \(I_2/I_1\) sweep · silver-ratio volume · ratio 1 vs 5.83 |

## Results

- Hero: `results/phase2b_recovery.gif`
- LQR vs NMPC→LQR: `results/phase2b_recovery_compare.png`
- Inertia: `results/phase4_ratio_compare.png`, `phase4_reachable_tip_map.png`

Equal inertia (\(I_2/I_1=1\)) loses rank / CARE fails. Silver-ratio split maximizes unit-energy reachable tip volume \(\mathrm{vol}(X)\).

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
- Numbers from this package only
