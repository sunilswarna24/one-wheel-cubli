# Cube-Corner One-Wheel Balancer

**One reaction wheel, two unstable tip axes:** an underactuated corner-balancing cube (inspired by ETH's One-Wheel Cubli) stabilized with silver-ratio inertia asymmetry ($I_2 / I_1 = (1 + \sqrt{2})^2 \approx 5.83$), upright LQR, a predict-next-step wheel/tip safety filter, and a minimum-effort NMPC $\to$ LQR handoff for large leans.

- **Plant:** 5-state analytical tip–wheel model ($\text{tip}_x, \text{tip}_y, \dot{\text{tip}}_x, \dot{\text{tip}}_y, \omega$) with the wheel mounted at $\alpha = 45^\circ$ to the principal tip axes; MuJoCo renders the kinematic pose.
- **Large-lean recovery:** from a $28^\circ$ lean, saturated upright LQR ($|u| \le 1.2\text{ N}\cdot\text{m}$) diverges and falls; a single-shooting NMPC with LQR Riccati terminal cost ($x_T^\top P x_T$) hands off cleanly inside a $16^\circ$ catch window and settles to $0.0^\circ$.
- **Inertia design hinge:** equal principal inertias ($I_2 / I_1 = 1$) drop controllability rank to **3/5** (CARE fails, cube falls to $52.4^\circ$); setting $I_2 / I_1 \approx 5.83$ restores full rank **5/5** and recovers the same tip to **$0.01^\circ$** while maximizing the 4D unit-energy reachable volume $\mathrm{vol}(X)$.

![Large-lean recovery: 28 deg held, NMPC to LQR handoff](assets/media/phase2b_recovery.gif)

*Hero rollout on the silver-ratio plant ($I_2 / I_1 \approx 5.83$): dwell on a $28^\circ$ lean, recover via plan-once NMPC into the $16^\circ$ catch window, then hand off to upright LQR.*

## Results

### Large-Lean Recovery (`~28°` IC, `u_max = 1.2 N·m` in balance mode)

| Controller | Outcome | Peak `|tip|` | Handoff to LQR | Final `|tip|` |
|------------|---------|-------------:|---------------:|--------------:|
| Saturated LQR only | **Falls** | $79.9^\circ$ | — | $80.4^\circ$ (diverged) |
| **NMPC $\to$ LQR handoff** | **Catches** | $66.9^\circ$ | $t = 1.32\text{ s}$ ($16.0^\circ$) | **$0.0^\circ$** |

![Phase 2b recovery compare: LQR only vs NMPC to LQR](assets/media/phase2b_recovery_compare.png)

### Inertia Ratio & Controllability Sweep (same `~7°` tip IC, LQR redesigned per ratio)

| Inertia ratio $I_2 / I_1$ | Rank | LQR CARE | Outcome | Control energy $\int u^2\,dt$ | Settle `< 2°` | Final `|tip|` |
|--------------------------:|-----:|----------|---------|------------------------------:|--------------:|--------------:|
| `1.00` (symmetric) | `3/5` | Fails | **Falls** (open-loop) | — | — | $52.35^\circ$ |
| `1.50` | `5/5` | Solves | **Falls** (saturates) | $0.1444$ | — | — |
| `2.00` | `5/5` | Solves | Recovers | $0.1672$ | $0.51\text{ s}$ | — |
| `4.00` | `5/5` | Solves | Recovers | $0.0685$ | $0.52\text{ s}$ | — |
| **`5.83` (silver, this plant)** | **`5/5`** | **Solves** | **Recovers** | **$0.0539$** | **$0.54\text{ s}$** | **$0.01^\circ$** |
| `12.00` | `5/5` | Solves | Recovers | $0.0426$ | $0.60\text{ s}$ | — |

The silver ratio $(1 + \sqrt{2})^2 \approx 5.83$ maximizes the **4D** unit-energy reachable volume $\mathrm{vol}(X)$ (a tradeoff between separating tip timescales and keeping both modes responsive to one torque). It is an effort-budget plant-design metric — not the minimum-energy ratio for one fixed initial condition or a closed-loop LQR RoA certificate.

![Inertia ratio 1 vs 5.83 closed-loop compare](assets/media/phase4_ratio_compare.png)

![Silver-ratio controllability volume tradeoff](assets/media/phase4_controllability_vs_ratio.png)

*Zero-rate 2D slice of the energy-budget reachable set $X$ ($\int u^2 \le 0.01$): near $I_2 / I_1 \approx 1$ the set collapses to a diagonal needle; asymmetric inertias open off-axis recovery authority.*

![Reachable tip plane zero-rate slice across inertia ratios](assets/media/phase4_reachable_tip_map.png)

### Wheel-Speed Safety Filter (`ω_max = 6.0 rad/s`, `tip_max = 18°`, `4.1°` IC)

| Controller | Outcome | Peak `|ω|` | Peak `|tip|` | Steps filtered |
|------------|---------|-----------:|-------------:|---------------:|
| LQR only | Recovers | $6.19\text{ rad/s}$ (exceeds cap) | $9.61^\circ$ | `0.0%` |
| **LQR + safety filter** | **Recovers** | **$6.00\text{ rad/s}$** | **$9.61^\circ$** | **`9.2%`** |

![Phase 2a LQR vs LQR plus predict-next-step safety filter](assets/media/phase2_cbf_compare.png)

## How It Works

```text
                    ┌─► Recover: Plan-once NMPC (L-BFGS-B, x_T^T P x_T) ──┐
                    │                (terminal K_warm if horizon ends)     │
x = [φ, θ, φ̇, θ̇, ω] ┤                                                      ├─► u ─► 5-state plant ─► MuJoCo viz
                    │              catch: |tip| < 16°, inward speed ok     │
                    └─► Balance: LQR (-K x) ─► 1-step safety filter ───────┘
```

1. **Analytical tip–wheel plant (`plant.py`):** two inverted tip channels coupled to one reaction-wheel torque projected along $(\cos\alpha, \sin\alpha)$ with $\alpha = \pi/4$:

$$
I_1 \ddot{\phi} = mgr\sin\phi - b_{\text{tip}}\dot{\phi} - \cos(\alpha)\,u, \qquad
I_2 \ddot{\theta} = mgr\sin\theta - b_{\text{tip}}\dot{\theta} - \sin(\alpha)\,u, \qquad
I_w \dot{\omega} = u - b_w \omega
$$

2. **Silver-ratio controllability (`controllability_analysis.py`):** with tip natural rates $\pi_i = \sqrt{mgr / I_i}$, the 4D unit-energy reachable volume scales as:

$$
\mathrm{vol}(X) \propto \left(\frac{\pi_1 \pi_2}{4}\,\frac{|\pi_1 - \pi_2|}{\pi_1 + \pi_2}\right)^2
$$

   which vanishes at $\pi_1 = \pi_2$ ($I_2 = I_1$) and peaks at $\pi_{\text{fast}} / \pi_{\text{slow}} = 1 + \sqrt{2}$, i.e., $I_2 / I_1 = (1 + \sqrt{2})^2 \approx 5.83$.

3. **NMPC $\to$ LQR recovery (`nmpc.py`, `recovery.py`):** single-shooting `L-BFGS-B` over a $1.0\text{ s}$ horizon ($25 \times 40\text{ ms}$ ZOH segments), warm-started from a closed-loop recovery LQR rollout, minimizing control effort plus peak-tip and LQR Riccati terminal cost-to-go $x_T^\top P x_T$. Once inside the $16^\circ$ catch window with bounded tip speed, control hands off to upright LQR.
4. **Predict-next-step safety filter (`cbf_qp.py`):** leaves nominal LQR untouched inside the fences ($h_{\text{tip}} = \theta_{\max}^2 - \|\text{tip}\|^2 \ge 0$, $h_\omega = \omega_{\max}^2 - \omega^2 \ge 0$) and projects $u$ to the nearest feasible torque only when a one-step prediction would cross or worsen either barrier.

## Project Layout

```text
src/one_wheel_cubli/
  params.py                   physical parameters (silver-ratio I2/I1 ≈ 5.83, alpha = 45°)
  plant.py                    5-state nonlinear dynamics, upright linearization, MuJoCo sync
  lqr_design.py               controllability rank check and continuous-time CARE / LQR
  cbf_qp.py                   1D predict-next-step tip-disk and wheel-speed safety filter
  nmpc.py                     plan-once L-BFGS-B minimum-effort NMPC with LQR terminal cost
  recovery.py                 hybrid Recover (NMPC) -> Balance (LQR + filter) supervisor
  controllability_analysis.py silver-ratio volume sweep and zero-rate reachable-set map
  simulate.py                 closed- and open-loop RK4 rollouts
  viz.py                      recovery plots and MuJoCo HUD GIF renderer
  paths.py                    repo asset and output paths
models/
  one_wheel_cubli.xml         MuJoCo mesh for kinematic rendering
scripts/
  run_phase1.py               linearize, controllability rank, LQR balance (+ --gif)
  run_phase2.py               LQR vs LQR + wheel-speed safety filter compare (+ --gif)
  run_phase2b.py              28° large-lean NMPC -> LQR vs saturated LQR (+ --gif)
  run_phase4_inertia.py       I2/I1 sweep, reachable tip map, ratio 1 vs 5.83, effort sweep
tests/
  test_plant_and_lqr.py       Jacobian parity, rank loss at ratio=1, LQR stabilization
  test_safety_filter.py       passthrough, boundary projection, closed-loop omega cap
  test_recovery_nmpc.py       mode reset logic, 28° LQR fall vs NMPC -> LQR catch
  test_controllability_analysis.py  silver-ratio peak, energy scaling, slice collapse
assets/media/                 curated plots and hero GIF embedded in this README
results/                      local run outputs (gitignored)
```

## Setup & Run

```powershell
git clone https://github.com/sunilswarna24/one-wheel-cubli.git
cd one-wheel-cubli
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Unit tests (no MuJoCo rendering required):
python -m unittest discover -s tests -v

# Reproduce plots and GIFs (written to results/):
python scripts/run_phase1.py --gif
python scripts/run_phase2.py --gif
python scripts/run_phase2b.py --gif
python scripts/run_phase4_inertia.py
```

## Status & Limits

| Phase | Status | Result |
|-------|--------|--------|
| 1 — Plant + upright LQR | Done | Rank `5/5`, open-loop falls at $0.37\text{ s}$, LQR settles to $0.003^\circ$ |
| 2a — Predict-next-step safety filter | Done | Caps $|\omega|$ from $6.19 \to 6.00\text{ rad/s}$ ($9.2\%$ steps filtered) while recovering |
| 2b — Large-lean NMPC $\to$ LQR recovery | Done | $28^\circ$ IC: saturated LQR falls; NMPC $\to$ LQR catches at $1.32\text{ s}$, settles to $0.0^\circ$ |
| 4 — Silver-ratio inertia analysis | Done | $I_2 / I_1 = 1$ CARE-fails ($52.35^\circ$); $I_2 / I_1 \approx 5.83$ recovers ($0.01^\circ$) |

Limits: simulation only — control runs on the 5-state analytical tip–wheel model (MuJoCo is used strictly for rendering); yaw, free-contact jump-up, gyroscopic cross-coupling, sensor noise, and motor thermal limits are omitted; the safety filter is a discrete one-step hard fence rather than a continuous HOCBF; NMPC is plan-once `scipy` `L-BFGS-B` rather than a real-time embedded solver.
