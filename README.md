# Quadruped Locomotion with PPO + A* Navigation (Unitree Go1, MuJoCo)

<p align="center">
  <img src="gifs/phase5/nav_hard.gif" width="720" alt="Go1 following an A* path through the hard map">
</p>

A Unitree Go1 learns to walk with **PPO** in MuJoCo, using a **custom reward** that adds a trot-gait term to the
MuJoCo Playground reward. The trained policy then becomes the low-level controller of a navigation stack:
an **A\* planner** on an occupancy grid makes a collision-free, clearance-aware path, and a **pure-pursuit path
follower** turns it into velocity commands. A 360-run benchmark measures the full pipeline with paired
statistics.

**Headline results**
- **Gait:** the custom reward raises the trot share from 82.0% to **94.9%** and lowers the cost of transport by **11%** (0.984 → 0.874). Command-tracking error stays about the same.
- **Navigation:** **360 / 360 successful runs** (6 configurations × 3 maps × 20 start–goal pairs): no falls, no timeouts and no obstacle contacts, with a median cross-track error of **3.1 cm** in the reference configuration.
- **Planning:** clearance-aware A\* raises the median minimum clearance by **13 cm** over shortest-path A\* (Wilcoxon $p = 5.2 \times 10^{-10}$), at no significant cost in time per metre.

---

## Contents
- [Pipeline](#pipeline)
- [Reward design](#reward-design-baseline-vs-trot-policy)
- [Results](#results)
- [How to run](#how-to-run)
- [Repository structure](#repository-structure)
- [Limitations and next steps](#limitations-and-next-steps)
- [Credits](#credits)

---

## Pipeline

```mermaid
flowchart LR
    A["Phase 1<br/>PPO training<br/>(Kaggle GPU)"] --> B["Phase 2<br/>Command tracking<br/>speed limits, gait, energy"]
    C["Phase 3<br/>Obstacle maps<br/>MuJoCo scenes + grids"] --> D["Phase 4<br/>A* planner<br/>safe paths"]
    B --> E["Phase 5<br/>Navigation<br/>path follower + policy"]
    D --> E
    E --> F["Phase 6<br/>Benchmark<br/>360 runs, paired tests"]
```

At run time, the controller is a two-level loop running at 50 Hz:

```
A* path (waypoints)  →  path follower  →  (vx, vy, ωz) command  →  PPO policy  →  12 joint targets  →  MuJoCo
                              ↑                                                                          │
                              └─────────────────────────── robot pose (x, y, yaw) ──────────────────────┘
```

| Phase | Notebook | What it does |
|---|---|---|
| 1 | `01_quadruped_go1_train_kaggle.ipynb` | Trains two PPO policies (baseline and trot) on Kaggle with 8192 parallel environments |
| 2 | `02_command_tracking.ipynb` | Tests command tracking, measures speed limits, gait shares, power and cost of transport |
| 3 | `03_scenes_and_grids.ipynb` | Builds three obstacle maps as MuJoCo scenes and 5 cm occupancy grids |
| 4 | `04_astar_planner.ipynb` | A\* with clearance cost, path smoothing; benchmark against Dijkstra |
| 5 | `05_navigation.ipynb` | Runs the full pipeline once per map with the trained policy; videos |
| 6 | `06_benchmark.ipynb` | 360 batched runs, success rates with Wilson CIs, paired Wilcoxon tests |

---

## Reward design: baseline vs trot policy

### Base reward (MuJoCo Playground `Go1JoystickFlatTerrain`)

The reward at each control step ($\Delta t = 0.02$ s) is a weighted sum of terms, clipped to be non-negative:

```math
r_t = \operatorname{clip}\!\Big(\Delta t \sum_i w_i \, c_i(s_t, a_t),\; 0,\; 10^4\Big)
```

The two main terms reward velocity tracking. Here $\mathbf{v}^{\mathrm{cmd}} = (v_x^{\mathrm{cmd}}, v_y^{\mathrm{cmd}})$ and $\omega_z^{\mathrm{cmd}}$ are the commanded body velocities, resampled during each episode:

```math
c_{\mathrm{lin}} = \exp\!\left(-\frac{\lVert \mathbf{v}^{\mathrm{cmd}}_{xy} - \mathbf{v}_{xy} \rVert^2}{\sigma}\right),
\qquad
c_{\mathrm{ang}} = \exp\!\left(-\frac{(\omega_z^{\mathrm{cmd}} - \omega_z)^2}{\sigma}\right)
```

The other 14 terms are regularisers:

| Term | Weight | Purpose |
|---|---:|---|
| `tracking_lin_vel` | +1.0 | follow the commanded $v_x, v_y$ |
| `tracking_ang_vel` | +0.5 | follow the commanded yaw rate |
| `pose` | +0.5 | stay close to the default joint pose |
| `feet_air_time` | +0.1 | take proper steps instead of shuffling |
| `lin_vel_z` | −0.5 | no vertical bouncing |
| `ang_vel_xy` | −0.05 | no roll / pitch rates |
| `orientation` | −5.0 | keep the trunk level |
| `torques` | $-2\cdot10^{-4}$ | low joint torques |
| `energy` | $-10^{-3}$ | low mechanical power |
| `action_rate` | −0.01 | smooth actions |
| `feet_clearance` | −2.0 | lift the swing feet |
| `feet_height` | −0.2 | reach the target swing height |
| `feet_slip` | −0.1 | no sliding feet in contact |
| `dof_pos_limits` | −1.0 | stay away from joint limits |
| `stand_still` | −1.0 | do not move when the command is zero |
| `termination` | −1.0 | do not fall |

### Trot policy: three extra terms

Three terms from Stasica et al. (2025) are added to the base reward. The paper's weights are halved, because
its tracking weight is twice the Playground one, so the ratio between terms stays the same.

| Term | Cost $c_i$ | Weight (paper → here) | Purpose |
|---|---|---:|---|
| `joint_acc` | $\lVert \ddot{\mathbf q} \rVert^2$ (12 joints) | $-2.5\cdot10^{-7}$ → $\mathbf{-1.25\cdot10^{-7}}$ | smoother joint motion |
| `base_height` | $(z - z^{*})^2$, with $z^{*} = 0.278$ m (home pose) | −30 → **−15** | keep a constant body height |
| `trot_symmetry` | see below | −0.5 → **−0.25** | diagonal legs move together |

With $c_j \in \{0, 1\}$ the contact state of foot $j \in \{\mathrm{FR}, \mathrm{FL}, \mathrm{RR}, \mathrm{RL}\}$:

```math
c_{\mathrm{trot}} = \mathbf{1}\!\left[\lVert \mathbf{u}^{\mathrm{cmd}} \rVert > 0.01\right]
\Big( \mathbf{1}[c_{\mathrm{FR}} \neq c_{\mathrm{RL}}] + \mathbf{1}[c_{\mathrm{FL}} \neq c_{\mathrm{RR}}]
+ \mathbf{1}[c_{\mathrm{FR}} = c_{\mathrm{FL}} = c_{\mathrm{RR}} = c_{\mathrm{RL}}] \Big)
```

The first two indicators penalise diagonal pairs that are out of phase. The third penalises all four feet in the
same state (all down or all in the air), which would otherwise satisfy the diagonal condition while standing.
The term is off when the command $\mathbf{u}^{\mathrm{cmd}} = (v_x, v_y, \omega_z)^{\mathrm{cmd}}$ is zero, so the
robot may stand still.

### Training setup

Both policies use the same PPO settings (Brax) and seed. Only the reward differs.

| Setting | Value |
|---|---|
| Algorithm | PPO, asymmetric actor–critic (actor: 48-dim proprioception; critic: 123-dim privileged state) |
| Networks | MLP 512–256–128 (actor and critic) |
| Parallel environments | 8192 |
| Steps | 200 M (≈ 238 M including the final rollout batch) |
| Rollout / batch | unroll 20, batch 256, 32 minibatches, 4 updates per batch |
| Discount / learning rate / entropy | 0.97 / $3\cdot10^{-4}$ / 0.01 |
| Physics | MJX (`impl="jax"`), feet-only collision model |
| Hardware / time | Kaggle GPU, ≈ 61 min per policy |

---

## Results

### Phase 1: Training

<p align="center"><img src="plots/phase1/compare_baseline_vs_trot.png" width="850"></p>

Both policies converge within the 200 M steps: the episode length reaches the 1000-step maximum (993 for the baseline, 1000 for trot), so the robots almost never fall.
The final evaluation return is 28.3 (baseline) and 27.1 (trot). The trot return is slightly lower only because it
also pays the three extra penalties (−1.5 in total). On the shared terms, the two policies are equal (≈ 28.3–28.6).
The `trot_symmetry` penalty falls by about 10× during training (−225 → −21 per episode, before the $\Delta t$ scaling).

Per-term curves: [baseline](plots/phase1/train_baseline_s0.png) · [trot](plots/phase1/train_trot_s0.png)

<table>
<tr>
<td align="center"><b>Baseline</b>, random commands<br><img src="gifs/phase1/baseline_s0_commands.gif" width="380"></td>
<td align="center"><b>Trot</b>, random commands<br><img src="gifs/phase1/trot_s0_commands.gif" width="380"></td>
</tr>
</table>

### Phase 2: Command tracking, gait and energy

| | Baseline | Trot |
|---|---:|---:|
| RMSE $v_x$, forward 0.5 m/s | 0.073 m/s | 0.063 m/s |
| RMSE $v_y$, sideways 0.3 m/s | 0.066 m/s | 0.065 m/s |
| RMSE $\omega_z$, turn 1.0 rad/s | 0.097 rad/s | 0.106 rad/s |
| Falls in the test script | 0 | 0 |
| Tracked range ($v_x$ / $v_y$ / $\omega_z$) | 1.5 / 0.8 / 1.2 | 1.5 / 0.8 / 1.2 |
| **Trot share** | 82.0% | **94.9%** |
| Mean power | 55.0 W | **50.0 W** |
| **Cost of transport** | 0.984 | **0.874** |

The cost of transport is $\mathrm{CoT} = \bar P / (m g \bar v)$ (mechanical power, forward walking at 0.5 m/s).
A command counts as *tracked* when the robot does not fall and the RMSE stays within 0.15 m/s (linear) or 0.2 rad/s (yaw).
The navigation stack uses 80% of the tracked limits: $v_{\max} = 1.2$ m/s, $\omega_{\max} = 0.96$ rad/s.

<table>
<tr>
<td align="center"><b>Baseline</b><br><img src="gifs/phase2/baseline_s0_test_script.gif" width="380"></td>
<td align="center"><b>Trot</b><br><img src="gifs/phase2/trot_s0_test_script.gif" width="380"></td>
</tr>
</table>

The GIFs play at 1.5× speed.

<p align="center">
<img src="plots/phase2/gait_shares.png" width="420">
<img src="plots/phase2/footfall_forward.png" width="420">
</p>

**Takeaway:** the extra reward terms give a much cleaner trot (diagonal pairs in phase 94.9% of the time) and 9%
lower power at the same speed, without losing tracking accuracy or speed range. The trot policy is used for
navigation.

More plots: [tracking test](plots/phase2/test_script_tracking.png) · [speed sweep](plots/phase2/speed_sweep.png)

### Phase 3: Maps

Three maps of 10 m × 6 m (1, 3 and 7 obstacles, 0.5 m tall so the Go1 cannot step over them), each in two forms: a
MuJoCo scene for simulation and a 5 cm occupancy grid for planning. Obstacles are inflated by 0.35 m (robot
radius 0.30 m + 0.05 m margin), leaving 68%, 60% and 52% of the room free for the robot centre.

<p align="center"><img src="plots/phase3/maps_grid_vs_render.png" width="850"></p>

### Phase 4: A\* planner

The A\* search runs on an 8-connected grid with the octile heuristic, and diagonal moves may not cut obstacle corners. In **safe** mode,
each cell's cost is multiplied by a clearance term that pushes the path away from obstacles. It depends on $d$, the distance to the nearest obstacle:

```math
m(d) = 1 + w \cdot \operatorname{clip}\!\left(\frac{d_{\mathrm{safe}} - d}{d_{\mathrm{safe}} - d_{\mathrm{infl}}},\, 0,\, 1\right),
\qquad w = 3,\; d_{\mathrm{infl}} = 0.35\ \mathrm{m},\; d_{\mathrm{safe}} = 0.8\ \mathrm{m}
```

The raw path is then smoothed by line-of-sight shortcuts, checked with exact grid traversal (Amanatides–Woo) and
without reducing clearance. Finally, it is resampled to waypoints every 0.25 m.

<p align="center"><img src="plots/phase4/paths_all_maps.png" width="850"></p>

| Map | Shortest: length / min clearance | Safe: length / min clearance |
|---|---:|---:|
| Easy | 8.41 m / 0.35 m | 8.89 m / **0.75 m** |
| Medium | 10.54 m / 0.35 m | 12.46 m / **0.55 m** |
| Hard | 9.58 m / 0.35 m | 10.74 m / **0.45 m** |

On 150 random start–goal pairs, A\* always finds the same optimal cost as Dijkstra, while expanding a median
22–64% fewer cells (1.1–2.5× faster). The safe paths are a median 5–13% longer.

<p align="center"><img src="plots/phase4/benchmark_random_pairs.png" width="700"></p>

### Phase 5: Navigation with the learned policy

The path follower is a pure-pursuit controller with a 0.5 m lookahead. It also:
- slows down before upcoming turns and near the goal,
- turns in place when the heading error exceeds 60°,
- adds a small sideways velocity $v_y = -k_{\mathrm{lat}}\, e_{\mathrm{ct}}$ to cancel the cross-track error,
- limits how fast the commands change, so they stay smooth.

The robot's footprint is checked against the true obstacles as a 0.6 m × 0.3 m rectangle.
This is needed because the MuJoCo model only collides through the feet (see [limitations](#limitations-and-next-steps)).

| Map | Result | Time | Path length (planned → executed) | Mean / max cross-track | Min clearance |
|---|---|---:|---:|---:|---:|
| Easy | goal | 25.2 s | 8.89 → 9.03 m | 2.4 / 8.4 cm | 0.52 m |
| Medium | goal | 44.8 s | 12.46 → 12.60 m | 2.9 / 10.6 cm | 0.38 m |
| Hard | goal | 34.8 s | 10.74 → 10.68 m | 2.6 / 10.2 cm | 0.22 m |

<table>
<tr>
<td align="center"><b>Easy</b><br><img src="gifs/phase5/nav_easy.gif" width="400"></td>
<td align="center"><b>Medium</b><br><img src="gifs/phase5/nav_medium.gif" width="400"></td>
</tr>
</table>

<p align="center"><img src="plots/phase5/run_hard.png" width="850"></p>

GIFs play at 2× speed. Full-resolution videos are in [`videos/phase5/`](videos/phase5).

### Phase 6: Benchmark (360 runs)

The benchmark covers 6 configurations × 3 maps × 20 start–goal pairs. Pairs are random but shared by all configurations, so every comparison is
**paired**: each test compares the same pair under two configurations. Significance comes from the Wilcoxon signed-rank test,
and the success rates come with 95% Wilson confidence intervals.

| Configuration | Success (95% CI) | Falls / contacts | Time per metre | Mean speed | Mean cross-track | Min clearance (median / worst) |
|---|---|---:|---:|---:|---:|---:|
| **trot 0.5 safe** (reference) | 100% (94–100%) | 0 / 0 | 3.11 s/m | 0.31 m/s | 3.1 cm | 0.37 / 0.11 m |
| baseline 0.5 safe | 100% (94–100%) | 0 / 0 | 3.32 s/m | 0.29 m/s | 2.5 cm | 0.37 / 0.16 m |
| trot 0.3 safe | 100% (94–100%) | 0 / 0 | 5.38 s/m | 0.19 m/s | 3.2 cm | 0.35 / 0.15 m |
| trot 0.8 safe | 100% (94–100%) | 0 / 0 | 1.99 s/m | 0.48 m/s | 3.5 cm | 0.37 / 0.10 m |
| trot 0.5 shortest | 100% (94–100%) | 0 / 0 | 3.13 s/m | 0.31 m/s | 3.2 cm | 0.13 / **0.02** m |
| trot 0.5 safe, no lateral | 100% (94–100%) | 0 / 0 | 3.11 s/m | 0.31 m/s | 4.1 cm | 0.36 / 0.08 m |

"0.5" is the cruise speed of the follower in m/s; the mean speed is lower because the follower slows down for turns.

**E1: trot vs baseline policy.**
- The trot policy is faster: −0.15 s/m (faster in 55 of 60 pairs, $p = 2.6 \times 10^{-10}$).
- It also follows the path slightly less tightly: +0.55 cm cross-track ($p = 9.4 \times 10^{-9}$), with 2.1 cm less clearance ($p = 3.6 \times 10^{-4}$).

Both policies are equally reliable, so the trade-off is speed and efficiency against a few centimetres of precision.

<p align="center"><img src="plots/phase6/e1_policy.png" width="800"></p>

**E2: cruise speed.**
- Raising the cruise speed from 0.5 to 0.8 m/s saves 9.5 s per run (in all 60 pairs).
- Clearance does not change ($p = 0.92$).
- The actual mean speed only reaches 0.48 m/s, because the follower slows down for every turn.

<p align="center"><img src="plots/phase6/e2_speed.png" width="800"></p>

**E3: safe vs shortest paths, and E4: sideways correction.**
- **E3.** Safe paths give a median +13 cm clearance ($p = 5.2 \times 10^{-10}$). With shortest paths, 40 of 60 runs pass closer than 15 cm to an obstacle, with a worst case of 2 cm. The safe paths take 2.4 s longer, but the time per metre does not differ significantly ($p = 0.07$).
- **E4.** Removing the sideways correction increases the cross-track error by 0.9 cm (52 of 60 pairs, $p = 7.2 \times 10^{-10}$). It also raises the number of runs closer than 15 cm from 1 to 5.

<p align="center"><img src="plots/phase6/e3_e4.png" width="800"></p>

<p align="center"><img src="plots/phase6/trajectories_reference.png" width="850"></p>

The worst clearance of the reference (0.11 m) is a single easy-map pair. Its random start lies 0.525 m from a wall,
and the robot first turns in place there. Without that pair, the reference never comes closer than 0.18 m.
Full tables: [`results/phase6/RESULTS.md`](results/phase6/RESULTS.md).

---

## How to run

### Versions

| Package | Version |
|---|---|
| Python | 3.13 |
| `jax` / `jaxlib` | 0.11.1 |
| `mujoco` / `mujoco-mjx` | 4.1.0 |
| `playground` (MuJoCo Playground) | **0.2.0** |
| `brax` | 0.14.2 |
| `flax` | 0.12.12 |
| `warp-lang` (Phase 1 only) | 1.20.0 |

> **Use `playground==0.2.0`.** Version 1.x removed the `registry` API this code uses.

### Phase 1: training (GPU, optional)

The trained policies are already in `checkpoints/`, so you can skip this step.
1. Upload `notebooks/01_quadruped_go1_train_kaggle.ipynb` to [Kaggle](https://www.kaggle.com/), with a GPU accelerator and internet on.
2. Run it with *Save & Run All*. It trains both policies (≈ 1 h each) and saves checkpoints, logs, plots and videos.
3. Download the output and copy `checkpoints/`, `results/phase1/`, `plots/phase1/` and `videos/phase1/` into the repo.

### Phases 2–6: everything else (CPU, local)

```bash
git clone https://github.com/<your-username>/quadruped-ppo-astar.git
cd quadruped-ppo-astar
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-local.txt
```

Open the notebooks in `notebooks/` (VS Code or Jupyter) and run them **in order, 02 → 06**. Each notebook reads the
outputs of the earlier phases and writes its own:

| Output | Folder |
|---|---|
| Tables, JSON, grids, scenes, paths, logs | `results/phaseN/` |
| Plots | `plots/phaseN/` |
| Videos | `videos/phaseN/` |

All results are already in the repo, so any notebook can also be run on its own.

Phase 4 runs in under a minute. Phase 6 is the longest: use `QUICK = True` for a 3-pair test first.
With `RESUME = True`, it reuses the saved runs and only redoes the analysis.

---

## Repository structure

```
quadruped-ppo-astar/
├── notebooks/        01–06, one notebook per phase
├── src/
│   ├── planner.py    occupancy grid, clearance cost, A*, smoothing, resampling
│   └── navigation.py path follower, footprint geometry, batched runs, metrics
├── checkpoints/      trained policies: go1_baseline_s0, go1_trot_s0
├── results/          phase1–phase6: training logs, tables (CSV), JSON, grids, scenes, paths
├── plots/            phase1–phase6
├── gifs/             phase1, phase2, phase5
├── videos/           phase1, phase2, phase5
├── requirements-train.txt   Kaggle environment (Phase 1)
└── requirements-local.txt   local CPU environment (Phases 2–6)
```

---

## Limitations and next steps

- **Feet-only collisions.** The Playground Go1 model only collides through its feet, so in the simulator the trunk can pass through obstacles. Collisions are therefore checked geometrically, with a 0.6 m × 0.3 m footprint. In a wall test, the feet were blocked correctly, but the robot fell after ~5 s.
- **Known map, no perception.** The planner gets the true occupancy grid. There are no sensors, no SLAM and no replanning around unexpected obstacles.
- **Flat terrain, simulation only.** There is no terrain randomisation and no sim-to-real transfer.
- **One seed per policy.** The trot-vs-baseline gait comparison uses a single training seed. More seeds would make the Phase 2 differences statistically solid.
- **Conservative follower.** With turn-dependent slow-down, the mean speed stays well below the cruise speed.

Next steps would be:
- simulated LiDAR or depth sensing with an occupancy-grid update and online replanning,
- a full-body collision model,
- rough-terrain training,
- several seeds per reward variant,
- comparing the follower with an MPC tracker.

---

## Credits

- **MuJoCo Playground**: Go1 environment and base reward. Zakka et al., 2025. [github.com/google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground) (Apache 2.0).
- **MuJoCo Menagerie**: Unitree Go1 model. [github.com/google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie).
- **Brax**: PPO implementation. [github.com/google/brax](https://github.com/google/brax).
- **Reward terms** for joint acceleration, base height and trot symmetry: Stasica et al., 2025, [arXiv:2510.13488](https://arxiv.org/abs/2510.13488).

**AI assistance.** Much of the code in this project was written with an AI assistant (Claude). I set the project
goals and design choices, ran all training and experiments, and checked the results reported here.

## License

[MIT](LICENSE) © Erwin Rafael Novicio
