# TravNav: End-to-End Vision-Based NN Model for Autonomous Navigation

TravNav adds an explicit traversability map to NoMaD.
The map enters the Transformer as extra tokens.
A frozen DINOv2 teacher supervises the map.

This repository holds the code, the simulation setup, and the logs for the paper.

Author: Akshat Venkatesh Habib, Umeå University, Sweden.

![TravNav architecture](figures/travnav_architecture.png)

## Research question

How can a traversability map, given to a Transformer as tokens, change indoor goal-reaching success and obstacle avoidance compared to NoMaD?

Hypothesis H1: traversability tokens raise goal-reaching success and lower collisions.

## Method

Input: six RGB context frames and one goal image. Frame size is 96 x 96.

Token count:

$$N_{\text{tokens}} = \underbrace{6}_{\text{observation}} + \underbrace{4}_{\text{traversability}} + \underbrace{1}_{\text{goal}} = 11$$

Pipeline:

1. Two EfficientNet-B0 encoders make observation tokens and one goal token.
2. A decoder $D$ maps the S8, S16 and S32 features of the current frame to a map $\hat{T}_t \in \mathbb{R}^{1 \times 64 \times 64}$.
3. A tokenizer turns $\hat{T}_t$ into four tokens in $\mathbb{R}^{4 \times 256}$.
4. A 4-layer, 4-head Transformer fuses the 11 tokens. Average pooling gives $c_t \in \mathbb{R}^{256}$.
5. A 1D conditional U-Net runs $K = 20$ diffusion steps. It outputs eight waypoints $\mathbf{a}_t^0 \in \mathbb{R}^{8 \times 4}$.
6. A distance head $f_d$ predicts the distance to the goal in timesteps.

Training loss:

$$\mathcal{L} = \mathcal{L}_{\text{diff}} + \lambda_d \mathcal{L}_{\text{dist}} + \lambda_T \mathcal{L}_{\text{distil}}$$

$$\mathcal{L}_{\text{distil}} = \lVert \hat{T}_t - T_t^{\text{teacher}} \rVert_1$$

Optimizer: AdamW. Learning rate: $10^{-4}$. Batch size: 256. Planned epochs: 30.
Trained epochs: 11 (about 23,000 steps). Training stopped early because of limited time.

## Repository layout

```text
TravNav/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/
│   ├── travnav.yaml
│   └── nomad_baseline.yaml
├── travnav/
│   ├── models/
│   ├── data/
│   └── losses.py
├── scripts/
│   ├── make_teacher_maps.py
│   ├── pretrain_decoder.py
│   ├── train.py
│   └── eval_offline.py
├── simulation/
│   ├── assets/
│   ├── corridor_configs/
│   ├── map_generator.py
│   └── run_corridor.py
├── results/
│   ├── simulation/
│   │   ├── nomad/
│   │   └── travnav/
│   ├── real_world/
│   └── training/
│       ├── logs/
│       └── curves/
├── figures/
└── docs/
```

| Folder        | Content                                                               |
| ------------- | --------------------------------------------------------------------- |
| `configs/`    | Hyper-parameters for TravNav and the NoMaD baseline.                  |
| `travnav/`    | Model code: encoders, map decoder, tokenizer, Transformer, diffusion. |
| `scripts/`    | Entry points for the three training stages and offline evaluation.    |
| `simulation/` | MuJoCo corridor, map generator, and the 13 configurations.            |
| `results/`    | Raw logs for simulation, real-world trials, and training.             |
| `figures/`    | Figures used in the paper.                                            |

## Branches

| Branch                | Content                                      |
| --------------------- | -------------------------------------------- |
| `main`                | Final merged code, results, and this README. |
| `travnav`             | Training code history.                       |
| `baseline_evaluation` | Corridor test run history.                   |

## Setup

```bash
git clone https://github.com/AkshatVH/TravNav.git
cd TravNav
pip install -r requirements.txt
```

Exact package versions are in `requirements.txt`.

## Data

Training uses the GNM data mixture. It has nine datasets and 70 hours.
Six robot platforms are included.
Split: 80 % train, 10 % validation, 10 % test.
Offline test metrics use the GoStanford test split.

This repository does not contain the raw datasets. See the GNM paper for download details.

## Training

Stage 1. Save the $64 \times 64$ DINOv2 teacher maps for every training frame.

Stage 2. Pretrain the decoder $D$ by distillation. The Transformer and action heads stay frozen.

Stage 3. Train all parts together with $\mathcal{L}$.

```bash
python scripts/make_teacher_maps.py --config configs/travnav.yaml
python scripts/pretrain_decoder.py --config configs/travnav.yaml
python scripts/train.py --config configs/travnav.yaml
```

Offline evaluation on the GoStanford test split:

```bash
python scripts/eval_offline.py --config configs/travnav.yaml
```

## Simulation benchmark

Simulator: MuJoCo. Robot: TurtleBot3 Waffle Pi.
Map: cluttered corridor. The robot starts at the bottom. A yellow line marks the goal.

Two parameters set the difficulty:

- Gap $g \in \{1.0, 0.8, 0.6\}$ m.
- Shift $s \in \{0.5, 0.6, 0.8, 1.0, 1.2\}$ m.

Total: 13 configurations. The map seed is 0. Each configuration runs once per model.

Success rule: the robot reaches the goal line within 400 steps.

Logged per run: success, steps, distance, objects hit, minimum clearance, collision episodes.

```bash
python simulation/run_corridor.py --model travnav --gap 1.0 --shift 0.5
python simulation/run_corridor.py --model nomad --gap 1.0 --shift 0.5
```

The NoMaD baseline uses the public pretrained checkpoint. It runs in exploration mode. It is not retrained.

![Corridor layouts](figures/Map_varying.png)

## Results

### Simulation

NoMaD reaches the goal in 4 of 13 runs.
TravNav reaches the goal in 2 of 13 runs.

| Gap (m) | Shift (m) | NoMaD goal | NoMaD coll. | TravNav goal | TravNav coll. |
| ------- | --------- | ---------- | ----------- | ------------ | ------------- |
| 1.0     | 0.5       | No         | 2           | Yes          | 1             |
| 1.0     | 0.6       | No         | 3           | No           | 1             |
| 1.0     | 0.8       | Yes        | 0           | No           | 3             |
| 1.0     | 1.0       | Yes        | 0           | Yes          | 0             |
| 1.0     | 1.2       | No         | 1           | No           | 2             |
| 0.8     | 0.5       | Yes        | 0           | No           | 4             |
| 0.8     | 0.8       | Yes        | 0           | No           | 1             |
| 0.8     | 1.0       | No         | 8           | No           | 3             |
| 0.8     | 1.2       | No         | 8           | No           | 2             |
| 0.6     | 0.5       | No         | 1           | No           | 4             |
| 0.6     | 0.8       | No         | 1           | No           | 1             |
| 0.6     | 1.0       | No         | 1           | No           | 1             |
| 0.6     | 1.2       | No         | 1           | No           | 1             |

Summary:

- TravNav reaches the goal at gap 1.0 m and shift 0.5 m. NoMaD fails there.
- TravNav touches fewer objects in four configurations.
- TravNav travels 6.94, 4.67 and 4.74 m at gap 0.6 m in three runs. NoMaD travels 3.4 to 3.9 m.
- TravNav fails in three configurations where NoMaD succeeds.
- H1 is not supported for success rate. One run per configuration gives no confidence interval.

Raw logs: `results/simulation/`.

### Training

| Test metric (GoStanford) | Epoch 0 | Best (epoch) | Epoch 10 |
| ------------------------ | ------- | ------------ | -------- |
| gc action loss           | 2.79    | 1.81 (4, 8)  | 1.93     |
| uc action loss           | 3.08    | 2.39 (6)     | 2.49     |
| gc dist. loss            | 17.8    | 11.4 (6)     | 12.1     |
| gc cos. sim.             | 0.932   | 0.954 (8)    | 0.933    |
| uc cos. sim.             | 0.930   | 0.938 (3)    | 0.929    |
| Map L1                   | 0.0517  | 0.0481 (8)   | 0.0521   |

gc: goal conditioned. uc: unconditioned.

The map L1 stays near 0.05. An all-zero map gives about 0.11.
The model is not fully converged.

Logs and curves: `results/training/`.

![Student and teacher maps](figures/train_e010_s001000.png)

### Real world

Robots: TurtleBot3 Waffle Pi and Pepper.
Scenarios: static obstacles, and static plus dynamic obstacles.
Each model runs 10 trials per robot and scenario.
Both models failed on Pepper. The cause is the new embodiment.

The results table is in the paper. Trial logs: `results/real_world/`.

## Limitations

- The model does not know the size of the robot body. It can avoid an obstacle in the image and still collide.
- The simulation has 13 configurations with one run each.
- The map is strongest near the robot base. It has little depth.
- The input size is 96 x 96. This limits the map detail.
- Training stopped at 11 of 30 epochs.

## Ethics

Real-world tests include a person who crosses the robot path. All tests ran in isolation at low speed.
The robot camera can record people. Frames are not stored.

## Citation

```bibtex
@misc{habib2026travnav,
  author = {Habib, Akshat Venkatesh},
  title  = {TravNav: End-to-End Vision-Based NN Model for Autonomous Navigation},
  year   = {2026},
  url    = {https://github.com/AkshatVH/TravNav.git}
}
```

## Acknowledgements

This work builds on NoMaD, GNM, ViNT, SwarmDiffusion and DINOv2.
