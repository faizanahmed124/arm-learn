# ArmLearn

A 2-link robot arm that **learns its own inverse kinematics** with a neural network written from scratch in NumPy, then uses that learned model to **warm-start a classical Jacobian solver**, cutting the iterations it needs by more than 20x.

No PyTorch, no TensorFlow, no ROS, no GPU. Just Python, NumPy and Matplotlib.

![Arm drawing a heart](assets/heart.gif)

## The problem

*Forward* kinematics is easy: given joint angles, compute where the hand ends up. *Inverse* kinematics (IK) is the real robotics problem: given where you want the hand, find the joint angles. For a 2-link arm there is a closed-form answer, but for real arms with 6+ joints you usually need iterative numeric solvers, which are slow and sensitive to the starting guess.

ArmLearn shows how machine learning can help:

1. **Generate data** by sampling random joint angles and computing the hand position with forward kinematics (free, perfect labels).
2. **Train an MLP** to map hand position → joint angles (`2 → 128 → 128 → 2`, tanh, Adam, hand-written backprop).
3. **Refine** the network's guess with damped-least-squares IK using the arm's Jacobian, so the final answer is exact.

## Results

![Comparison](assets/comparison.png)

| Metric | Value |
|---|---|
| Raw network error (no refinement) | mean 2.4 cm, max 8.1 cm on a 1.8 m reach arm |
| Heart drawing, tracking error | mean 2.1 cm |
| Numeric IK iterations, cold start (rest pose) | 42.9 |
| Numeric IK iterations, NN warm start | **1.9** |

The network alone is good enough to draw recognisable shapes. Combined with the Jacobian solver, it converges to 0.1 mm accuracy in about 2 iterations instead of about 43.

## What's inside

| File | What it does |
|---|---|
| `armlearn/kinematics.py` | Forward kinematics, analytic IK, Jacobian, damped-least-squares IK |
| `armlearn/nn.py` | MLP with backpropagation and Adam optimiser in pure NumPy |
| `armlearn/learned_ik.py` | Dataset generation, training and prediction for the learned IK |
| `run_demo.py` | Trains the model and writes the GIF and comparison figure |
| `tests/` | Finite-difference Jacobian check, IK round-trips, MLP and learned-IK accuracy |

## Quick start

```bash
git clone https://github.com/faizanahmed124/armlearn.git
cd armlearn
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python run_demo.py     # trains the network, writes assets/heart.gif and assets/comparison.png
pytest                 # run the tests
```

## Design notes

- **Unique solutions:** joint limits (`q1 ∈ [-90°, 180°]`, `q2 ∈ [6°, 174°]`) fix the elbow side, so every reachable point has exactly one IK solution. Without this, a network trained with MSE would average the two elbow solutions and produce a wrong answer.
- **Honest evaluation:** error is measured in end-effector space (run the predicted angles through forward kinematics), not just joint-angle MSE.
- **Known limitation:** the raw network is least accurate near the edge of the workspace, as the error map shows. That is exactly where the Jacobian refinement step helps most.

## Roadmap

- [ ] 3-link arm with redundancy (infinitely many IK solutions, needs a mixture-density network)
- [ ] Obstacle avoidance in joint space
- [ ] Physics simulation (PyBullet) with a real 6-DOF arm
- [ ] Compare against a PyTorch implementation

## License

MIT
# arm-learn
