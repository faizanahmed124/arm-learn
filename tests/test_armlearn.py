import numpy as np
import pytest

from armlearn import Arm2Link, LearnedIK, MLP


def test_fk_known_pose():
    arm = Arm2Link(1.0, 1.0)
    assert np.allclose(arm.fk(np.array([0.0, 0.0])), [2.0, 0.0])
    assert np.allclose(arm.fk(np.array([np.pi / 2, 0.0])), [0.0, 2.0], atol=1e-9)


def test_analytic_ik_roundtrip():
    arm = Arm2Link()
    rng = np.random.default_rng(1)
    for q in arm.sample_configs(100, rng):
        p = arm.fk(q)
        q_hat = arm.ik_analytic(p)
        assert np.allclose(arm.fk(q_hat), p, atol=1e-9)
        assert np.allclose(q_hat, q, atol=1e-6)  # unique within joint limits


def test_unreachable_target():
    assert Arm2Link().ik_analytic(np.array([5.0, 5.0])) is None


def test_jacobian_matches_finite_difference():
    arm = Arm2Link()
    q = np.array([0.4, 1.1])
    J = arm.jacobian(q)
    eps = 1e-6
    for j in range(2):
        dq = np.zeros(2); dq[j] = eps
        assert np.allclose(J[:, j], (arm.fk(q + dq) - arm.fk(q - dq)) / (2 * eps), atol=1e-6)


def test_numeric_ik_converges():
    arm = Arm2Link()
    p = np.array([0.5, 1.0])
    q, iters = arm.ik_numeric(p, np.array([0.3, 1.0]))
    assert np.linalg.norm(arm.fk(q) - p) < 1e-4 and iters < 200


def test_mlp_learns_simple_function():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (2000, 1))
    net = MLP([1, 32, 1], seed=0, lr=5e-3)
    losses = net.fit(x, np.sin(3 * x), epochs=150)
    assert losses[-1] < losses[0] * 0.1


@pytest.fixture(scope="module")
def trained():
    arm = Arm2Link()
    ik = LearnedIK(arm)
    ik.train(n_samples=15000, epochs=40)
    return arm, ik


def test_learned_ik_is_accurate(trained):
    arm, ik = trained
    q = arm.sample_configs(500, np.random.default_rng(99))
    assert ik.error(arm.fk(q)).mean() < 0.05


def test_nn_warm_start_needs_fewer_iterations(trained):
    arm, ik = trained
    rng = np.random.default_rng(5)
    targets = arm.fk(arm.sample_configs(100, rng))
    rest = np.array([0.0, 1.5])
    cold = np.mean([arm.ik_numeric(p, rest)[1] for p in targets])
    warm = np.mean([arm.ik_numeric(p, ik.predict(p))[1] for p in targets])
    assert warm < cold
