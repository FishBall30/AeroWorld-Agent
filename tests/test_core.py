"""Small synthetic instances, no saved trajectories or checkpoints."""
import numpy as np
import pytest

from agents.envelope import KNOTS, log2_env, log2_env_upper
from agents.verification_examples import examples
from agents.z3_verifier import verify
from downstream_mpc.qos import _airtime_project
from eval_suite.statistical_audit import signed_tests


def test_rational_envelope_brackets_dyadic_endpoints_and_midpoints():
    knots = np.array([float(k.x) for k in KNOTS])
    x = np.r_[knots, (knots[1:] + knots[:-1]) / 2]
    y = np.log2(1 + x)
    assert np.all(log2_env(x) <= y) and np.all(y <= log2_env_upper(x))


@pytest.mark.parametrize("name", list(examples()))
def test_solver_rejects_semantic_mutants(name):
    assert verify(examples()[name]).passed == (name == "control")


def test_shared_airtime_is_per_transmitter_and_per_band():
    service, _ = _airtime_project(np.array([0, 0, 0, 1]), np.array([0, 0, 1, 0]),
                                  np.ones(4), np.ones(4), 2)
    np.testing.assert_array_equal(service, [.5, .5, 1., 1.])


def test_paired_ties_and_family_size():
    data = signed_tests({"tie": [0, 0, 0], "same_sign": [1, 1, 1, 1]})
    assert data["tie"]["exact"] == "1"
    assert data["same_sign"]["holm_exact"] == "1/4"
