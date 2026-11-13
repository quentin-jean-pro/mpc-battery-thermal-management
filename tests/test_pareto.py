import numpy as np
from src.optimization.pareto_analyzer import is_dominated, compute_pareto_front, compute_hypervolume_2d

def test_dominance_criteria():
    p1 = np.array([10.0, 35.0])
    p2 = np.array([8.0, 32.0])  # Dominates p1 on both objectives
    p3 = np.array([12.0, 30.0]) # Trade-off, does not dominate p1

    assert is_dominated(p1, p2) is True
    assert is_dominated(p1, p3) is False

def test_pareto_front_extraction():
    pts = np.array([
        [10.0, 30.0], # Non-dominated
        [5.0, 40.0],  # Non-dominated
        [12.0, 35.0], # Dominated by [10, 30]
        [8.0, 32.0],  # Non-dominated
    ])
    mask = compute_pareto_front(pts)
    assert mask[0] is True or mask[0] == True
    assert mask[1] is True or mask[1] == True
    assert mask[2] is False or mask[2] == False

def test_hypervolume_calculation():
    front = np.array([
        [2.0, 4.0],
        [4.0, 2.0]
    ])
    ref = np.array([5.0, 5.0])
    hv = compute_hypervolume_2d(front, ref)
    assert hv > 0.0

