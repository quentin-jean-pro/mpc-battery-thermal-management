from typing import List, Dict, Any, Tuple
import numpy as np

def is_dominated(p1: np.ndarray, p2: np.ndarray) -> bool:
    """
    Checks if point p1 is dominated by point p2 in a minimization context.
    p2 dominates p1 if p2 <= p1 for all objectives and p2 < p1 for at least one.
    """
    return bool(np.all(p2 <= p1) and np.any(p2 < p1))

def compute_pareto_front(points: np.ndarray) -> np.ndarray:
    """
    Identifies the non-dominated Pareto frontier points from a set of candidate solutions.
    Input: points of shape (M, num_objectives), all to be minimized.
    Returns boolean mask of shape (M,) where True indicates Pareto optimality.
    """
    num_points = points.shape[0]
    is_pareto = np.ones(num_points, dtype=bool)

    for i in range(num_points):
        if not is_pareto[i]:
            continue
        for j in range(num_points):
            if i != j and is_pareto[j]:
                if is_dominated(points[i], points[j]):
                    is_pareto[i] = False
                    break

    return is_pareto

def compute_hypervolume_2d(pareto_front: np.ndarray, reference_point: np.ndarray) -> float:
    """
    Computes the 2D Hypervolume indicator between the non-dominated front and a reference point.
    A higher hypervolume indicates better convergence and diversity of the Pareto front.
    """
    if len(pareto_front) == 0:
        return 0.0

    # Filter out points that exceed reference point
    valid_mask = np.all(pareto_front <= reference_point, axis=1)
    pts = pareto_front[valid_mask]
    if len(pts) == 0:
        return 0.0

    # Sort by first objective ascending
    sorted_pts = pts[np.argsort(pts[:, 0])]

    hv = 0.0
    current_y = reference_point[1]

    for pt in sorted_pts:
        width = reference_point[0] - pt[0]
        height = current_y - pt[1]
        if height > 0:
            hv += width * height
            current_y = pt[1]

    return float(hv)

