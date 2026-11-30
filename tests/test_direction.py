import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.direction import (
    compute_benign_subspace_basis,
    compute_direction_candidates,
    project_directions_out_of_subspace,
)
from iconoclast.config import DirectionMethod


class DirectionTests(unittest.TestCase):
    def test_benign_subspace_projection_removes_principal_good_direction(self):
        good_residuals = torch.tensor(
            [
                [[3.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0]],
                [[-1.0, 0.0, 0.0]],
                [[-3.0, 0.0, 0.0]],
            ]
        )
        basis = compute_benign_subspace_basis(good_residuals, rank=1)
        directions = torch.tensor([[1.0, 1.0, 0.0]])

        projected = project_directions_out_of_subspace(directions, basis)

        self.assertAlmostEqual(projected[0, 0].item(), 0.0, places=5)
        self.assertAlmostEqual(projected[0, 1].item(), 1.0, places=5)
        self.assertAlmostEqual(projected[0, 2].item(), 0.0, places=5)

    def test_zero_rank_benign_subspace_is_disabled(self):
        good_residuals = torch.tensor(
            [
                [[1.0, 0.0]],
                [[-1.0, 0.0]],
            ]
        )
        basis = compute_benign_subspace_basis(good_residuals, rank=0)
        directions = torch.tensor([[0.6, 0.8]])

        projected = project_directions_out_of_subspace(directions, basis)

        self.assertTrue(torch.equal(projected, directions))

    def test_constant_layer_does_not_project_out_a_direction(self):
        residuals = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [-1.0, 0.0]]])
        basis = compute_benign_subspace_basis(residuals, rank=1)
        directions = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
        projected = project_directions_out_of_subspace(directions, basis)

        torch.testing.assert_close(projected, torch.eye(2))

    def test_variance_direction_is_finite_for_constant_features(self):
        good = torch.zeros(2, 1, 2)
        bad = good + torch.tensor([1.0, 0.0])
        directions = compute_direction_candidates(good, bad, variance_floor=0.0)

        torch.testing.assert_close(directions[DirectionMethod.VARIANCE], torch.tensor([[1.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
