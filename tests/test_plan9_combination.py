import unittest
import numpy as np
import torch
import run_adaptive_combination as combination

class CombinationTest(unittest.TestCase):
    def data(self):
        a = torch.arange(1., 21., dtype=torch.float64)
        b = torch.sin(a)
        x = torch.stack([a, a, b], 1)
        y = (2*a - 3*b + torch.cos(a)*.1).unsqueeze(1)
        return x, y, x[[3, 9, 15]]

    def test_redundant_prefix_does_not_drop_independent_last_column(self):
        x, y, p = self.data()
        selected, _, _ = combination.remove_linearly_dependent_cols(x, p)
        self.assertEqual(torch.linalg.matrix_rank(selected), torch.linalg.matrix_rank(x))

    def test_redundant_rows_are_still_regression_observations(self):
        x, y, p = self.data()
        selected, targets, _, rows = combination.remove_linearly_dependent_rows(x, y, p)
        torch.testing.assert_close(selected, x)
        torch.testing.assert_close(targets, y)
        self.assertEqual(rows, list(range(len(x))))

    def test_solver_matches_independent_numpy_reference(self):
        x, y, p = self.data()
        for a in (x, x[:, [0, 2]], torch.zeros_like(x), x[:2]):
            targets = y[:len(a)]
            pred_x = a[[0, -1]]
            expected = pred_x.numpy() @ np.linalg.lstsq(a.numpy(), targets.numpy(), rcond=1e-10)[0]
            prediction, info = combination.fit_least_squares(a, targets, pred_x, tol=1e-10)
            np.testing.assert_allclose(prediction.numpy(), expected, rtol=1e-8, atol=1e-8)
            self.assertEqual(info["samples"], len(a))
            self.assertEqual(info["rank"], int(np.linalg.matrix_rank(a.numpy(), tol=1e-10)))

if __name__ == "__main__":
    unittest.main()

