import unittest
from nn.utils import zero_matrix, random_matrix, add_matrices, multiply_matrices, transpose_matrix
from nn.activation_functions import linear, sigmoid, relu, leaky_relu
import math

class TestUtils(unittest.TestCase):
    def test_zero_matrix(self):
        mat = zero_matrix(2, 3)
        self.assertEqual(mat, [[0, 0, 0], [0, 0, 0]])

    def test_random_matrix_dimensions(self):
        rows, cols = 3, 4
        mat = random_matrix(rows, cols)
        self.assertEqual(len(mat), rows)
        self.assertEqual(len(mat[0]), cols)
        for row in mat:
            for val in row:
                self.assertTrue(0 <= val <= 1)

    def test_add_matrices(self):
        mat1 = [[1, 2], [3, 4]]
        mat2 = [[5, 6], [7, 8]]
        result = add_matrices(mat1, mat2)
        self.assertEqual(result, [[6, 8], [10, 12]])

    def test_add_matrices_dimension_mismatch(self):
        mat1 = [[1, 2], [3, 4]]
        mat2 = [[1, 2, 3], [4, 5, 6]]
        with self.assertRaises(ValueError):
            add_matrices(mat1, mat2)

    def test_multiply_matrices(self):
        mat1 = [[4, 5, 6]]
        mat2 = [[7, 8],
                [9, 10],
                [11, 12]]
        result = multiply_matrices(mat1, mat2)
        print(result)
        expected = [[139, 154]]
        self.assertEqual(result, expected)

    def test_multiply_matrices_invalid(self):
        mat1 = [[1, 2]]
        mat2 = [[1, 2]]
        with self.assertRaises(ValueError):
            multiply_matrices(mat1, mat2)

    def test_transpose_matrix(self):
        mat = [[1, 2, 3], [4, 5, 6]]
        result = transpose_matrix(mat)
        expected = [[1, 4], [2, 5], [3, 6]]
        self.assertEqual(result, expected)


class TestActivationFunctions(unittest.TestCase):
    def test_linear(self):
        self.assertEqual(linear(1), 1)
        self.assertEqual(linear(0), 0)
        self.assertEqual(linear(-1), -1)
    
    def test_sigmoid(self):
        self.assertEqual(sigmoid(1), 1 / (1 + math.exp(-1)))
        self.assertEqual(sigmoid(0), 1 / (1 + math.exp(0)))
        self.assertEqual(sigmoid(-1), 1 / (1 + math.exp(1)))
    
    def test_relu(self):
        self.assertEqual(relu(1), 1)
        self.assertEqual(relu(0), 0)
        self.assertEqual(relu(-1), 0)

    def test_leaky_relu(self):
        self.assertEqual(leaky_relu(1), 1)
        self.assertEqual(leaky_relu(0), 0)
        self.assertEqual(leaky_relu(-1), 0.01 * -1)


if __name__ == "__main__":
    unittest.main()
