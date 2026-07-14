import random

def fill_matrix(rows, cols, value):
    """
    Fill a matrix with a value
    """
    return [[value for _ in range(cols)] for _ in range(rows)]

def one_matrix(rows, cols):
    """
    Generate a one matrix of size rows x cols
    """
    return fill_matrix(rows, cols, 1)

def zero_matrix(rows, cols):
    """
    Generate a zero matrix of size rows x cols
    """
    return fill_matrix(rows, cols, 0)


def random_matrix(rows, cols):
    """
    Generate a random matrix of size rows x cols with values between 0 and 1
    """
    output = zero_matrix(rows, cols)
    for i in range(rows):
        for j in range(cols):
            output[i][j] = random.uniform(0, 1)
    return output


def add_matrices(matrix1, matrix2):
    """
    Add two matrices
    """
    if len(matrix1) != len(matrix2) or len(matrix1[0]) != len(matrix2[0]):
        raise ValueError("Matrices must have the same dimensions")
    output = zero_matrix(len(matrix1), len(matrix1[0]))
    for i in range(len(matrix1)):
        for j in range(len(matrix1[0])):
            output[i][j] = matrix1[i][j] + matrix2[i][j]
    return output

def subtract_matrices(matrix1, matrix2):
    """
    Subtract two matrices
    """
    if len(matrix1) != len(matrix2) or len(matrix1[0]) != len(matrix2[0]):
        raise ValueError("Matrices must have the same dimensions")
    output = zero_matrix(len(matrix1), len(matrix1[0]))
    for i in range(len(matrix1)):
        for j in range(len(matrix1[0])):
            output[i][j] = matrix1[i][j] - matrix2[i][j]
    return output

def multiply_matrices(matrix1, matrix2):
    """
    Multiply two matrices
    """
    if len(matrix1[0]) != len(matrix2):
        raise ValueError("Number of columns in matrix1 must match number of rows in matrix2")
    output = zero_matrix(len(matrix1), len(matrix2[0]))
    for i in range(len(matrix1)):
        for j in range(len(matrix2[0])):
            for k in range(len(matrix2)):
                output[i][j] += matrix1[i][k] * matrix2[k][j]
    return output

def elementwise_multiply_matrices(matrix1, matrix2):
    """
    Elementwise multiply two matrices
    """
    if len(matrix1) != len(matrix2) or len(matrix1[0]) != len(matrix2[0]):
        raise ValueError("Matrices must have the same dimensions")
    output = zero_matrix(len(matrix1), len(matrix1[0]))
    for i in range(len(matrix1)):
        for j in range(len(matrix1[0])):
            output[i][j] = matrix1[i][j] * matrix2[i][j]
    return output

def multiply_matrix_by_scalar(matrix, scalar):
    """
    Multiply every element of a matrix by a scalar (int or float)
    """
    output = zero_matrix(len(matrix), len(matrix[0]))
    for i in range(len(matrix)):
        for j in range(len(matrix[0])):
            output[i][j] = matrix[i][j] * scalar
    return output


def transpose_matrix(matrix):
    """
    Transpose a matrix
    """
    output = zero_matrix(len(matrix[0]), len(matrix))
    for i in range(len(matrix)):
        for j in range(len(matrix[0])):
            output[j][i] = matrix[i][j]
    return output

def identity_matrix(rows, cols):
    """
    Generate an identity matrix of size rows x cols
    """
    output = zero_matrix(rows, cols)
    for i in range(rows):
        for j in range(cols):
            if i == j:
                output[i][j] = 1
    return output

def apply_function_to_matrix(matrix, function):
    """
    Apply a function to a matrix
    """
    output = zero_matrix(len(matrix), len(matrix[0]))
    for i in range(len(matrix)):
        for j in range(len(matrix[0])):
            output[i][j] = function(matrix[i][j])
    return output

def shape_matrix(matrix):
    """
    Get the shape of a matrix
    """
    return len(matrix), len(matrix[0])

def mean_squared_error(target, output):
    """
    Calculate the mean squared error between two matrices
    """
    error = subtract_matrices(target, output)
    sum = 0
    for i in range(len(error)):
        for j in range(len(error[0])):
            sum += error[i][j] ** 2
    mse = sum / (len(error) * len(error[0]))
    return error, mse