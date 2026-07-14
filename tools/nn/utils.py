import random
import matplotlib.pyplot as plt
import math

def show_matrix(input, show_values=False):
    for i in range(len(input)):
        plt.figure()
        plt.imshow(input[i],  cmap='viridis', interpolation='none')

        if show_values:
            for j in range(len(input[i])):
                for k in range(len(input[i][j])):
                    plt.text(k, j, f"{input[i][j][k]:.2f}", ha='center', va='center', color='white')
    plt.show()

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
            output[i][j] = random.uniform(-1, 1)
    return output


def he_matrix(rows, cols, fan_in=None):
    """
    He / Kaiming normal initialization: N(0, sqrt(2 / fan_in)).
    Designed for layers followed by ReLU.
    Defaults fan_in to rows (FcLayer weight layout: input_size x output_size).
    """
    if fan_in is None:
        fan_in = rows
    if fan_in <= 0:
        raise ValueError("fan_in must be positive")
    std = math.sqrt(2.0 / fan_in)
    output = zero_matrix(rows, cols)
    for i in range(rows):
        for j in range(cols):
            output[i][j] = random.gauss(0.0, std)
    return output


def adam_update_matrix(
    param,
    grad,
    m,
    v,
    t: int,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
):
    """
    Adam update with this project's SGD sign convention: param += lr * direction.

    ``grad`` is the same delta used by vanilla SGD (``target - output`` convention).
    Returns ``(new_param, new_m, new_v)``.
    """
    rows = len(param)
    cols = len(param[0])
    new_m = zero_matrix(rows, cols)
    new_v = zero_matrix(rows, cols)
    new_param = zero_matrix(rows, cols)
    bc1 = 1.0 - (beta1 ** t)
    bc2 = 1.0 - (beta2 ** t)
    for i in range(rows):
        for j in range(cols):
            g = grad[i][j]
            new_m[i][j] = beta1 * m[i][j] + (1.0 - beta1) * g
            new_v[i][j] = beta2 * v[i][j] + (1.0 - beta2) * (g * g)
            m_hat = new_m[i][j] / bc1
            v_hat = new_v[i][j] / bc2
            new_param[i][j] = param[i][j] + lr * m_hat / (math.sqrt(v_hat) + eps)
    return new_param, new_m, new_v


def rotate_matrix_180(matrix):
    """
    """
    sh = shape(matrix)
    out = []
    for i in range(len(matrix)):
        out.append([])
        for j in range(len(matrix[0])):
            out[i].append(matrix[sh[0] - i - 1][sh[1] - j - 1])
    return out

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
        raise ValueError("Number of columns in matrix1({}) must match number of rows in matrix2({})".format(shape(matrix1[0]), shape(matrix2)))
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

def apply_function_to_matrix(input, function):
    """
    Apply a function to a matrix
    """
    if type(input) == list:
        for i in range(len(input)):
            input[i] = apply_function_to_matrix(input[i], function)
    else:
        input = function(input)

    return input

def shape_matrix(matrix):
    """
    Get the shape of a matrix
    """
    return len(matrix), len(matrix[0])

def flat_2d(matrix):
    """
    make input 3D matrix a flat 2D
    """
    input_shape = shape(matrix)
    out = [[]]
    for i in range(input_shape[0]):
        for j in range(input_shape[1]):
            for k in range(input_shape[2]):
                out[0].append(matrix[i][j][k])
    return out

def reshape(matrix, shape):
    """
    rehsape input matrix to target shape, 2D -> 3D
    """
    # matrix[0][(i * shape[1]) + (j * shape[2]) + k]
    out = []
    mat_element_index = 0
    for i in range(shape[0]):
        out.append([])
        for j in range(shape[1]):
            out[i].append([])
            for k in range(shape[2]):
                out[i][j].append(matrix[0][mat_element_index])
                mat_element_index += 1

    return out

def mean_squared_error(target, output):
    """
    Calculate the mean squared error between two matrices
    """
    error = subtract_matrices(target, output)
    sum = 0
    element_count = 0
    for i in range(len(error)):
        for j in range(len(error[0])):
            sum += error[i][j] ** 2
            element_count += 1
    mse = sum / element_count
    return error, mse

def mean_absolute_error(target, output):
    """
    Calculate the mean absolute error between two matrices
    """
    error = subtract_matrices(target, output)
    sum = 0
    element_count = 0
    for i in range(len(error)):
        for j in range(len(error[0])):
            sum += abs(error[i][j])
            element_count += 1
    mae = sum / element_count
    return error, mae

def softmax_cross_entropy_error(target, output, eps: float = 1e-12):
    """
    Cross-entropy loss for probabilities ``output`` vs one-hot ``target``,
    plus the gradient signal w.r.t. logits for use after softmax (fused with this loss).

    Returns ``(error, loss)`` where ``error`` has the same shape as ``target`` /
    ``output`` (1 x K). This matches the project's convention for ``FcLayer.backward``:
    use ``error`` directly when softmax is the activation (no extra Jacobian multiply).

    Convention: ``error = subtract_matrices(target, output)`` (same structural role as
    ``target - output`` for MSE before multiplying by σ'(z)).
    """
    ce_sum = 0.0
    for i in range(len(target)):
        for j in range(len(target[0])):
            p = output[i][j]
            if not math.isfinite(p):
                p = eps
            if p < eps:
                p = eps
            elif p > 1.0 - eps:
                p = 1.0 - eps
            ce_sum += target[i][j] * math.log(p)
    loss = -ce_sum
    error = subtract_matrices(target, output)
    return error, loss

def shape(input):
    # _shape = ()
    if type(input) == list:
        _shape = (len(input),)
        if len(input) > 0:
            child_shape = shape(input[0])
            if child_shape:
                _shape = _shape + child_shape
        return _shape
    else:
        return None

def sum_2d_matrix_elements(input):
    """
    sum all the elements of the 2d input
    """
    sum = 0
    for i in range(len(input)):
        for j in range(len(input[i])):
            sum += input[i][j]
    return sum

def sub_matrix(input, py, px, kh, kw, padding):
    out = zero_matrix(kh, kw)
    ih, iw = shape(input)

    for i in range(py, py+kh):
        for j in range(px, px+kw):
            if padding <= i and i < padding + ih and padding <= j and j < padding + iw:
                i_y_pos = i - padding
                i_x_pos = j - padding

                out[i-py][j-px] = input[i_y_pos][i_x_pos]
    return out        
    

def convolve(features, filters2d, stride, padding):
    """
    Convolve each filter to all of feature channels
    features: (ch, h, w)
    filters: (f, h, w)
    """
    ch_c, feat_h, feat_w = shape(features)
    fil_c, fil_h, fil_w  = shape(filters2d)

    if fil_c > 1:
        # multiple filters
        out = []
        for i in range(fil_c):
            conv_result = convolve(features, filters2d[i:i+1], stride, padding)[0]
            out.append(conv_result)
        return out
    else:
        # single filter
        if ch_c > 1:
            # multi channel features
            out = None
            for i in range(ch_c):
                conv_result = convolve(features[i:i+1], filters2d, stride, padding)[0]
                if out:
                    out = add_matrices(out, conv_result)
                else:
                    out = conv_result
            return [out]
        else:
            # single channel features
            feature = features[0]
            filter = filters2d[0]

            h_out = int((feat_h + (2 * padding) - fil_h) / stride) + 1
            w_out = int((feat_w + (2 * padding) - fil_w) / stride) + 1
            
            out = zero_matrix(h_out, w_out)
            for i in range(h_out):
                for j in range(w_out):
                    feature_window = sub_matrix(feature, i * stride, j * stride, fil_h, fil_w, padding)
                    out[i][j] = sum_2d_matrix_elements(elementwise_multiply_matrices(feature_window, filter))
            return [out]


def mat_max(matrix):
    max = matrix[0][0]
    pos = [0, 0]
    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            if matrix[i][j] > max:
                max = matrix[i][j]
                pos = [i, j]
    return max, pos

def max_pool(features, kernel_size, stride):
    """
    features: (ch, h, w)
    """
    feature_shape = shape(features)

    if len(feature_shape) == 3:
        out = []
        mask = []
        for feature_channel in features:
            max_out, mask_out = max_pool(feature_channel, kernel_size, stride)
            out.append(max_out)
            mask.append(mask_out)
        return out, mask
    else:
        mask = zero_matrix(feature_shape[0], feature_shape[1])
        fh, fw = feature_shape
        kh, kw = kernel_size

        h_out = int((fh - kh) / stride) + 1
        w_out = int((fw - kw) / stride) + 1

        out = zero_matrix(h_out, w_out)
        for i in range(h_out):
            for j in range(w_out):
                feature_window = sub_matrix(features, i * stride, j * stride, kh, kw, 0)
                out[i][j], local_pos = mat_max(feature_window)
                mask[(i * stride) + local_pos[0]][j * stride + local_pos[1]] = 1
        return out, mask

def upsample(matrix, stride):
    """
    insert zeros in between each column and row
    """
    h, w = shape(matrix)
    nh, nw = h + ((h-1) * (stride-1)), w + ((w-1) * (stride-1))

    k, l = 0, 0
    out = []
    for i in range(nh):
        out.append([])
        is_target_row = k * stride == i

        for j in range(nw):
            is_target_col = l * stride == j
            if is_target_row and is_target_col:
                out[i].append(matrix[k][l])
                l += 1
            else:
                out[i].append(0)
    
        if is_target_row:
            k += 1
            l = 0

    return out

def crop(matrix, target_shape):
    """
    Center-crop or zero-pad a (C, H, W) tensor to ``target_shape``.

    Needed for strided conv backprop: dilated error + kernel can be 1px
    shorter/longer than the forward input when (H + 2P - K) is odd.
    """
    mat_shape = shape(matrix)
    out_ch, out_h, out_w = target_shape

    # Build a zero canvas of the target size, then copy the overlap from matrix.
    out = []
    for _ in range(out_ch):
        out.append(zero_matrix(out_h, out_w))

    # Align centers between source and target.
    src_ch, src_h, src_w = mat_shape
    off_h = (out_h - src_h) // 2
    off_w = (out_w - src_w) // 2

    for ch in range(min(out_ch, src_ch)):
        for row in range(src_h):
            tr = row + off_h
            if tr < 0 or tr >= out_h:
                continue
            for col in range(src_w):
                tc = col + off_w
                if tc < 0 or tc >= out_w:
                    continue
                out[ch][tr][tc] = matrix[ch][row][col]

    return out


def copy_channel(matrix, new_channel):
    """
    copy the first channel to expand
    """
    out = []
    for i in range(new_channel):
        out.append(matrix[0])
    return out