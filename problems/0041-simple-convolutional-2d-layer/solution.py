import numpy as np

def simple_conv2d(input_matrix: np.ndarray, kernel: np.ndarray, padding: int, stride: int):
    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape

    X = np.pad(
        input_matrix,
        ((padding, padding), (padding, padding)),
        'constant',
        constant_values=0
    )
    out_height = (input_height + 2 * padding - kernel_height) // stride + 1
    out_width = (input_width + 2 * padding - kernel_width) // stride + 1
    out = np.zeros((out_height, out_width))
    for i in range(out_height):
        for j in range(out_width):
            row = i * stride
            col = j * stride
            patch = X[row: row + kernel_height, col: col + kernel_width]
            out[i, j] = np.sum(patch * kernel)
    return out
