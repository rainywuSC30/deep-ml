
import numpy as np
import copy
import math

# DO NOT CHANGE SEED
np.random.seed(42)

# DO NOT CHANGE LAYER CLASS
class Layer(object):

    def set_input_shape(self, shape):
        self.input_shape = shape

    def layer_name(self):
        return self.__class__.__name__

    def parameters(self):
        return 0

    def forward_pass(self, X, training):
        raise NotImplementedError()

    def backward_pass(self, accum_grad):
        raise NotImplementedError()

    def output_shape(self):
        raise NotImplementedError()

# Your task is to implement the Dense class based on the above structure
class Dense(Layer):
    def __init__(self, n_units, input_shape=None):
        self.layer_input = None
        self.input_shape = input_shape
        self.n_units = n_units
        self.trainable = True
        self.W = None
        self.w0 = None

    def initialize(self, optimizer):
        input_dim = self.input_shape[0]
        limit = 1 / np.sqrt(input_dim)
        self.W = np.random.uniform(-limit, limit, (input_dim, self.n_units))
        self.w0 = np.zeros(self.n_units)
        self.optimizer_W = copy.deepcopy(optimizer)
        self.optimizer_w0 = copy.deepcopy(optimizer)

    def parameters(self):
        return int(np.size(self.W) + np.size(self.w0))

    def forward_pass(self, X, training=True): # X: (batchsize, inputshape)
        self.layer_input = X
        self.out = X @ self.W + self.w0
        return self.out

    def backward_pass(self, accum_grad): # accum_grad: (batchsize, n_units)
        grad_input = accum_grad @ self.W.T 
        if self.trainable:
            grad_W = self.layer_input.T @ accum_grad
            grad_w0 = np.sum(accum_grad, axis=0)
            self.W = self.optimizer_W.update(self.W, grad_W)
            self.w0 = self.optimizer_w0.update(self.w0, grad_w0)
        return grad_input

    def output_shape(self):
        return (self.n_units, )
