from collections.abc import Iterable

from .tensor import Tensor


class Optimizer:
    params: Iterable[Tensor]
    lr: float

    def step(self): ...
    def zero_grad(self): ...


class GD(Optimizer):
    def __init__(self, parameters: list[Tensor], learning_rate: float, weight_decay=0.0) -> None:
        self.params = parameters
        self.lr = learning_rate
        self.weight_decay = weight_decay

    def step(self) -> None:
        for param in self.params:
            if param.grad is not None:
                if param.grad.shape != param.data.shape:
                    param.grad = param.grad.sum(axis=0)
                # param.data -= self.lr * param.grad
                # this was base, adding momentum to prevent exploding gradient
                param.data -= self.lr * (param.grad + self.weight_decay * param.data)

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = None
