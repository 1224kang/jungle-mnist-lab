"""README 3.2 관련 실험: ReLU.backward에서 dout을 제자리에서 고치면 생기는 문제.

프로젝트 루트에서 실행: python experiments/relu_inplace.py

실험 1. 같은 dout으로 backward를 부른 뒤 호출한 쪽의 dout이 바뀌는가
실험 2. 같은 dout이 두 갈래로 흐르는 구조 y = relu(x) + x에서 dx가 맞는가
실험 3. 지금 TwoLayerNet 학습에서는 두 방식의 결과가 같은가 (테스트가 통과한 이유)
"""
import sys

sys.path.insert(0, "src")

import numpy as np

import activations
from activations import ReLU


class InPlaceReLU(ReLU):
    """PR #72의 처음 구현: 넘겨받은 dout을 직접 고쳐서 그대로 반환한다."""

    def backward(self, dout):
        dout[self.mask] = 0
        dx = dout
        return dx


print("[실험 1] backward 호출 뒤 호출한 쪽의 dout")
x = np.array([-1.0, 2.0, -3.0])
for name, cls in [("제자리 수정", InPlaceReLU), ("copy", ReLU)]:
    relu = cls()
    relu.forward(x)
    dout = np.array([3.0, 5.0, -2.0])
    dx = relu.backward(dout)
    print(f"  {name:8s} dx = {dx}  호출 뒤 dout = {dout}  같은 배열인가 = {dx is dout}")

print("\n[실험 2] y = relu(x) + x 에서 dx (같은 dout이 두 갈래로 흐름)")
x = np.array([-1.0, 2.0, -3.0])
print("  정답 dx = relu 미분 + 1 =", (x > 0).astype(float) + 1.0)
for name, cls in [("제자리 수정", InPlaceReLU), ("copy", ReLU)]:
    relu = cls()
    relu.forward(x)
    dout = np.ones(3)                       # dL/dy
    dx = relu.backward(dout) + dout         # relu 갈래 + 그대로 더해진 x 갈래
    print(f"  {name:8s} dx = {dx}")

print("\n[실험 3] 지금 TwoLayerNet으로 MNIST baseline 학습 (hidden 128, SGD 0.1, 10 epochs)")
from data import load_mnist
from losses import SoftmaxWithLoss
from optimizers import SGD
from training import train

(x_train, y_train), (x_test, y_test) = load_mnist()
for name, cls in [("제자리 수정", InPlaceReLU), ("copy", ReLU)]:
    activations.ReLU = cls                  # network.py가 import할 ReLU를 바꿔 끼운다
    sys.modules.pop("network", None)
    from network import TwoLayerNet

    model = TwoLayerNet(hidden_size=128, seed=0)
    history = train(model, SoftmaxWithLoss(), SGD(lr=0.1), x_train, y_train,
                    epochs=10, batch_size=128, seed=0, verbose=False)
    pred = model.predict(x_test)
    pred = pred.argmax(axis=1) if pred.ndim == 2 else pred
    print(f"  {name:8s} loss {history[0]:.4f} -> {history[-1]:.4f}  정확도 {(pred == y_test).mean():.2%}")
