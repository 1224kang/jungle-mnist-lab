"""README 3.1 관련 실험: SoftmaxWithLoss.forward의 log 하한 방식에 따른 gradient check 결과.

프로젝트 루트에서 실행: python experiments/gradient_check_eps.py

실험 1. log(p + 1e-7)과 log(clip(p, 1e-7, 1))로 같은 입력에 gradient check
실험 2. 샘플별 정답 확률 p와, 두 미분 식이 어긋나는 비율 1 - p / (p + 1e-7)
실험 3. 정답 확률이 0으로 떨어질 때 하한이 없으면 손실이 어떻게 되는가
"""
import sys

sys.path.insert(0, "src")

import numpy as np

from losses import SoftmaxWithLoss
from network import TwoLayerNet
from training import gradient_check


class PlusEpsLoss(SoftmaxWithLoss):
    """처음 구현했던 방식: 정답 확률에 1e-7을 더한 뒤 log를 취한다."""

    def forward(self, logits, y_true):
        exp_scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        self.y_prob = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        self.y_true = y_true
        batch_size = logits.shape[0]
        return -np.sum(np.log(self.y_prob[np.arange(batch_size), y_true] + 1e-7)) / batch_size


# tests/test_gradient_check.py의 첫 번째 테스트와 같은 입력
rng = np.random.default_rng(0)
x = rng.standard_normal((8, 784))
y = rng.integers(0, 10, 8)

print("[실험 1] 같은 입력에서 하한 방식만 바꿔 gradient check")
for name, loss_cls in [("log(p + 1e-7)", PlusEpsLoss), ("log(clip(p, 1e-7, 1))", SoftmaxWithLoss)]:
    ok, err = gradient_check(TwoLayerNet(hidden_size=16, seed=0), loss_cls(), x, y,
                             num_checks=6, tol=1e-6, verbose=False)
    print(f"  {name:24s} 통과={ok}  최대 상대 오차={err:.2e}")

print("\n[실험 2] 샘플별 정답 확률 p와 어긋남 비율 1 - p/(p + 1e-7)")
model, criterion = TwoLayerNet(hidden_size=16, seed=0), SoftmaxWithLoss()
criterion.forward(model.forward(x, train=True), y)
p = criterion.y_prob[np.arange(len(y)), y]
for i in np.argsort(p):
    print(f"  샘플 {i}: p = {p[i]:.4f}  어긋남 = {1 - p[i] / (p[i] + 1e-7):.1e}")

print("\n[실험 3] 정답 logit이 최대 logit보다 800 작을 때")
logits = np.array([[800.0, 0.0]])
exp_scores = np.exp(logits - logits.max(axis=1, keepdims=True))
p0 = (exp_scores / exp_scores.sum(axis=1, keepdims=True))[0, 1]
with np.errstate(divide="ignore"):
    print(f"  정답 확률 p = {p0}")
    print(f"  하한 없음  -log(p)             = {-np.log(p0)}")
print(f"  clip 사용  -log(clip(p, 1e-7)) = {-np.log(np.clip(p0, 1e-7, 1.0)):.4f}")
