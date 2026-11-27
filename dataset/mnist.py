# -*- coding: utf-8 -*-
"""
『밑바닥부터 시작하는 딥러닝』 dataset/mnist.py와 같은 이름·옵션으로 쓰는 개인 연습용 로더.

책 원본은 데이터를 따로 내려받지만, 여기서는 과제 repo의 data/mnist.npz를 재사용합니다.
(과제 코드는 src/data.py를 씁니다. 이 파일은 책 예제 연습용이며 .gitignore 대상입니다.)
"""

import os

import numpy as np

_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "mnist.npz")


def _change_one_hot_label(t):
    T = np.zeros((t.size, 10), dtype=np.float32)
    T[np.arange(t.size), t] = 1
    return T


def load_mnist(normalize=True, flatten=True, one_hot_label=False):
    """책과 같은 시그니처: (x_train, t_train), (x_test, t_test)"""
    if not os.path.isfile(_NPZ):
        # 프로젝트 루트에서 python download_mnist.py 를 먼저 실행하세요.
        raise FileNotFoundError(f"{_NPZ} 가 없습니다. python download_mnist.py 를 먼저 실행하세요.")

    with np.load(_NPZ) as data:
        x_train, t_train = data["x_train"], data["y_train"]  # uint8 (N, 28, 28), 0~255
        x_test, t_test = data["x_test"], data["y_test"]

    def convert(x):
        if normalize:
            x = x.astype(np.float32) / 255.0
        return x.reshape(-1, 784) if flatten else x.reshape(-1, 1, 28, 28)

    x_train, x_test = convert(x_train), convert(x_test)
    if one_hot_label:
        t_train, t_test = _change_one_hot_label(t_train), _change_one_hot_label(t_test)

    return (x_train, t_train), (x_test, t_test)
