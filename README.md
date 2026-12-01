# NumPy로 만든 손글씨 숫자 인식 신경망

> 301반 5팀 · 강민서, 김건희, 이강현

딥러닝 프레임워크 없이 NumPy만으로 2층 신경망의 forward·backward를 직접 구현하고, MNIST 손글씨 숫자를 학습시킨 과제입니다.



<br/>


## 1. 목표

**과제 목표:  정확도 경쟁이 아닌, 신경망 한 번의 학습을 코드·수식·배열 shape으로 설명하는 것**

### 1.1 학습 흐름

미니배치 128장(B = 128), 은닉층 128개(H = 128)로 실제 실행한 shape입니다.

![한 미니배치의 학습 흐름: Forward, Loss, Backward, Update](docs/images/training_flow.png)

한 미니배치는 항상 **Forward → Loss → Backward → Update** 순서로 실행됩니다.

- Loss는 Forward가 만든 logits가 있어야 계산할 수 있습니다.
- Backward는 Forward 때 저장한 값(Affine의 `x`, ReLU의 `mask`, Softmax의 확률)이 있어야 시작할 수 있습니다.
- Update는 Backward가 채운 `grads`를 사용합니다.

<br/>

### 1.2 레이어별 수식과 코드

| 레이어 | Forward | Backward | 파일 |
| --- | --- | --- | --- |
| Affine | `out = x @ W + b` | `dW = xᵀ @ dout`, `db = Σ dout (axis=0)`, `dx = dout @ Wᵀ` | `src/layers.py` |
| ReLU | `mask = (x <= 0)`, 복사본의 mask 위치를 0으로 | `dout` 복사본의 mask 위치를 0으로 | `src/activations.py` |
| SoftmaxWithLoss | 행별 max를 뺀 softmax → `−mean(log(clip(p_정답, 1e-7, 1)))` | `(확률 − 정답 one-hot) / B` | `src/losses.py` |
| SGD | — | `params[key] -= lr * grads[key]` | `src/optimizers.py` |
| 학습 루프 | Forward → Loss → Backward → Update 연결 | | `src/training.py` |

<br/>

---

## 2. 성능 및 결과

### 2.1 완료 기준

| | 완료 기준 | 결과 |
| :---: | --- | --- |
| ✅ | 전체 테스트와 gradient check 통과 | `python tools/selfcheck.py --all` 36개 통과, gradient check 최대 상대 오차 `0.00e+00` (허용 `1e-6`) |
| ✅ | Synthetic Smoke에서 loss 감소와 parameter 변화 확인 | loss `1.650 → 0.007`, `all parameters changed: True` |
| ✅ | MNIST baseline 1회 실행과 loss 변화 기록 | loss `0.4561 → 0.0903` (아래 2.2) |
| ✅ | `REPORT.md`와 AI·참고 기록 작성 | [REPORT.md](REPORT.md) 5·6절 |
| ✅ | 핵심 계산을 코드 없이 수식과 shape으로 설명 | 아래 [5. 코드 없이 답하기](#5-코드-없이-답하기) |

### 2.2 MNIST baseline

| 항목 | 값 |
| --- | --- |
| 설정 | hidden 128 · SGD lr 0.1 · batch 128 · 10 epochs |
| 파라미터 수 | 101,770 |
| 초기 loss | 2.4359 (균등 확률일 때 이론값 ln 10 ≈ 2.3026) |
| 학습 loss | `0.4561 → 0.0903` |
| 테스트 정확도 | **97.05%** |
| 실행 시간 | 약 2.1초 (macOS) / 약 41.7초 (Windows) |

![epoch별 평균 학습 loss: 0.4561에서 0.0903으로 감소](docs/images/training_loss.png)

loss는 첫 epoch에서 가장 크게 줄고(0.4561 → 0.2478), 이후 epoch마다 조금씩 줄어 10 epoch에 0.0903이 되었습니다.

| | 테스트 이미지 10장 예측 |
| --- | --- |
| 정답 | `[7 2 1 0 4 1 4 9 5 9]` |
| 학습 전 | `[3 2 2 3 2 2 2 2 1 0]` |
| 학습 후 | `[7 2 1 0 4 1 4 9 6 9]` → 10장 중 9장 정답 (5를 6으로 1장 틀림) |

![테스트 이미지 10장의 학습 전후 예측](docs/images/predictions.png)

자세한 검증 조건은 [REPORT.md](REPORT.md) 3·4절에 있습니다.

---

<br/>

## 3. 트러블슈팅 및 관련 실험

### 3.1 gradient check가 `3.21e-05`로 실패

| 문제 | 원인 | 해결 |
| --- | --- | --- |
| 최대 상대 오차 `3.21e-05`, 허용 오차 `1e-6` 초과 | log(0)을 막으려고 순전파에서 확률에 `1e-7`을 더해 `−log(p + 1e-7)`이 됨. 역전파는 `−log(p)`를 미분한 식이라 서로 어긋남 | 순전파를 역전파와 같은 `−log(p)`로 맞춤. log(0) 방지는 `+1e-7` 대신 `np.clip(p, 1e-7, 1)`로 함 |

**하한을 두는 건 같은데, 왜 `+1e-7`이 아니라 `np.clip`인가**

`np.clip`은 값을 정해진 범위 안으로 잘라 주는 함수입니다. `np.clip(p, 1e-7, 1)`은 `p`가 `1e-7`보다 작을 때만 `1e-7`로 올리고, 범위 안에 있는 값은 그대로 둡니다.

| 확률 p | `p + 1e-7` | `np.clip(p, 1e-7, 1)` |
| --- | --- | --- |
| 0 | 1e-7 | 1e-7 |
| 0.003 | 0.0030001 ← **바뀜** | 0.003 ← **그대로** |

두 방식 모두 log(0)은 막지만, `+1e-7`은 모든 확률을 조금씩 바꿉니다. `clip`은 평소 확률을 바꾸지 않아서 순전파가 역전파와 같은 `−log(p)`가 됩니다.

**실험** · [experiments/gradient_check_eps.py](experiments/gradient_check_eps.py)

![하한 방식별 상대 오차](docs/images/ts_gradcheck_positions.png)

같은 입력에서 하한 방식만 바꿨더니, `+1e-7`은 24곳 중 22곳이 허용 오차를 넘었고 `clip`은 모두 `1e-9` 아래였습니다.

![정답 확률과 어긋남](docs/images/ts_gradcheck_samples.png)

`1e-7`은 아주 작은 값인데 왜 허용 오차를 넘었을까요? `1e-7`을 더해서 생기는 어긋남은 대략 `1e-7 ÷ 정답 확률`이라서, 정답 확률이 작을수록 커집니다.

| 정답 확률 p | 어긋남 | 그래프 위치 |
| --- | --- | --- |
| 0.0941 | 1.1e-06 (허용 오차와 비슷) | 오른쪽 아래 |
| 0.0029 | 3.5e-05 (허용 오차의 약 35배) | 왼쪽 위 |

학습 전 모델은 정답을 거의 맞히지 못해서 정답 확률이 0.003 정도로 작은 샘플이 섞여 있었고, 이 샘플들 때문에 대부분의 위치에서 허용 오차를 넘었습니다.

하한이 아예 없으면: logits `[800, 0]`에서 정답 확률이 `0.0`이 되어 손실이 `inf`가 됩니다. `clip`을 쓰면 `16.1181`입니다.

<details>
<summary>단계별 자세한 기록</summary>

| 단계 | 내용 |
| --- | --- |
| 증상 | gradient check 최대 상대 오차 `3.21e-05` (`W2[8, 0]`), 허용 오차 `1e-6` 초과 |
| 가설 | `SoftmaxWithLoss`의 순전파 손실식과 역전파 공식이 서로 맞지 않는다. |
| 확인 | 실패한 입력 `(8, 784)`에서 정답 확률 `p` 하나를 기준으로, 순전파 손실식의 미분과 역전파 공식을 비교 |
| 원인 | 역전파 `(p − 정답 one-hot) / B`는 손실이 `−log(p)`라고 가정하고 미분한 식이다(중간의 `−1/p`가 softmax 미분과 약분됨). 그런데 순전파는 `−log(p + 1e-7)`을 계산해, 정확한 미분은 `(p − 정답 one-hot) × p / (p + 1e-7)`이 된다. 이 `p / (p + 1e-7)`만큼 두 값이 어긋났다. |
| 해결 | `np.clip(p, 1e-7, 1.0)`의 반환값을 `log`에 넣도록 수정. `clip`은 `p ≥ 1e-7`이면 값을 바꾸지 않으므로 순전파가 정확히 `−log(p)`가 되고, `p`가 0일 때만 하한을 걸어 `log(0)`을 막는다. |
| 결과 | gradient check 통과, 최대 상대 오차 `0.00e+00`. 검사한 모든 위치에서 두 값의 차이가 `1e-8` 이하라는 뜻이다(gradient check는 차이가 `atol = 1e-8` 이하면 오차를 0으로 계산). |

</details>

<br/>

### 3.2 ReLU backward가 넘겨받은 `dout`을 직접 고침

테스트는 통과했지만, 두 PR(#72, #73)을 비교하다가 발견한 잠재적인 버그입니다.

| 문제 | 원인 | 해결 |
| --- | --- | --- |
| `backward` 호출 뒤 호출한 쪽의 `dout`이 바뀜 | `dx = dout`은 복사가 아니라 같은 배열에 이름을 하나 더 붙인 것 | `dx = dout.copy()`를 고쳐서 반환 |

**코드 비교** · `src/activations.py`의 `ReLU.backward`

<table>
<tr>
<th>문제가 된 코드 (PR #72)</th>
<th>copy를 쓴 코드 (PR #73 방식, 현재)</th>
</tr>
<tr>
<td>

```python
def backward(self, dout):
    dout[self.mask] = 0  # 넘겨받은 dout을 직접 수정
    dx = dout            # 복사가 아니라 같은 배열
    return dx
```

</td>
<td>

```python
def backward(self, dout):
    dx = dout.copy()     # 복사본을 만들고
    dx[self.mask] = 0    # 복사본만 수정
    return dx
```

</td>
</tr>
<tr>
<td>반환값 <code>[0, 5, 0]</code><br>호출 뒤 <code>dout</code>도 <code>[0, 5, 0]</code> ← <b>바뀜</b></td>
<td>반환값 <code>[0, 5, 0]</code><br>호출 뒤 <code>dout</code>은 <code>[3, 5, -2]</code> ← <b>그대로</b></td>
</tr>
</table>

<sub><code>dout = [3, 5, -2]</code>, <code>mask = [True, False, True]</code>일 때</sub>

**실험** · [experiments/relu_inplace.py](experiments/relu_inplace.py)

![backward 호출 뒤 dout 배열](docs/images/ts_relu_dout.png)

같은 `dout`을 다시 쓰는 구조 `y = relu(x) + x`에서 확인했습니다. 역전파는 `dx = relu.backward(dout) + dout`이고, 정답은 `[1, 2, 1]`입니다 (`x = [-1, 2, -3]`, `dout = [1, 1, 1]`).

| 단계 | 제자리 수정 방식 | copy 방식 |
| --- | --- | --- |
| ① `relu.backward(dout)` 반환값 | `[0, 1, 0]` | `[0, 1, 0]` |
| ① 직후 `dout` 값 | `[0, 1, 0]` ← **바뀜** | `[1, 1, 1]` ← 그대로 |
| ② `+ dout`에서 읽은 값 | `[0, 1, 0]` | `[1, 1, 1]` |
| 결과 dx | `[0, 2, 0]` ✗ | `[1, 2, 1]` ✓ |

지금 `TwoLayerNet`은 `dout`을 다시 쓰지 않아서 두 방식 모두 loss `0.4561 → 0.0903`, 정확도 97.05%로 같았고, 그래서 테스트로는 잡히지 않았습니다.

<details>
<summary>단계별 자세한 기록</summary>

| 단계 | 내용 |
| --- | --- |
| 내 코드 (PR #72) | `dout[self.mask] = 0` 후 `dx = dout`을 반환 |
| 문제점 | `dx = dout`은 배열을 복사하지 않고 같은 배열에 이름을 하나 더 붙일 뿐이다. 그래서 `backward`가 **호출한 쪽이 가진 `dout`까지 바꿔 버린다.** `dout = [3, 5, -2]`, mask `[True, False, True]`이면 반환값은 `[0, 5, 0]`이고, 호출 뒤 `dout`도 `[0, 5, 0]`이 된다. |
| 언제 틀린 값이 되나 | 같은 `dout`을 `backward` 뒤에 다시 쓰는 경우. 예를 들어 하나의 출력이 두 갈래로 쓰이는 구조(`y = relu(x) + x`)에서는 같은 `dout`이 두 갈래로 흘러가야 하는데, ReLU가 먼저 `dout`을 고쳐서 다른 갈래가 틀린 gradient를 받는다. |
| 테스트가 통과한 이유 | 지금 `TwoLayerNet`에서 ReLU가 받는 `dout`은 바로 뒤 `Affine.backward`가 `np.dot`으로 새로 만든 배열이고, 이 배열을 다시 쓰는 곳이 없다. 그래서 지금 구조에서는 결과가 같다. |
| 해결 (PR #73 방식) | `dx = dout.copy()`를 만들고 복사본의 mask 위치를 0으로 바꿔 반환. `ReLU.forward`의 "입력 배열을 직접 수정하지 말 것"과 같은 원칙을 backward에도 적용했다. |
| 결과 | 호출 뒤 `dout`은 `[3, 5, -2]` 그대로. 전체 테스트 36개 통과, MNIST 결과(97.05%) 동일 |

</details>

<br/>

### 3.3 수치 미분이 2차원 가중치에서 `IndexError`

교재 4.4.2절 `simpleNet` 예제를 따라 치며 공부하던 중 생긴 오류입니다.

| 문제 | 원인 | 해결 |
| --- | --- | --- |
| `W`로 수치 미분을 하자 `IndexError: index 2 is out of bounds` | 1차원용 `numerical_gradient`를 재사용. 2차원 배열에서 `x[i]`는 원소가 아니라 행을 꺼내므로, 행이 2개뿐인 `W`에서 `x[2]`가 범위를 벗어남 | `np.nditer(multi_index)`로 (행, 열) 칸마다 순회. 역전파 기울기와 차이 `1e-7` 이하 |

![W[idx]와 nditer가 고르는 칸 비교](docs/images/ts_numgrad_index.png)

수치 미분은 가중치를 한 칸씩 살짝 바꿔 보는 방법입니다. 2차원 배열에서 번호 하나로 고르면(`W[0]`) 칸이 아니라 행 전체가 나오고, 행은 2개뿐이라 `W[2]`에서 에러가 났습니다. `np.nditer`는 (행, 열) 번호를 차례로 돌려줘서 6칸을 하나씩 바꿔 볼 수 있습니다.

---

<br/>

## 4. 협업방식 및 회고

**각자 구현한 뒤 서로의 PR을 비교해서, 더 나은 쪽을 골라 하나로 합쳤습니다.**

### 4.1 팀 진행 방식

1. Day별로 교재 해당 장을 먼저 읽고 각자 구현
2. 단위 테스트, gradient check, `selfcheck`로 각자 검증
3. 팀원들의 PR을 비교해 장점을 골라 하나의 PR로 합침


### 4.2 개인 회고

| 팀원 | 설명할 수 있게 된 것 | 아직 어려운 것 | 다시 한다면 |
| --- | --- | --- | --- |
| 강민서 | 미니배치 (B, 784)가 logits (B, 10)으로 바뀌고 손실이 배치 평균으로 모이는 과정 | 정답을 클래스 번호 (B,)와 one-hot (B, 10)으로 받을 때 각각의 구현 | 메서드 구현 전에 호출부를 읽고 인자의 shape과 반환값의 쓰임부터 확인 |
| 김건희 | Affine 역전파: 상대편 값을 곱하고 `.T`는 shape으로 정해짐 | Softmax + Cross Entropy를 묶으면 왜 (확률 − 정답)이 되는지 직접 유도 | shape부터 적고 시작하기 |
| 이강현 | 행렬 곱과 Affine forward의 shape, 미분은 "변한 양의 비율" | backward 구현과 gradient check (아직 진행 전) | (작성 예정) |

전문은 [REPORT.md](REPORT.md) 7절에 있습니다.

---
## 부록

### 실행 방법

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py

python tools/selfcheck.py --all
```

- **Mac**: [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치한 뒤(Apple Silicon은 `arm64`, Intel Mac은 `x86_64`) 새 터미널에서 위 명령을 실행합니다.
- **Windows**: Miniconda를 설치하고 **Anaconda Prompt (miniconda3)** 에서 실행합니다. PowerShell에서 `conda activate`가 안 되면 `conda init powershell` 후 터미널을 다시 엽니다.
- **Colab**: `mnist_lab.ipynb`를 열고 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 공개 저장소라면 token 입력란에서 Enter를 누릅니다.
- **데이터**: `python download_mnist.py`가 MNIST를 `data/mnist.npz`에 저장합니다. 이 파일은 `.gitignore`에 포함되어 있어 commit하지 않습니다.

### 파일 구조

```text
mnist-lab-v2/
├── README.md                  프로젝트 소개와 발표 자료 (이 문서)
├── REPORT.md                  구현 판단, 검증 결과, 오류 해결, AI 사용 기록, 회고
├── LEARNING_LOG_minseo.md     강민서의 Day 1~3 학습 로그
├── LEARNING_LOG_GEONHUI.md    김건희의 Day 1~3 학습 로그
├── mnist_lab.ipynb            Day별 단계 실행 결과 (노트북)
│
├── src/
│   ├── layers.py              Affine (직접 구현), BatchNorm·Dropout (제공)
│   ├── activations.py         ReLU (직접 구현)
│   ├── losses.py              SoftmaxWithLoss (직접 구현)
│   ├── optimizers.py          SGD (직접 구현), Adam (제공)
│   ├── training.py            train() 학습 루프 (직접 구현), 미니배치·gradient check·평가 (제공)
│   ├── network.py             TwoLayerNet (제공)
│   └── data.py                MNIST 로더 (제공)
├── tests/                     단위 테스트, gradient check, 학습 Smoke
├── tools/
│   ├── selfcheck.py           Day별 테스트와 확인 질문
│   ├── plot_results.py        README 2.2 그래프 다시 만들기
│   └── plot_troubleshooting.py  README 3절 실험 그림 다시 만들기
├── experiments/
│   ├── gradient_check_eps.py  README 3.1 관련 실험 (log 하한 방식 비교)
│   └── relu_inplace.py        README 3.2 관련 실험 (ReLU dout 제자리 수정 vs copy)
│
├── docs/images/
│   ├── training_flow.png      README 1.1 학습 흐름 그림
│   ├── training_flow.svg      위 그림의 원본 (수정용)
│   ├── training_loss.png      README 2.2 epoch별 학습 loss 그래프
│   ├── predictions.png        README 2.2 학습 전후 예측 그림
│   └── ts_*.png               README 3절 그림 4개
├── data/                      MNIST 데이터 저장 위치 (mnist.npz는 commit하지 않음)
├── download_mnist.py          MNIST 내려받기
├── requirements.txt           필요한 패키지 목록
└── step_function.py           교재 3장 연습 코드 (계단 함수, sigmoid, 3층 신경망 순전파)
```

---

