# NumPy로 만든 손글씨 숫자 인식 신경망

> 301반 5팀 · 강민서, 김건희, 이강현

딥러닝 프레임워크 없이 NumPy만으로 2층 신경망의 forward·backward를 직접 구현하고, MNIST 손글씨 숫자를 학습시킨 과제입니다.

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
├── LEARNING_LOG_GangHyun.md   이강현의 Day 1~3 학습 로그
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
│   └── plot_results.py        README 2.2 그래프 다시 만들기
├── experiments/
│   ├── gradient_check_eps.py  README 3.1 관련 실험 (log 하한 방식 비교)
│   └── relu_inplace.py        README 3.2 관련 실험 (ReLU dout 제자리 수정 vs copy)
│
├── docs/images/
│   ├── training_flow.png      README 1.1 학습 흐름 그림
│   ├── training_flow.svg      위 그림의 원본 (수정용)
│   ├── training_loss.png      README 2.2 epoch별 학습 loss 그래프
│   └── predictions.png        README 2.2 학습 전후 예측 그림
├── data/                      MNIST 데이터 저장 위치 (mnist.npz는 commit하지 않음)
├── download_mnist.py          MNIST 내려받기
├── requirements.txt           필요한 패키지 목록
└── step_function.py           교재 3장 연습 코드 (계단 함수, sigmoid, 3층 신경망 순전파)
```

---

## 1. 목표

**과제 목표:  정확도 경쟁이 아닌, 신경망 한 번의 학습을 코드·수식·배열 shape으로 설명하는 것**

### 1.1 학습 흐름

미니배치 128장(B = 128), 은닉층 128개(H = 128)로 실제 실행한 shape입니다.

![한 미니배치의 학습 흐름: Forward, Loss, Backward, Update](docs/images/training_flow.png)

한 미니배치는 항상 **Forward → Loss → Backward → Update** 순서로 실행됩니다.

- Loss는 Forward가 만든 logits가 있어야 계산할 수 있습니다.
- Backward는 Forward 때 저장한 값(Affine의 `x`, ReLU의 `mask`, Softmax의 확률)이 있어야 시작할 수 있습니다.
- Update는 Backward가 채운 `grads`를 사용합니다.

### 1.2 레이어별 수식과 코드

| 레이어 | Forward | Backward | 파일 |
| --- | --- | --- | --- |
| Affine | `out = x @ W + b` | `dW = xᵀ @ dout`, `db = Σ dout (axis=0)`, `dx = dout @ Wᵀ` | `src/layers.py` |
| ReLU | `mask = (x <= 0)`, 복사본의 mask 위치를 0으로 | `dout` 복사본의 mask 위치를 0으로 | `src/activations.py` |
| SoftmaxWithLoss | 행별 max를 뺀 softmax → `−mean(log(clip(p_정답, 1e-7, 1)))` | `(확률 − 정답 one-hot) / B` | `src/losses.py` |
| SGD | — | `params[key] -= lr * grads[key]` | `src/optimizers.py` |
| 학습 루프 | Forward → Loss → Backward → Update 연결 | | `src/training.py` |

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

## 3. 트러블슈팅 및 관련 실험

**각 문제는 증상 → 가설 → 확인 → 원인 → 해결 순서로 정리했습니다. 관련 실험은 진행 후 채울 예정입니다.**

### 3.1 gradient check 실패: `log(p + 1e-7)`과 `clip`의 차이

| 단계 | 내용 |
| --- | --- |
| 증상 | gradient check 최대 상대 오차 `3.21e-05` (`W2[8, 0]`), 허용 오차 `1e-6` 초과 |
| 가설 | `SoftmaxWithLoss`의 순전파 손실식과 역전파 공식이 서로 맞지 않는다. |
| 확인 | 실패한 입력 `(8, 784)`에서 정답 확률 `p` 하나를 기준으로, 순전파 손실식의 미분과 역전파 공식을 비교 |
| 원인 | 역전파 `(p − 정답 one-hot) / B`는 손실이 `−log(p)`라고 가정하고 미분한 식이다(중간의 `−1/p`가 softmax 미분과 약분됨). 그런데 순전파는 `−log(p + 1e-7)`을 계산해, 정확한 미분은 `(p − 정답 one-hot) × p / (p + 1e-7)`이 된다. 이 `p / (p + 1e-7)`만큼 두 값이 어긋났다. |
| 해결 | `np.clip(p, 1e-7, 1.0)`의 반환값을 `log`에 넣도록 수정. `clip`은 `p ≥ 1e-7`이면 값을 바꾸지 않으므로 순전파가 정확히 `−log(p)`가 되고, `p`가 0일 때만 하한을 걸어 `log(0)`을 막는다. |
| 결과 | gradient check 통과, 최대 상대 오차 `0.00e+00`. 검사한 모든 위치에서 두 값의 차이가 `1e-8` 이하라는 뜻이다(gradient check는 차이가 `atol = 1e-8` 이하면 오차를 0으로 계산). |

**관련 실험** ([experiments/gradient_check_eps.py](experiments/gradient_check_eps.py))

| 실험 목적 | 실행 조건 | 결과 | 해석 |
| --- | --- | --- | --- |
| 하한 방식만 바꿨을 때 gradient check 결과 비교 | 같은 입력(`(8, 784)`, 정규분포, hidden 16)으로 `log(p + 1e-7)`과 `log(clip(p, 1e-7, 1))`을 각각 검사 | `+1e-7`: 실패, `3.21e-05`<br>`clip`: 통과, `0.00e+00` | 역전파는 그대로 두고 순전파의 하한 방식만 바꿔도 결과가 갈린다. 원인은 순전파 쪽이었다. |
| 어떤 샘플에서 어긋남이 큰가 | 같은 입력의 샘플 8개에서 정답 확률 `p`와 어긋남 비율 `1 − p / (p + 1e-7)` 계산 | `p = 0.0029` → `3.5e-05`<br>`p = 0.0032` → `3.2e-05`<br>`p = 0.0941` → `1.1e-06` | 어긋남은 약 `1e-7 / p`라서 정답 확률이 작은 샘플일수록 커진다. 학습 전 모델이라 `p`가 0.003 정도인 샘플이 있었고, 여기서 허용 오차 `1e-6`을 넘었다. |
| 하한이 아예 없으면 어떻게 되는가 | logits `[800, 0]`, 정답이 두 번째 클래스 | `p = 0.0` → `−log(p) = inf`<br>`clip` 사용 시 `16.1181` | `exp(−800)`은 float64에서 0이 되어 손실이 `inf`가 된다. 그래서 하한은 필요하고, 그 방법으로 평소 값을 바꾸지 않는 `clip`이 맞다. |

### 3.2 ReLU backward: 넘겨받은 `dout`을 직접 고친 문제

테스트와 학습 결과에는 문제가 드러나지 않았지만, 두 사람의 PR(#72, #73)을 비교하다가 발견한 잠재적인 버그입니다.

| 단계 | 내용 |
| --- | --- |
| 내 코드 (PR #72) | `dout[self.mask] = 0` 후 `dx = dout`을 반환 |
| 문제점 | `dx = dout`은 배열을 복사하지 않고 같은 배열에 이름을 하나 더 붙일 뿐이다. 그래서 `backward`가 **호출한 쪽이 가진 `dout`까지 바꿔 버린다.** `dout = [3, 5, -2]`, mask `[True, False, True]`이면 반환값은 `[0, 5, 0]`이고, 호출 뒤 `dout`도 `[0, 5, 0]`이 된다. |
| 언제 틀린 값이 되나 | 같은 `dout`을 `backward` 뒤에 다시 쓰는 경우. 예를 들어 하나의 출력이 두 갈래로 쓰이는 구조(`y = relu(x) + x`)에서는 같은 `dout`이 두 갈래로 흘러가야 하는데, ReLU가 먼저 `dout`을 고쳐서 다른 갈래가 틀린 gradient를 받는다. |
| 테스트가 통과한 이유 | 지금 `TwoLayerNet`에서 ReLU가 받는 `dout`은 바로 뒤 `Affine.backward`가 `np.dot`으로 새로 만든 배열이고, 이 배열을 다시 쓰는 곳이 없다. 그래서 지금 구조에서는 결과가 같다. |
| 해결 (PR #73 방식) | `dx = dout.copy()`를 만들고 복사본의 mask 위치를 0으로 바꿔 반환. `ReLU.forward`의 "입력 배열을 직접 수정하지 말 것"과 같은 원칙을 backward에도 적용했다. |
| 결과 | 호출 뒤 `dout`은 `[3, 5, -2]` 그대로. 전체 테스트 36개 통과, MNIST 결과(97.05%) 동일 |

**관련 실험** ([experiments/relu_inplace.py](experiments/relu_inplace.py))

| 실험 목적 | 실행 조건 | 결과 | 해석 |
| --- | --- | --- | --- |
| 호출한 쪽의 `dout`이 바뀌는가 | `x = [-1, 2, -3]`로 forward 후 `dout = [3, 5, -2]`로 backward | 제자리 수정: 호출 뒤 `dout = [0, 5, 0]`, `dx is dout` → `True`<br>copy: 호출 뒤 `dout = [3, 5, -2]`, `False` | 제자리 수정 방식은 반환값과 입력이 같은 배열이다. |
| 같은 `dout`이 두 갈래로 흐르면 dx가 맞는가 | `y = relu(x) + x`, `x = [-1, 2, -3]`, `dout = [1, 1, 1]`, `dx = relu.backward(dout) + dout` | 정답: `[1, 2, 1]`<br>제자리 수정: `[0, 2, 0]` ✗<br>copy: `[1, 2, 1]` ✓ | ReLU가 `dout`을 먼저 0으로 바꿔서, 그대로 더해지는 `x` 갈래의 gradient가 사라졌다. |
| 지금 모델에서도 결과가 달라지는가 | MNIST baseline (hidden 128, SGD 0.1, batch 128, 10 epochs)을 두 방식으로 각각 학습 | 두 방식 모두 loss `0.4561 → 0.0903`, 정확도 97.05% | 지금 구조에서는 `dout`을 다시 쓰지 않아 결과가 같다. 그래서 테스트로는 잡히지 않았다. |

### 3.3 softmax max-shift: overflow는 어느 쪽에서 생기나

| 단계 | 내용 |
| --- | --- |
| 증상 | max-shift가 필요한 이유를 설명할 때 지수 함수가 overflow하는 방향을 헷갈렸다. |
| 가설 | 큰 음수 쪽에서 overflow가 생긴다고 생각했다. |
| 확인 | 제공 테스트의 입력 `[1000, 1001, 1002]`에 max-shift를 적용해 지수 함수에 들어가는 값을 확인 |
| 원인 | overflow는 큰 **양수**에서 생긴다. `exp(1000)`은 `inf`가 된다. |
| 해결 | 행마다 최댓값을 빼서 `[-2, -1, 0]`으로 만든 뒤 `exp`를 계산. 가장 큰 지수 항이 1이 된다. |
| 결과 | 분자와 분모에 같은 `exp(−c)`가 곱해지므로 softmax 결과는 그대로이고, overflow 없이 계산된다. |

**관련 실험** (예정)

| 실험 목적 | 실행 조건 | 결과 | 해석 |
| --- | --- | --- | --- |
| | | | |

---

## 4. AI 활용

**AI는 개념 설명과 오류 해석에 사용했고, 받은 설명은 테스트와 gradient check로 직접 검증했습니다.**

- 사용한 곳: 수식과 shape 설명, NumPy API 확인(`np.clip`, 제자리 갱신), 오류 메시지 해석
- 검증 방법: 작은 배열 계산, 단위 테스트, gradient check
- 항목별 기록은 [REPORT.md](REPORT.md) 6절에 있습니다.

---

## 5. 코드 없이 답하기

**과제 완료 기준인 "핵심 계산을 코드 없이 설명하기"에 대한 답입니다.**

<details>
<summary>Affine.forward에서 입력 x를 저장하는 이유는?</summary>

backward에서 `dW = xᵀ @ dout`을 계산하려면 forward 때의 `x`가 필요하기 때문입니다.
</details>

<details>
<summary>모든 logits가 같을 때 loss가 ln(10)인 이유는?</summary>

10개 클래스의 확률이 모두 1/10이 되어, 손실이 −log(0.1) = ln(10) ≈ 2.3026이 됩니다.
</details>

<details>
<summary>db를 batch 방향으로 합산하는 이유는?</summary>

같은 `b`가 batch의 모든 샘플에 더해졌기 때문입니다. 각 샘플에서 온 gradient를 합쳐야 `b` 하나에 대한 gradient가 됩니다.
</details>

<details>
<summary>ReLU backward에서 gradient가 0이 되는 위치는?</summary>

forward 때 입력이 0 이하였던 위치입니다. 그 칸은 출력이 0으로 고정되어 입력을 조금 바꿔도 결과가 변하지 않으므로 국소 미분이 0입니다.
</details>

<details>
<summary>SGD가 파라미터를 제자리에서 갱신해야 하는 이유는?</summary>

Affine 레이어가 `params` dict와 같은 배열 객체를 공유하기 때문입니다. 새 배열을 만들어 대입하면 레이어는 예전 배열을 계속 써서 학습이 되지 않습니다.
</details>

---

## 6. 회고

**각자 구현한 뒤 서로의 PR을 비교해서, 더 나은 쪽을 골라 하나로 합쳤습니다.**

### 6.1 팀 진행 방식

1. Day별로 교재 해당 장을 먼저 읽고 각자 구현
2. 단위 테스트, gradient check, `selfcheck`로 각자 검증
3. 팀원들의 PR을 비교해 장점을 골라 하나의 PR(#74)로 합침
   - PR #73에서: `ReLU.backward`의 `dout` 복사, 코드 스타일
   - PR #72에서: 과제 범위에 집중한 파일 구성
   - 두 PR 모두에서: 학습 로그와 REPORT의 개인 기록
   - PR #76에서: 이강현의 학습 로그

### 6.2 개인 회고

| 팀원 | 설명할 수 있게 된 것 | 아직 어려운 것 | 다시 한다면 |
| --- | --- | --- | --- |
| 강민서 | 미니배치 (B, 784)가 logits (B, 10)으로 바뀌고 손실이 배치 평균으로 모이는 과정 | 정답을 클래스 번호 (B,)와 one-hot (B, 10)으로 받을 때 각각의 구현 | 메서드 구현 전에 호출부를 읽고 인자의 shape과 반환값의 쓰임부터 확인 |
| 김건희 | Affine 역전파: 상대편 값을 곱하고 `.T`는 shape으로 정해짐 | Softmax + Cross Entropy를 묶으면 왜 (확률 − 정답)이 되는지 직접 유도 | shape부터 적고 시작하기 |
| 이강현 | 행렬 곱과 Affine forward의 shape, 미분은 "변한 양의 비율" | backward 구현과 gradient check (아직 진행 전) | (작성 예정) |

전문은 [REPORT.md](REPORT.md) 7절에 있습니다.
