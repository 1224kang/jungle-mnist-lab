# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

> 이 보고서는 PR #72(강민서)와 PR #73(김건희)의 REPORT를 합친 것입니다. 개인 기록(5~7절)은 작성자를 표시해 두 사람 것을 모두 남겼습니다.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 301 | 5팀 | 강민서, 김건희, 이강현 | Day별로 교재 해당 장을 먼저 읽고 각자 구현 → 단위 테스트·gradient check·selfcheck로 검증 → 서로의 PR을 리뷰하고 장점을 합침 |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape (B = 128, H = 128):

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update
```

`Forward -> Loss -> Backward -> Update` 순서인 이유:

- Loss는 Forward가 만든 logits가 있어야 계산할 수 있다.
- Backward는 Forward 때 저장한 값(Affine의 x, ReLU의 mask, Softmax의 확률)과 Loss의 출력층 gradient가 있어야 시작할 수 있다.
- Update는 Backward가 채운 `grads`를 사용한다. Backward 전에 갱신하면 W가 바뀌어, 저장해 둔 forward 값과 맞지 않는 gradient가 된다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: x (B, in), W (in, out), b (out,) → out (B, out). b는 broadcasting으로 모든 행에 더해진다.
- `dW = x.T @ dout`이 되는 이유: 곱셈 노드의 역전파는 입력 신호를 서로 바꿔서, 즉 "상대편 값"을 곱해서 하류로 흘린다. W의 상대편은 x이다. 행렬곱이므로 shape를 맞추기 위해 전치 행렬을 쓴다: xᵀ (in, B) @ dout (B, out) = (in, out) = W.shape. 같은 이유로 dx = dout @ Wᵀ (B, in)이다.
- `db`를 batch 방향으로 합산하는 이유: 덧셈 노드의 역전파는 들어온 gradient를 그대로 흘린다. 같은 b가 batch의 모든 샘플에 더해졌으므로, 각 샘플에서 온 gradient를 합쳐야 b 하나에 대한 gradient가 된다(`sum(axis=0)` → (out,)).
- forward 입력을 저장해야 하는 이유: backward에서 dW = xᵀ @ dout 계산에 forward 때의 x가 필요하다.

### 2.2 ReLU

- forward에서 저장한 mask: `x <= 0`이어서 0으로 바뀌어야 하는 위치(bool 배열). 출력은 x를 복사한 뒤 mask 위치를 0으로 만든 것이다.
- backward에서 gradient가 0이 되는 위치와 이유: forward 때 x <= 0이었던 위치이다. 그 칸은 출력이 0으로 고정되어 x를 조금 바꿔도 결과가 변하지 않으므로 국소 미분이 0이다. 양수였던 칸은 국소 미분이 1이라 dout을 그대로 통과시킨다.
- 넘겨받은 `dout`을 직접 고치지 않고 `dout.copy()`를 고쳐서 반환한다. 예를 들어 `dout = [3, 5, -2]`, mask `[True, False, True]`이면 반환값은 `[0, 5, 0]`이고 호출 뒤에도 `dout`은 `[3, 5, -2]`이다. 호출한 쪽이 `dout`을 다시 써도 값이 바뀌지 않는다. (PR #73 방식을 채택)

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 마지막 Affine 출력 그대로, 즉 각 숫자일 점수이며 범위 제한이 없다. 확률은 softmax로 정규화한 값으로 0~1이고 각 행(샘플)의 합이 1이다.
- max-shift를 적용한 이유: exp(큰 양수)는 overflow로 inf가 된다. 각 행의 최댓값을 빼면 exp 입력이 0 이하가 되어 가장 큰 지수 항이 1이 된다. 예: `[1000, 1001, 1002]` → `[-2, -1, 0]`. 분자와 분모에 같은 exp(−c)가 곱해지므로 softmax 결과는 같다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: 확률이 모두 1/10이 되어 −log(0.1) = ln(10) = 2.3026이다. 실제 초기 모델의 loss도 2.4359로 이 근처였다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: 오답 칸은 양수(점수를 내려라), 정답 칸은 음수(점수를 올려라)이고, 많이 틀릴수록 크다. forward에서 batch 평균을 냈으므로 batch_size로 나눠 평균 gradient를 구한다. 정답이 숫자 레이블이라 one-hot을 만드는 대신 확률의 복사본에서 `[np.arange(B), y_true]` 위치만 1을 뺐다. 각 행의 합은 1 − 1 = 0이다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: gradient는 loss가 가장 빨리 커지는 방향이다. 반대로 가야 loss가 줄어든다(`W ← W − lr · dW`).
- 파라미터를 제자리에서 갱신해야 하는 이유: Affine 레이어가 `params` dict와 같은 배열 객체를 공유한다. `params[key] = params[key] - ...`처럼 새 배열을 만들면 레이어는 예전 배열을 계속 써서 학습이 되지 않는다. 그래서 `-=`로 배열 내용을 직접 바꿨다.
- 한 미니배치에서 실행한 네 단계: `model.forward(x_batch, train=True)` → `criterion.forward(logits, y_batch)` → `model.backward(criterion.backward())` → `optimizer.update(model.params, model.grads)`.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | Affine·ReLU·SoftmaxWithLoss | Day 1 테스트 13개 통과 | 손계산 값과 순전파 결과가 일치하고 배열 shape이 맞는지 확인했다. |
| 초기 loss | 학습 전 모델에 MNIST 훈련 이미지 128장 입력 | `2.4359`, 균등 확률의 이론값 `ln(10) ≈ 2.3026` | 초기 모델의 교차 엔트로피를 계산하고 균등 확률일 때의 손실과 비교했다. |
| gradient check | MNIST 훈련 이미지 8장, 파라미터 배열마다 6곳 검사 | 통과, 출력된 최대 상대 오차 `0.00e+00` (허용 오차 `1e-6`) | 역전파로 계산한 gradient를 수치 미분과 비교했다. |
| 학습 Smoke | 인공 데이터 1,000개, Adam(`lr=0.001`), 5 epochs, batch size 128 | `1.650 → 0.007`, `all parameters changed: True` | 평균 학습 손실이 줄었고 모든 파라미터 배열에서 값의 변화가 있었다. |
| 전체 테스트 | `python tools/selfcheck.py --all` | 36개 통과, 순전파 shape 확인 | 레이어, gradient check, SGD, 학습 루프가 제공된 테스트를 통과했다. |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% |
| 실행 시간 | 약 2.1초(강민서, macOS) / 약 41.7초(김건희, Windows) |

두 사람의 실행 결과(loss, 정확도)는 같았고, 실행 시간만 기기에 따라 달랐다.

학습 전 모델은 테스트 이미지 10장을 `[3 2 2 3 2 2 2 2 1 0]`으로 예측해 거의 다 틀렸다. 학습 후에는 `[7 2 1 0 4 1 4 9 6 9]`로 정답 `[7 2 1 0 4 1 4 9 5 9]` 중 9장을 맞혔다(5를 6으로 1장 틀림).

## 5. 오류와 해결 과정

| 작성자 | 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- | --- |
| 강민서 | `TypeError`가 발생하며 학습이 중단됐다. | 손실을 계산하는 줄에서 `criterion`을 호출하는 방식을 확인했다. | 미니배치 하나의 `logits`와 `y_batch`를 넘기는 호출을 클래스 정의와 대조했다. | `SoftmaxWithLoss` 인스턴스를 함수처럼 호출했다. 손실 계산은 `forward()`에 구현돼 있었다. | `criterion.forward(logits, y_batch)`로 수정했다. Synthetic Smoke에서 손실이 `1.650 → 0.007`로 감소했고, `all parameters changed: True`를 확인했다. |
| 강민서 | Gradient check에서 최대 상대 오차가 `3.21e-05`로 허용 오차 `1e-6`을 넘었다. | `SoftmaxWithLoss`의 순전파 손실과 역전파 공식이 서로 맞는지 확인했다. | 실패한 테스트의 입력은 `(8, 784)`였고, 정답 확률 `p` 하나를 기준으로 두 손실식을 비교했다. | 순전파는 `-log(p + 1e-7)`을 계산했고, 역전파는 `-log(p)`의 미분을 사용했다. | `np.clip`의 반환값을 `log`에 넣도록 수정했다. gradient check가 통과했고 최대 상대 오차는 `0.00e+00`이었다. |
| 김건희 | 수치 미분이 2차원 W에서 `IndexError` | 인덱스 범위 문제 | (2, 3) 행렬 | 교재 예제를 따라 치며 공부하던 중 4.4절의 1차원용 `numerical_gradient`를 2차원 W에 재사용함. 2차원에서 `x[i]`는 원소가 아니라 행을 꺼내서, 행이 2개뿐인 W에서 `x[2]`가 범위를 벗어남 | `np.nditer(multi_index)`로 (행, 열) 칸마다 순회, 역전파 기울기와 차이 1e-7 이하 |
| 김건희 | `ReLU.forward`에서 `if x <= 0:` 에러 | 비교 문법 문제 | 2차원 배열 입력 | 배열 전체를 if로 판정할 수 없음 | bool mask + 불리언 인덱싱으로 수정, 테스트 통과 |
| 김건희 | 노트북 `selfcheck` 셀 `UnicodeDecodeError: 'cp949'` | 내 구현 오류 | 터미널에서 `tools/selfcheck.py --all` 실행 | 제공된 노트북 코드가 한글 출력을 Windows 기본 인코딩(cp949)으로 읽음 | 터미널 실행 시 36 passed 확인 |

## 6. 참고와 AI 사용 기록

| 작성자 | 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- | --- |
| 강민서 | AI | `self.y_true`의 형태와 정답 클래스 위치에서 1을 빼는 이유를 물었다. | 확률을 복사하고 정답 위치에서 1을 빼는 코드를 작성했다. 처음에는 확률 배열에서 정답 클래스 번호 배열을 직접 뺐다. | 샘플마다 정답 열 하나만 복사본에서 바꾸고, 그 복사본을 배치 크기로 나누도록 수정했다. Day 2 테스트 26개가 통과했다. |
| 강민서 | AI | `np.clip` 사용법과 `np.sum()`으로 배치 평균을 유지하는 방법을 물었다. | 정답 확률에 `1e-7`을 더하는 식을 작성했고, 이후 원래 확률에 `np.clip` 결과를 더하는 식도 시도했다. | `np.clip`이 반환한 확률만 `np.log()`에 넣고 `np.sum(...) / batch_size`를 유지했다. gradient check 통과를 확인했다. |
| 강민서 | AI, 제공 테스트 | 딕셔너리 키 순회와 NumPy 배열의 제자리 갱신을 참고했다. | `for key in params`와 `-=`로 `SGD.update()`를 작성했다. | `test_sgd.py`의 기대값과 배열 객체 동일성 검사(`is`)를 확인했다. SGD와 학습 Smoke 테스트 10개가 통과했다. |
| 김건희 | 교재 3~4장 | 활성화 함수, softmax overflow 대책, 교차 엔트로피, 미니배치, 수치 미분, 경사 하강법 | 개인 연습 코드(`practice.py`, PR #73)에서 예제를 직접 따라 구현 | 예제 실행, MNIST 추론 정확도 0.9352 |
| 김건희 | 교재 5장 | 계산 그래프, 연쇄 법칙, ReLU/Affine/Softmax-with-Loss 역전파 | 개인 연습 코드에서 계층과 TwoLayerNet 구현 | 수치 미분과 역전파 기울기 차이 1e-7 이하 |
| 김건희 | 교재 6.1절 | SGD 클래스와 단점 | `SGD.update` 직접 구현 | `test_sgd.py` 통과 |
| 김건희 | AI | 개념 설명(미분, 연쇄 법칙, shape), 에러 메시지 해석, 연습 코드 오타 확인 | 각 TODO를 먼저 직접 작성 | 단위 테스트, gradient check, `selfcheck --all` |
| 공통 | PR #73 리뷰 | `ReLU.backward`의 `dout.copy()` 방식과 코드 스타일 | PR #72에서는 `dout`을 제자리에서 수정 | 변경 후 전체 테스트 36개 통과, MNIST 결과(97.05%) 동일 |

## 7. 회고

### 강민서

- 이제 코드와 shape으로 설명할 수 있는 개념: 처음에는 여러 이미지를 한 번에 처리할 때 배열의 shape가 어떻게 달라지는지 헷갈렸다. 각 층의 입력/출력을 따라가면서 (B,784)인 미니배치가 (B,10)인 logits로 바뀌고, 샘플별 손실이 하나의 배치 평균으로 모이는 과정을 설명할 수 있게 됐다. 
- 아직 설명하기 어려운 개념: SoftmaxWithLoss에서 정답을 클래스 번호 (B,)로 받을 때와 원핫 벡터(B,10)로 받을 때, 정답 위치를 선택하고 gradient를 계산하는 코드를 각각 어떻게 작성해야 하는지 더 공부가 필요하다. 
- 다시 구현한다면 먼저 확인할 것: 메서드를 구현하기 전에 호출부를 읽고, 어떤 인자를 어떤 shape로 받는지와 반환값을 어디서 사용하는지 확인하겠다. 예를 들어 학습루프에서는 criterion.forward(logits,y_batch)가 손실을 계산하고, criterion.backward()는 그때 저장한 확률과 정답을 사용한다. 


### 김건희

- 이제 코드와 shape으로 설명할 수 있는 개념: 역전파. 각 층은 뒤에서 받은 기울기(dout)에 자기 국소 미분만 곱해서 앞으로 넘기면 된다. 덧셈은 그대로, 곱셈은 상대편 값을 곱하고, ReLU는 mask로 막는다. 그래서 출력층의 (확률 − 정답)이 ReLU를 거쳐 Affine에서 dW = xᵀ @ dout, dx = dout @ Wᵀ로 나뉘는 흐름을 shape로 따라갈 수 있다.
- 아직 설명하기 어려운 개념: SGD는 방향마다 기울기가 다르면 지그재그로 움직여 비효율적이라는 단점을 살펴봤다. 이 단점을 개선하는 모멘텀, AdaGrad, Adam이라는 방법이 있다는 건 알지만, 각각 어떻게 동작하는지는 아직 몰라서 더 공부가 필요하다.
- 다시 구현한다면 먼저 확인할 것: 수치 미분 학습을 10000회로 바로 돌렸다가 끝나지 않아서 멈춘 줄 알았다. 큰 실행 전에 반복 횟수와 데이터를 줄여서 한 번 돌아가는지부터 확인하겠다.
