# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 301 | 5팀 | 강민서, 김건희, 이강현 | Day별로 교재 해당 장을 먼저 읽고 각자 fork의 dev 브랜치에서 직접 구현 → 단위 테스트·gradient check·selfcheck로 검증 |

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
- `dW = x.T @ dout`이 되는 이유: 곱셈 노드의 역전파는 "상대편 값"을 곱한다. W의 상대편은 x이다. shape를 맞추면 xᵀ (in, B) @ dout (B, out) = (in, out) = W.shape가 된다. 같은 이유로 dx = dout @ Wᵀ (B, in)이다.
- `db`를 batch 방향으로 합산하는 이유: 같은 b가 batch의 모든 샘플에 더해졌다. 따라서 각 샘플에서 온 gradient를 합쳐야 b 하나에 대한 gradient가 된다(`sum(axis=0)` → (out,)).
- forward 입력을 저장해야 하는 이유: backward에서 dW = xᵀ @ dout 계산에 x가 필요하다.

### 2.2 ReLU

- forward에서 저장한 mask: `x <= 0`인 위치(bool 배열). 출력은 x를 복사한 뒤 mask 위치를 0으로 만든 것이다.
- backward에서 gradient가 0이 되는 위치와 이유: forward 때 x <= 0이었던 위치이다. 그 칸은 출력이 0으로 고정되어 x를 조금 바꿔도 결과가 변하지 않으므로 국소 미분이 0이다. 양수였던 칸은 국소 미분이 1이라 dout을 그대로 통과시킨다. 원본 dout을 수정하지 않도록 복사해서 처리했다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 마지막 Affine 출력 그대로이며 범위 제한이 없다. 확률은 softmax를 거친 값으로 0~1이고 각 행의 합이 1이다.
- max-shift를 적용한 이유: exp(큰 수)는 overflow로 inf가 된다. 각 행의 최댓값을 빼면 exp 입력이 0 이하가 되어 안전하다. 분자와 분모에 같은 exp(−c)가 곱해지므로 softmax 결과는 같다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: 확률이 모두 1/10이 되어 −log(0.1) = ln(10) = 2.3026이다. 실제 초기 모델의 loss도 2.4359로 이 근처였다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: 오답 칸은 양수(점수를 내려라), 정답 칸은 음수(점수를 올려라)이고, 많이 틀릴수록 크다. forward에서 batch 평균을 냈으므로 batch_size로 나눈다. 정답이 숫자 레이블이라 one-hot을 만드는 대신 `[np.arange(B), y_true]` 위치에서 1을 뺐다. 각 행의 합은 1 − 1 = 0이다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: gradient는 loss가 가장 빨리 커지는 방향이다. 반대로 가야 loss가 줄어든다(`W ← W − lr · dW`).
- 파라미터를 제자리에서 갱신해야 하는 이유: Affine 레이어가 `params` dict와 같은 배열 객체를 공유한다. `params[key] = params[key] - ...`처럼 새 배열을 만들면 레이어는 예전 배열을 계속 써서 학습이 되지 않는다. 그래서 `-=`로 배열 내용을 직접 바꿨다.
- 한 미니배치에서 실행한 네 단계: `model.forward(x_batch, train=True)` → `criterion.forward(logits, y_batch)` → `model.backward(criterion.backward())` → `optimizer.update(model.params, model.grads)`.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Day 1 13개, Day 2 26개 통과 | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (ln 10 = 2.3026) | 출력층 forward |
| gradient check | 최대 상대 오차 | 0.00e+00 (허용 1e-6), 통과 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | 1.650 -> 0.007, 모든 파라미터 변경 | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed | 전체 불변조건 |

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
| 실행 시간 | 약 41.7초 |

학습 전 모델은 테스트 이미지 10장을 `[3 2 2 3 2 2 2 2 1 0]`으로 예측해 거의 다 틀렸다. 학습 후에는 `[7 2 1 0 4 1 4 9 6 9]`로 정답 `[7 2 1 0 4 1 4 9 5 9]` 중 9장을 맞혔다(5를 6으로 1장 틀림).

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| `Affine.forward` 테스트 값 불일치 | 행렬 곱 순서 오류 | 작은 x, W 단위 테스트 | 0으로 초기화된 `self.dW`, `self.db`를 곱하고 있었음 | `self.W`, `self.b`로 수정 후 Forward 테스트 통과 |
| `ReLU.forward`에서 `if x <= 0:` 에러 | 비교 문법 문제 | 2차원 배열 입력 | 배열 전체를 if로 판정할 수 없음 | bool mask + 불리언 인덱싱으로 수정, 테스트 통과 |
| 수치 미분이 2차원 W에서 `IndexError` | 인덱스 범위 문제 | (2, 3) 행렬 | `x[idx]`가 원소가 아니라 행을 꺼냄 | `np.nditer(multi_index)`로 칸마다 순회, 연습 코드에서 차이 1e-7 이하 |
| 노트북 `selfcheck` 셀 `UnicodeDecodeError: 'cp949'` | 내 구현 오류 | 터미널에서 `tools/selfcheck.py --all` 실행 | 제공된 노트북 코드가 한글 출력을 Windows 기본 인코딩(cp949)으로 읽음 | 터미널 실행 시 36 passed 확인 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 3~4장 | 활성화 함수, softmax overflow 대책, 교차 엔트로피, 미니배치, 수치 미분, 경사 하강법 | `practice.py`에서 예제를 직접 따라 구현 | 예제 실행, MNIST 추론 정확도 0.9352 |
| 교재 5장 | 계산 그래프, 연쇄 법칙, ReLU/Affine/Softmax-with-Loss 역전파 | `practice.py`에서 계층과 TwoLayerNet 구현 | 수치 미분과 역전파 기울기 차이 1e-7 이하 |
| 교재 6.1절 | SGD 클래스와 단점 | `SGD.update` 직접 구현 | `test_sgd.py` 통과 |
| AI (Claude) | 개념 설명(미분, 연쇄 법칙, shape), 에러 메시지 해석, 연습 코드 오타 확인. `ReLU.forward`와 `SoftmaxWithLoss.forward` 일부는 직접 시도 후 막혀 AI 코드를 참고 | 각 TODO를 먼저 직접 작성 | 단위 테스트, gradient check, `selfcheck --all` |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: Affine 역전파. 곱셈은 상대편 값을 곱하니까 dW는 x, dx는 W로 구하고, `.T`는 shape 맞춰보면 정해진다.
- 아직 설명하기 어려운 개념: Softmax+CEE를 묶으면 왜 (확률 − 정답)이 되는지. 뜻은 알겠는데 직접 유도는 아직 못 해봤다.
- 다시 구현한다면 먼저 확인할 것: shape부터 적고 시작하기. `.T` 위치랑 `axis`를 shape 적고 나서야 알았다.
