# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-11-27

### 오늘 직접 구현한 것

- `Affine.forward`: 입력 x를 `self.x`에 저장하고 `x @ W + b` 반환
- `ReLU.forward`: x <= 0 인 위치를 self.mask에 저장 및  x를 복사한 뒤 mask 위치를 0으로 만들어 반환
- `SoftmaxWithLoss.forward`: 행별 max를 뺀 softmax로 확률을 구해 저장하고, 정답 칸 확률의 -log 평균(clip 하한)을 loss로 반환
- 책 1~4.2장 예제를 `practice.py`에서 따라 구현 (AND/NAND/OR/XOR, sigmoid, softmax, 3층 순전파, MNIST 추론 정확도 0.9352 등)

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - x (B, 784) → Affine1 (B, 128) → ReLU (B, 128) → Affine2 logits (B, 10) → 확률 (B, 10) → loss 스칼라
  - `np.max(logits, axis=1, keepdims=True)` → (B, 1)
- 손으로 확인한 계산:
  - 행렬 곱 `[[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]` (왼쪽 행 · 오른쪽 열)
  - softmax `[0.3, 2.9, 4.0]` → `[0.018, 0.245, 0.737]`
  - CEE: 정답 칸 확률 0.6 → -log(0.6) = 0.51, 0.1 → 2.30
- 반드시 성립해야 하는 조건:
  - 행렬 곱은 왼쪽 열 수 = 오른쪽 행 수
  - softmax 각 행의 합 = 1
  - 모든 logits가 같으면 loss = ln(10) = 2.3026

### 막힌 지점과 해결 과정

- 증상: `Affine.forward` 테스트 실패, `SyntaxError` (`// 기울기`)
- 내가 세운 가설: 주석 문법 오류
- 시도 1: `//`를 `#`으로 수정 → 해결
- 시도 2: 값 비교 실패 → `self.dW`(0으로 초기화된 기울기)를 곱하고 있었음, `self.W`로 수정 → 통과

- 증상: `ReLU.forward`에서 `if x <= 0:` 사용 시 동작 안 함
- 내가 세운 가설: 배열을 if로 비교할 수 없음
- 시도 1: `step_function` 재사용 → 조건 반대(x > 0), int형이라 mask로 못 씀
- 시도 2: 반복문으로 처리 → 2차원 입력에서 `ValueError`
- 해결 또는 다음 확인 항목: 비교 결과(bool 배열)를 그대로 mask로 쓰고 불리언 인덱싱 사용. `b = a`는 복사가 아니고 `a.copy()`여야 원본이 안 바뀜

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 2~3장 | 퍼셉트론, 활성화 함수, 행렬 곱, softmax 오버플로 대책 | `practice.py`에서 예제 실행 |
| 교재 4.2절 | 교차 엔트로피, 배치용 `y[np.arange(N), t]` | `test_softmax_with_loss.py -k Forward` 통과 |
| AI (Claude) | 이론·개념 설명 | `pytest -k Forward` 13개 통과, `selfcheck --day 1` |

### 코드 없이 답할 질문 3개

1. Affine.forward가 x를 저장하는 이유: backward에서 dW = xᵀ @ dout 계산에 x가 필요하다.
2. logits와 확률 차이: logits는 마지막 Affine 출력 그대로(범위 제한 없음), 확률은 softmax를 거쳐 0~1이고 행 합이 1이다.
3. 모든 logits가 같으면 loss가 ln(10)인 이유: 확률이 전부 1/10이 되어 -log(0.1) = ln(10) = 2.3026이다.


## Day 2 - 2026-11-30

### 오늘 직접 구현한 것

- `SoftmaxWithLoss.backward`: `y_prob`를 복사한 뒤 정답 칸(`[np.arange(B), y_true]`)에서 1을 빼고 batch_size로 나눔. 정답이 숫자 레이블이라 책의 `y - t` 대신 정답 칸만 1을 뺌
- `ReLU.backward`: `dout`을 복사한 뒤 forward 때 저장한 `self.mask` 위치를 0으로 만들어 반환 (책은 dout을 직접 수정하지만 원본 보호를 위해 복사)
- `Affine.backward`: `dW = x.T @ dout`, `db = sum(dout, axis=0)`, `dx = dout @ W.T`
- 책 4.3~5.7장 예제를 `practice.py`에서 따라 구현 (수치 미분, 경사 하강법, simpleNet, 수치 미분 TwoLayerNet, MulLayer/AddLayer, Relu/Sigmoid/Affine/SoftmaxWithLoss 계층, 오차역전파 TwoLayerNet과 기울기 확인)

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - Affine: x (B, in), W (in, out), dout (B, out) → dW = xᵀ(in, B) @ dout(B, out) = (in, out), db (out,), dx = dout(B, out) @ Wᵀ(out, in) = (B, in)
  - SoftmaxWithLoss.backward → (B, 10), ReLU.backward → dout과 같은 shape
- 손으로 확인한 계산:
  - 사과 100원 × 2개, 귤 150원 × 3개, 소비세 1.1 계산 그래프 역전파: 사과 가격 2.2, 사과 개수 110, 귤 가격 3.3, 귤 개수 165, 소비세 650
  - 연쇄 법칙: 사과 가격의 미분 = 1.1(소비세) × 1(덧셈) × 2(개수) = 2.2
  - x² 미분 = 2x: x=3에서 0.001 늘리면 넓이 9 → 9.006, 0.006 ÷ 0.001 ≈ 6
  - sigmoid 역전파: x=1, y=0.731 → 4단계 곱 = 0.197 = y(1−y)
- 반드시 성립해야 하는 조건:
  - dW.shape == W.shape, db.shape == b.shape, dx.shape == x.shape
  - 곱셈 노드는 상대편 값을, 덧셈 노드는 그대로 넘김
  - SoftmaxWithLoss.backward의 각 행 합은 1 − 1 = 0이라 dx 전체 합 ≈ 0
  - 수치 미분 기울기 ≈ 역전파 기울기 (책 예제 차이 1e-7 이하)

### 막힌 지점과 해결 과정

- 증상: 경사 하강법 예제에서 학습률이 너무 클 때(10)와 너무 작을 때(1e-10)의 출력이 똑같이 나옴
- 내가 세운 가설: 학습률이 결과에 반영되지 않음
- 시도 1: 코드 확인 → `x = init_x`는 복사가 아니라 같은 배열을 가리킴. 앞 호출이 `init_x`를 바꿔서 다음 호출이 그 값에서 출발함
- 해결 또는 다음 확인 항목: 호출마다 `init_x`를 새로 만들거나 `.copy()` 사용 (Day 1 ReLU의 `x.copy()`와 같은 이유)

- 증상: simpleNet에서 `numerical_gradient`가 `IndexError: index 2 is out of bounds for axis 0 with size 2`
- 내가 세운 가설: W가 2차원 (2,3)인데 `range(x.size)`로 1차원처럼 접근함
- 시도 1: 2차원에서 `x[idx]`는 원소가 아니라 행을 꺼낸다는 것 확인
- 해결 또는 다음 확인 항목: `np.nditer(multi_index)`로 (행, 열) 위치마다 순회하도록 변경

- 증상: 5.4 예제를 실행하는데 아무것도 출력되지 않고 멈춘 것처럼 보임
- 내가 세운 가설: 무한 루프
- 시도 1: 위쪽의 4.5 학습 루프(수치 미분 10000회)가 먼저 돌고 있었음
- 해결 또는 다음 확인 항목: 이전 장의 오래 걸리는 실행 코드는 주석 처리

- 증상: 책 예제 출력이 책과 다름 (`dtax`가 650이 아니라 1.1, MulLayer 역전파 값 이상)
- 해결: `return dx, dx` → `return dx, dy`, `print(..., tax)` → `dtax`. 그 외 `drads`/`pn.abs` 오타와 `OrderedDict` import 누락 수정

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.3~4.5절 | 수치 미분, 편미분, 기울기, 경사 하강법, 학습 알고리즘 | `practice.py`에서 예제 실행 |
| 교재 5장 | 계산 그래프, 연쇄 법칙, 덧셈·곱셈 노드, ReLU/Affine/Softmax-with-Loss 역전파 | `practice.py` 기울기 확인 차이 1e-7 이하 |
| AI (Claude) | 이론·개념 설명, 연습 코드 오타 확인 | `pytest` 26개 통과, `test_gradient_check.py` 2개 통과, `selfcheck --day 2` |

### 코드 없이 답할 질문 3개

1. dW, db, dx의 shape: 각각 W, b, x와 같다. 가중치를 `W -= lr * dW`로 갱신하려면 모양이 같아야 한다.
2. ReLU backward에서 gradient가 0이 되는 위치: forward 때 x <= 0 이었던 위치. 그 칸은 출력이 0으로 고정돼 x를 조금 바꿔도 결과가 변하지 않으므로 국소 미분이 0이다.
3. gradient check가 비교하는 두 gradient: 수치 미분(각 매개변수를 ±h 바꿔 손실 변화로 구한 값)과 오차역전파(backward로 구한 값).


## Day 3 - 2026-12-01

### 오늘 직접 구현한 것

- `SGD.update`: params의 모든 key에 대해 `params[key] -= lr * grads[key]`로 제자리 갱신
- `train()` TODO 1~4: `model.forward(x_batch, train=True)` → `criterion.forward(logits, y_batch)` → `model.backward(criterion.backward())` → `optimizer.update(model.params, model.grads)`
- `mnist_lab.ipynb` 전체 실행 (Synthetic Smoke, MNIST baseline 1회)
- `REPORT.md` 작성

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - x_batch (128, 784) → Affine1 (128, 128) → ReLU (128, 128) → logits (128, 10) → loss 스칼라
  - 파라미터: W1 (784, 128), b1 (128,), W2 (128, 10), b2 (10,) → 총 101,770개
- 손으로 확인한 계산:
  - SGD: `W ← W − lr · ∂L/∂W` (4.4절 경사 하강법과 같은 식)
  - 파라미터 수: 784×128 + 128 + 128×10 + 10 = 101,770
- 반드시 성립해야 하는 조건:
  - SGD는 새 배열을 만들지 않고 기존 배열을 바꿔야 함 (`-=`)
  - 학습이 연결되면 loss가 줄고 모든 파라미터가 바뀜 (Smoke: 1.650 → 0.007)
  - MNIST baseline: loss 0.4561 → 0.0903, 관찰 정확도 97.05%, 약 41.7초

### 막힌 지점과 해결 과정

- 증상: 터미널에 `Run All`을 입력하니 `CommandNotFoundException`
- 내가 세운 가설: 명령어 이름이 틀림
- 시도 1: Run All은 VS Code 노트북 화면의 버튼이라는 것 확인
- 시도 2: `mnist-nn` 환경에 `ipykernel`이 없어 커널 선택 불가 → `conda install -c conda-forge --override-channels ipykernel -y`, Jupyter 확장 설치
- 해결 또는 다음 확인 항목: 커널을 `mnist-nn`으로 선택 후 모두 실행. 실행 결과는 `Ctrl + S`로 저장해야 파일에 남음

- 증상: 노트북 `selfcheck` 셀에서 `UnicodeDecodeError: 'cp949' codec can't decode ...`
- 내가 세운 가설: 내 구현 오류
- 시도 1: 같은 셀의 pytest 결과는 통과, 에러는 출력을 읽는 단계에서만 발생
- 시도 2: 터미널에서 `python tools/selfcheck.py --all` 실행 → 36 passed
- 해결 또는 다음 확인 항목: 제공 노트북 코드가 한글 출력을 Windows 기본 인코딩(cp949)으로 읽어서 생긴 표시 문제. 구현과 무관

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 6.1절 | SGD 식과 클래스, optimizer 분리 이유, SGD의 단점(지그재그) | `test_sgd.py` 4개 통과 |
| 교재 4.5절·5.7절 | 학습 루프 구조 (미니배치 → 기울기 → 갱신 → 기록) | `test_training_smoke.py` 6개 통과 |
| AI (Claude) | 개념 설명, 노트북 실행 환경 설정, 에러 해석, REPORT·로그 초안 | 전체 테스트 36개, `selfcheck --all`, 노트북 실행 결과 |

### 코드 없이 답할 질문 3개

1. SGD가 파라미터 배열을 제자리에서 갱신해야 하는 이유: Affine 레이어가 params dict와 같은 배열 객체를 공유한다. 새 배열을 만들어 대입하면 레이어는 예전 배열을 계속 써서 출력이 바뀌지 않고 학습이 되지 않는다.
2. Forward, Loss, Backward, Update 순서인 이유: loss는 forward의 logits가 필요하고, backward는 forward 때 저장한 값과 loss의 gradient가 필요하며, update는 backward가 만든 grads가 필요하다. 앞 단계의 결과가 다음 단계의 입력이다.
3. loss 감소가 일반화 성능까지 보장하지 않는 이유: 학습 loss는 훈련 데이터에 대한 값이다. 훈련 데이터에만 맞춰지면(과적합) 처음 보는 시험 데이터에서는 틀릴 수 있다. 그래서 시험 데이터 정확도를 따로 확인해야 한다.