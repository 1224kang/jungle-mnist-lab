# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-11-27

### 오늘 직접 구현한 것

- `Affine.forward`에서 입력 `x`를 저장하고 `x @ W + b`를 계산했다.
- `ReLU.forward`에서 `x <= 0`인 위치를 마스크로 저장하고, 입력을 복사한 뒤 해당 위치를 0으로 만들었다.
- `SoftmaxWithLoss.forward`에서 샘플별 최댓값을 빼고 softmax 확률을 계산했다. 정답 클래스의 확률로 배치 평균 교차 엔트로피를 구했다.

### 오늘 확인한 shape와 수식

- 입력/출력 shape: `x (B, 784) → Affine 1 (B, H) → ReLU (B, H) → Affine 2 (B, 10) → loss (스칼라)`.
- 손으로 확인한 계산: 한 샘플의 logit 10개가 모두 같으면 클래스별 확률은 `1/10`이고 손실은 `-log(1/10) ≈ 2.3026`이다.
- 반드시 성립해야 하는 조건: 샘플마다 클래스 확률의 합이 1이다. ReLU 출력은 입력과 shape이 같고, Affine의 `b`는 배치의 모든 행에 더해진다.

### 막힌 지점과 해결 과정

- 증상: 보고서에 max-shift가 필요한 이유를 설명할 때 지수 함수가 overflow하는 방향을 헷갈렸다.
- 내가 세운 가설: 큰 음수 쪽에서 overflow가 생긴다고 생각했다.
- 시도 1: 구현에서 샘플별 최댓값을 빼도록 `axis=1`을 사용했다.
- 시도 2: 제공 테스트의 입력 `[1000, 1001, 1002]`에 max-shift를 적용하면 `[-2, -1, 0]`이 되어 지수 함수에 들어가는 값의 범위를 설명할 수 있다.
- 해결 또는 다음 확인 항목: 큰 양수가 overflow를 일으킬 수 있다. 최댓값을 빼면 가장 큰 지수 항이 1이 된다. `python tools/selfcheck.py --day 1`의 결과와 균등 logits에서 측정한 손실을 보고서에 기록한다.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI 코드 설명 | 샘플별 확률 합과 max-shift가 지수 계산을 안정화하는 이유 | softmax의 `axis=1`과 순전파 테스트의 균등 logits 및 큰 logits 예제를 대조했다. |

### 코드 없이 답할 질문 3개

1. `Affine.forward`에서 입력 `x`를 저장하는 이유는 무엇인가?
2. Logits와 확률은 어떻게 다른가?
3. 한 샘플의 logit 10개가 모두 같을 때 손실이 `ln(10)`인 이유는 무엇인가?

## Day 2 - 2026-11-28

### 오늘 직접 구현한 것

- `Affine.backward`에서 `dW = x.T @ dout`, `db = dout.sum(axis=0)`, `dx = dout @ W.T`를 계산했다.
- `ReLU.backward`에서 저장한 마스크를 사용해 순전파 입력이 0 이하였던 위치의 gradient를 0으로 만들었다.
- `SoftmaxWithLoss.backward`에서 확률을 복사하고, 각 행의 정답 클래스 위치에서 1을 뺀 뒤 배치 크기로 나눴다.

### 오늘 확인한 shape와 수식

- 입력/출력 shape: Affine의 입력이 `(B, D)`, 출력 gradient가 `(B, M)`이면 `dW`, `db`, `dx`는 각각 `(D, M)`, `(M,)`, `(B, D)`이다. SoftmaxWithLoss에서 나오는 `dlogits`는 logits와 같은 `(B, 10)`이다.
- 손으로 확인한 계산: `dout`의 두 행이 `[1, 0, -1]`, `[2, 1, 0]`이면 `db`는 열별 합인 `[3, 1, -1]`이다. 한 샘플의 확률이 `[0.2, 0.7, 0.1]`이고 두 번째 클래스가 정답이면 배치 평균 적용 전 gradient는 `[0.2, -0.3, 0.1]`이다.
- 반드시 성립해야 하는 조건: `dW`, `db`, `dx`는 각각 `W`, `b`, `x`와 shape이 같다. SoftmaxWithLoss의 backward 전후에 저장된 확률은 그대로이고, 출력 gradient의 각 행 합은 0에 가깝다.

### 막힌 지점과 해결 과정

- 증상: 처음에는 `batch_size`를 할당하기 전에 사용했고, gradient를 구할 때 확률 배열에서 `self.y_true`를 직접 빼려 했다. 이후 gradient check에서 최대 상대 오차 `3.21e-05`가 보고됐다.
- 내가 세운 가설: 정답 레이블 배열을 확률에서 직접 빼도 정답 위치가 보정될 거라고 생각했다.
- 시도 1: `self.y_true`가 샘플별 정답 클래스 번호임을 확인했다. 배치 크기를 먼저 구하고, 행 번호와 정답 클래스 번호를 함께 사용해 복사본의 해당 원소에서만 1을 뺐다.
- 시도 2: gradient check 실패 후 `forward`의 `log(p + 1e-7)`과 `backward`가 가정하는 `log(p)`의 미분값을 비교했다.
- 해결 또는 다음 확인 항목: 정답 확률에 `np.clip`을 적용하고 반환된 값을 `log`에 바로 넣도록 수정했다. 수정 후 최대 상대 오차는 `python -m pytest tests/test_gradient_check.py -v -s`로 확인해 기록한다.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI 코드 리뷰 | `copy()`로 원본 확률 보존하기, 클래스 번호로 정답 위치 고르기, `np.clip`으로 하한 적용하기 | 구현이 `y_prob`의 복사본에만 정답 위치 보정을 적용하는지, `log`에 보정된 확률만 전달하는지 코드에서 확인했다. 수정 후 gradient check 결과는 기록할 예정이다. |
| 제공 테스트 | Affine의 gradient 값과 shape, 수치 미분과 역전파의 비교 | AI가 실행한 `tests/test_affine.py`에서 8개가 통과했다. 이후 gradient check 실패 메시지에서 최대 상대 오차 `3.21e-05`를 확인했다. |

### 코드 없이 답할 질문 3개

1. 왜 `dW`와 `db`를 계산할 때 배치의 모든 샘플이 기여하는가?
2. ReLU backward는 순전파에서 저장한 마스크를 어떻게 재사용하는가?
3. Gradient check는 어떤 두 값을 비교하며, `log(p + 1e-7)`이 왜 차이를 만드는가?

## Day 3 - 2026-11-30

### 오늘 직접 구현한 것

- `SGD.update`에서 `params`의 모든 키를 순회하며 같은 키의 gradient에 학습률을 곱해 파라미터 배열에서 제자리로 뺐다.
- `train()`에서 미니배치마다 `Forward → Loss → Backward → Update`를 연결했다. `criterion.backward()`가 만든 `dlogits`를 `model.backward()`에 전달하고, 채워진 `model.grads`로 파라미터를 갱신했다.

### 오늘 확인한 shape와 수식

- 입력/출력 shape: 미니배치의 logits와 `dlogits`는 `(B, 10)`, 배치 손실은 스칼라이다. `model.grads[key]`는 `model.params[key]`와 shape이 같다.
- 손으로 확인한 계산: 파라미터가 `1.0`, gradient가 `1.0`, 학습률이 `0.1`이면 갱신된 값은 `1.0 - 0.1 × 1.0 = 0.9`이다.
- 반드시 성립해야 하는 조건: 각 파라미터는 같은 키의 gradient로 갱신한다. Affine과 `params`가 공유하는 배열 객체는 갱신 전후에 동일하다. `loss_history`에는 epoch마다 평균 손실 하나가 들어간다.

### 막힌 지점과 해결 과정

- 증상: SGD 코드를 추가한 뒤에도 루프 다음에 `NotImplementedError`가 남아 있었다. 학습 루프에서는 `TypeError: 'SoftmaxWithLoss' object is not callable`이 발생했다.
- 내가 세운 가설: 갱신 계산과 별개로 함수가 끝나는 지점과 손실 함수의 호출 방식에 문제가 있는지 살펴봤다.
- 시도 1: SGD의 갱신 루프 뒤에 있던 `raise NotImplementedError(...)`를 제거했다.
- 시도 2: `criterion(logits, y_batch)`를 `criterion.forward(logits, y_batch)`로 바꿨다. `forward`가 저장한 확률과 정답을 뒤의 `criterion.backward()`가 사용하도록 했다.
- 해결 또는 다음 확인 항목: `python tools/selfcheck.py --day 3`으로 SGD와 인공 데이터 학습을 확인한다. loss 감소와 파라미터 변화를 확인한 뒤 전체 테스트와 MNIST baseline 결과를 기록한다.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI 코드 리뷰 | NumPy의 제자리 갱신, 딕셔너리의 키 순회, 객체 호출과 `forward()` 호출의 차이 | `params`와 Affine이 같은 배열을 넘겨받는 코드를 읽고, 현재 갱신에 `-=`를 쓰는지 확인했다. 손실 호출 형식은 제공된 gradient check의 `criterion.forward(...)`와 대조했다. |

### 코드 없이 답할 질문 3개

1. 왜 SGD는 gradient를 빼며, 이 프로젝트에서 배열을 제자리에서 갱신해야 하는 이유는 무엇인가?
2. 한 미니배치에서 `Forward → Loss → Backward → Update`가 이 순서로 실행되는 이유는 무엇인가?
3. 인공 데이터에서 학습 손실이 줄어드는 걸 확인하면 무엇을 알 수 있으며, 새 데이터에서의 성능은 어떻게 확인하는가?
