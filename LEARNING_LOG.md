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
| AI (Claude) | ReLU.forward 코드, SoftmaxWithLoss 3~4단계 코드, axis/keepdims 설명 | `pytest -k Forward` 13개 통과, `selfcheck --day 1` |

### 코드 없이 답할 질문 3개

1. Affine.forward가 x를 저장하는 이유: backward에서 dW = xᵀ @ dout 계산에 x가 필요하다.
2. logits와 확률 차이: logits는 마지막 Affine 출력 그대로(범위 제한 없음), 확률은 softmax를 거쳐 0~1이고 행 합이 1이다.
3. 모든 logits가 같으면 loss가 ln(10)인 이유: 확률이 전부 1/10이 되어 -log(0.1) = ln(10) = 2.3026이다.