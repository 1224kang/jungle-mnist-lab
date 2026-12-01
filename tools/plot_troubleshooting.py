"""README 3절(트러블슈팅 및 관련 실험)의 그림을 다시 만든다.

프로젝트 루트에서 실행: python tools/plot_troubleshooting.py
(macOS의 Apple SD Gothic Neo 글꼴을 사용한다.)

만드는 그림
  docs/images/ts_gradcheck_positions.png  3.1 하한 방식별, 검사한 위치마다의 상대 오차
  docs/images/ts_gradcheck_samples.png    3.1 샘플별 정답 확률 p와 어긋남 1e-7/p
  docs/images/ts_relu_dout.png            3.2 backward 호출 뒤 dout 배열
  docs/images/ts_numgrad_index.png        3.3 W[idx]와 nditer가 고르는 칸 비교
"""
import sys

sys.path.insert(0, "src")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator

from activations import ReLU
from losses import SoftmaxWithLoss
from network import TwoLayerNet

fm.fontManager.addfont("/System/Library/Fonts/AppleSDGothicNeo.ttc")  # AppleGothic은 [ ]가 〔 〕처럼 보임
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "mathtext.fontset": "dejavusans"})

INK, MUTED, GRID, EDGE = "#0f172a", "#64748b", "#e2e8f0", "#cbd5e1"
BLUE, ORANGE, GRAY, RED = "#2563eb", "#ea580c", "#94a3b8", "#dc2626"
OUT = "docs/images/"


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(EDGE)
    ax.tick_params(colors=MUTED)


def log_ticks(axis):
    """log 눈금을 1e-6처럼 평범한 글자로 표시한다 (AppleGothic에 수식용 빼기 기호가 없음)."""
    axis.set_major_locator(LogLocator(base=10))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}"))


def save(fig, name):
    fig.savefig(OUT + name, dpi=200, facecolor="white")
    plt.close(fig)


# ───────────────────────── 3.1 gradient check ─────────────────────────
class PlusEpsLoss(SoftmaxWithLoss):
    """처음 구현했던 방식: 정답 확률에 1e-7을 더한 뒤 log를 취한다."""

    def forward(self, logits, y_true):
        exp_scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        self.y_prob = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        self.y_true = y_true
        batch_size = logits.shape[0]
        return -np.sum(np.log(self.y_prob[np.arange(batch_size), y_true] + 1e-7)) / batch_size


def relative_errors(loss_cls, x, y, num_checks=6, eps=1e-5, seed=0):
    """training.gradient_check와 같은 위치를 검사하되, atol 없이 실제 상대 오차를 모두 돌려준다."""
    model, criterion = TwoLayerNet(hidden_size=16, seed=0), loss_cls()
    rng = np.random.default_rng(seed)
    criterion.forward(model.forward(x, train=True), y)
    model.backward(criterion.backward())
    analytic = {k: np.array(v, copy=True) for k, v in model.grads.items()}
    errors = []
    for key, param in model.params.items():
        for _ in range(num_checks):
            index = tuple(int(rng.integers(0, size)) for size in param.shape)
            original = param[index]
            param[index] = original + eps
            loss_plus = criterion.forward(model.forward(x, train=True), y)
            param[index] = original - eps
            loss_minus = criterion.forward(model.forward(x, train=True), y)
            param[index] = original
            numeric = (loss_plus - loss_minus) / (2 * eps)
            a = analytic[key][index]
            errors.append(abs(numeric - a) / (abs(numeric) + abs(a)))
    return np.array(errors)


rng = np.random.default_rng(0)
x = rng.standard_normal((8, 784))
y = rng.integers(0, 10, 8)

err_eps = relative_errors(PlusEpsLoss, x, y)
err_clip = relative_errors(SoftmaxWithLoss, x, y)
print(f"[3.1] +1e-7 최대 {err_eps.max():.2e}, 허용 초과 {int((err_eps > 1e-6).sum())}/{len(err_eps)}곳")
print(f"[3.1] clip  최대 {err_clip.max():.2e}, 허용 초과 {int((err_clip > 1e-6).sum())}/{len(err_clip)}곳")

fig, ax = plt.subplots(figsize=(9, 3.4))
jitter = np.random.default_rng(1).uniform(-0.12, 0.12, len(err_eps))
for row, (errs, color) in enumerate([(err_clip, BLUE), (err_eps, ORANGE)]):
    ax.scatter(np.maximum(errs, 1e-13), row + jitter, s=46, color=color, edgecolor="white", lw=1, zorder=3)
ax.axvline(1e-6, color=INK, lw=1.2, ls="--", zorder=2)
ax.text(1e-6, 1.55, " 허용 오차 1e-6", color=INK, fontsize=11, va="center")
ax.set_xscale("log")
log_ticks(ax.xaxis)
ax.set_xlim(1e-13, 1e-3)
ax.set_ylim(-0.6, 1.8)
ax.set_yticks([0, 1])
ax.set_yticklabels([f"clip(p, 1e-7, 1)\n최대 {err_clip.max():.0e}", f"p + 1e-7\n최대 {err_eps.max():.2e}"], fontsize=11, color=INK)
ax.set_xlabel("상대 오차 (log 눈금)", color=MUTED)
ax.set_title(f"검사한 {len(err_eps)}개 위치의 상대 오차: 하한 방식만 바꿔 비교", loc="left", fontsize=13, color=INK, pad=10)
style(ax, "x")
fig.tight_layout()
save(fig, "ts_gradcheck_positions.png")

model, criterion = TwoLayerNet(hidden_size=16, seed=0), SoftmaxWithLoss()
criterion.forward(model.forward(x, train=True), y)
p = criterion.y_prob[np.arange(len(y)), y]
gap = 1 - p / (p + 1e-7)

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.scatter(p, gap, s=60, color=ORANGE, edgecolor="white", lw=1.2, zorder=3)
ax.axhline(1e-6, color=INK, lw=1.2, ls="--", zorder=2)
ax.text(0.03, 1e-6, "허용 오차 1e-6", color=INK, fontsize=11, va="bottom", ha="left")
lo = np.argsort(p)[:2]
ax.annotate(f"p ≈ 0.003인 샘플 2개: {gap[lo[0]]:.1e}, {gap[lo[1]]:.1e}", (p[lo[1]], gap[lo[1]]),
            textcoords="offset points", xytext=(14, 0), fontsize=11, color=INK, va="center")
ax.set_yscale("log")
log_ticks(ax.yaxis)
ax.set_xlim(0, 0.1)
ax.set_ylim(5e-7, 1e-4)
ax.set_xlabel("샘플의 정답 확률 p", color=MUTED)
ax.set_ylabel("어긋남 1 - p/(p + 1e-7)", color=MUTED)
ax.set_title("정답 확률이 작은 샘플일수록 +1e-7 때문에 크게 어긋난다 (샘플 8개)", loc="left", fontsize=13, color=INK, pad=10)
style(ax)
fig.tight_layout()
save(fig, "ts_gradcheck_samples.png")


# ───────────────────────── 3.2 ReLU backward ─────────────────────────
class InPlaceReLU(ReLU):
    """처음 구현했던 방식: 넘겨받은 dout을 직접 고쳐서 그대로 반환한다."""

    def backward(self, dout):
        dout[self.mask] = 0
        dx = dout
        return dx


x3 = np.array([-1.0, 2.0, -3.0])
dout0 = np.array([3.0, 5.0, -2.0])
after = {}
for name, cls in [("inplace", InPlaceReLU), ("copy", ReLU)]:
    relu = cls()
    relu.forward(x3)
    d = dout0.copy()
    relu.backward(d)
    after[name] = d
print("[3.2] 호출 뒤 dout:", after)

rows = [
    ("호출 전 dout", dout0, dout0, BLUE),
    ("제자리 수정: 호출 뒤 dout", after["inplace"], dout0, ORANGE),
    ("copy: 호출 뒤 dout", after["copy"], dout0, BLUE),
]
fig, ax = plt.subplots(figsize=(9, 3.0))
for r, (label, vals, ref, color) in enumerate(rows):
    yy = 2 - r
    ax.text(-0.25, yy + 0.4, label, ha="right", va="center", fontsize=12, color=INK)
    for c, v in enumerate(vals):
        changed = v != ref[c]
        ax.add_patch(Rectangle((c * 1.1, yy), 1, 0.8, facecolor="#fff1f2" if changed else "#f8fafc",
                               edgecolor=RED if changed else EDGE, lw=2 if changed else 1.2))
        ax.text(c * 1.1 + 0.5, yy + 0.4, f"{v:g}", ha="center", va="center", fontsize=14,
                color=RED if changed else INK, fontweight="bold")
    note = "← 호출한 쪽 배열이 바뀜" if r == 1 else ("← 그대로" if r == 2 else "mask = [True, False, True]")
    ax.text(3.45, yy + 0.4, note, va="center", fontsize=11, color=RED if r == 1 else MUTED)
ax.set_xlim(-3.6, 6.3)
ax.set_ylim(-0.2, 3.0)
ax.axis("off")
ax.set_title("relu.backward(dout) 호출 뒤, 넘겨준 dout 배열", loc="left", fontsize=13, color=INK)
fig.tight_layout()
save(fig, "ts_relu_dout.png")


# ───────────────────────── 3.3 수치 미분 IndexError ─────────────────────────
W = np.arange(6, dtype=float).reshape(2, 3)
picked = []
for idx in range(W.size):
    try:
        picked.append(W[idx])
    except IndexError as e:
        print(f"[3.3] idx={idx}: IndexError: {e}")
        break
it = np.nditer(W, flags=["multi_index"])
order = [it.multi_index for _ in it]
print("[3.3] W[idx]:", [list(r) for r in picked], " nditer 순서:", order)

fig, (axl, axr) = plt.subplots(1, 2, figsize=(11, 3.9))
CW, CH, GAP = 1.0, 0.8, 0.1


def cell(ax, c, r, text, face, edge, lw=1.2, color=INK, ls="-", size=14):
    x0, y0 = c * (CW + GAP), -r * (CH + GAP)
    ax.add_patch(Rectangle((x0, y0), CW, CH, facecolor=face, edgecolor=edge, lw=lw, ls=ls))
    ax.text(x0 + CW / 2, y0 + CH / 2, text, ha="center", va="center", fontsize=size, color=color)


# 왼쪽: 번호 하나로 고르면 행 전체
for r in range(3):
    for c in range(3):
        if r < 2:
            cell(axl, c, r, f"{W[r, c]:g}", "#fff7ed", ORANGE, lw=1.6)
        else:
            cell(axl, c, r, "", "white", RED, lw=1.6, ls="--")
for r, (label, color) in enumerate([("idx = 0 → W[0] = 첫 번째 행 전체", INK),
                                     ("idx = 1 → W[1] = 두 번째 행 전체", INK),
                                     ("idx = 2 → W[2] 없음 → IndexError", RED)]):
    axl.text(3 * (CW + GAP) + 0.15, -r * (CH + GAP) + CH / 2, label, va="center", fontsize=11.5, color=color)
axl.set_title("1차원용 코드: W[idx]  (번호 하나 → 행)", loc="left", fontsize=13, color=INK)
axl.set_xlim(-0.1, 7.4)
axl.set_ylim(-2 * (CH + GAP) - 0.1, CH + 0.1)
axl.axis("off")

# 오른쪽: (행, 열)로 고르면 칸 하나씩
for k, (r, c) in enumerate(order):
    cell(axr, c, r, "", "#eff6ff", BLUE, lw=1.6)
    x0, y0 = c * (CW + GAP), -r * (CH + GAP)
    axr.text(x0 + CW / 2, y0 + CH * 0.62, f"{k + 1}번째", ha="center", va="center", fontsize=12, color=BLUE, fontweight="bold")
    axr.text(x0 + CW / 2, y0 + CH * 0.28, f"({r}, {c})", ha="center", va="center", fontsize=11, color=MUTED)
axr.text(3 * (CW + GAP) + 0.15, CH / 2, "6칸을 하나씩\n순서대로 바꿔 봄", va="center", fontsize=11.5, color=INK)
axr.set_title("고친 코드: np.nditer의 multi_index  (행, 열 → 칸)", loc="left", fontsize=13, color=INK)
axr.set_xlim(-0.1, 5.6)
axr.set_ylim(-2 * (CH + GAP) - 0.1, CH + 0.1)
axr.axis("off")

fig.suptitle("W의 shape이 (2, 3)일 때, 수치 미분이 바꿔 보는 위치", x=0.01, ha="left", fontsize=14, color=INK)
fig.tight_layout()
save(fig, "ts_numgrad_index.png")
