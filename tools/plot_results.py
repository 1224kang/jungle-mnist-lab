"""README 2.2의 학습 loss 그래프와 예측 그림을 다시 만든다.

프로젝트 루트에서 실행: python tools/plot_results.py
(macOS의 AppleGothic 글꼴을 사용한다.)
"""
import sys; sys.path.insert(0, 'src')
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from data import load_mnist
from network import TwoLayerNet
from losses import SoftmaxWithLoss
from optimizers import SGD
from training import train

fm.fontManager.addfont('/System/Library/Fonts/Supplemental/AppleGothic.ttf')
plt.rcParams.update({'font.family': 'AppleGothic', 'axes.unicode_minus': False})
INK, MUTED, GRID, BLUE, RED = '#0f172a', '#64748b', '#e2e8f0', '#2563eb', '#dc2626'

(xtr, ytr), (xte, yte) = load_mnist()
untrained = TwoLayerNet(hidden_size=128, seed=0)
before = untrained.predict(xte[:10]); before = before.argmax(1) if before.ndim == 2 else before
m = TwoLayerNet(hidden_size=128, seed=0)
h = train(m, SoftmaxWithLoss(), SGD(lr=0.1), xtr, ytr, epochs=10, batch_size=128, seed=0, verbose=False)
p = m.predict(xte); p = p.argmax(1) if p.ndim == 2 else p
after = p[:10]
print('loss', [round(v, 4) for v in h]); print('acc', (p == yte).mean())
print('before', before, 'after', after, 'target', yte[:10])

# 1) epoch별 학습 loss
ep = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
ax.plot(ep, h, color=BLUE, lw=2, marker='o', ms=6, mec='white', mew=1.5, zorder=3)
for i in (0, 9):
    ax.annotate(f'{h[i]:.4f}', (ep[i], h[i]), textcoords='offset points',
                xytext=(10 if i == 0 else -10, 10), ha='left' if i == 0 else 'right',
                fontsize=12, color=INK, fontweight='bold')
ax.set_title('epoch별 평균 학습 loss  (SGD lr 0.1 · batch 128 · hidden 128)', loc='left', fontsize=13, color=INK, pad=12)
ax.set_xlabel('epoch', color=MUTED); ax.set_ylabel('평균 학습 loss', color=MUTED)
ax.set_xticks(ep); ax.set_ylim(0, 0.5); ax.set_xlim(0.6, 10.4)
ax.grid(axis='y', color=GRID, lw=1); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for s in ('left', 'bottom'): ax.spines[s].set_color('#cbd5e1')
ax.tick_params(colors=MUTED)
fig.tight_layout(); fig.savefig('docs/images/training_loss.png', facecolor='white'); plt.close(fig)

# 2) 테스트 이미지 10장 학습 전후 예측
fig, axes = plt.subplots(1, 10, figsize=(11, 2.3), dpi=200)
for i, ax in enumerate(axes):
    ax.imshow(xte[i].reshape(28, 28), cmap='gray_r')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#cbd5e1')
    ax.set_title(f'정답 {yte[i]}', fontsize=11, color=INK)
    ok_b, ok_a = before[i] == yte[i], after[i] == yte[i]
    ax.text(0.5, -0.16, f'전 {before[i]} {"○" if ok_b else "X"}', transform=ax.transAxes, ha='center', fontsize=10, color=MUTED if ok_b else RED)
    ax.text(0.5, -0.34, f'후 {after[i]} {"○" if ok_a else "X"}', transform=ax.transAxes, ha='center', fontsize=10, color=INK if ok_a else RED, fontweight='bold')
fig.suptitle(f'테스트 이미지 10장 예측: 학습 전 {int((before == yte[:10]).sum())}장 → 학습 후 {int((after == yte[:10]).sum())}장 정답', x=0.01, ha='left', fontsize=13, color=INK)
fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.27, wspace=0.15)
fig.savefig('docs/images/predictions.png', facecolor='white'); plt.close(fig)
