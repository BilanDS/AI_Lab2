from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

img_dir = Path("dataset_cdw_v1/images")
stats_dir = Path("dataset_cdw_v1/stats")
stats_dir.mkdir(parents=True, exist_ok=True)


def get_detail_score(path):
    """Оцінює деталізацію та відсутність зелені, щоб відібрати найнасиченіші плитки."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    green_ratio = np.mean((g > r * 1.15) & (g > b * 1.15) & (g > 50))
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    return float(np.var(lap)) * (1.0 - green_ratio)


candidates = []
for scene_idx in range(1, 6):
    scene_prefix = f"scene_{scene_idx:02d}_t"
    scene_files = sorted(img_dir.glob(f"{scene_prefix}*.png"))
    scored = sorted(scene_files, key=get_detail_score, reverse=True)
    picks = [scored[i] for i in [0, min(4, len(scored) - 1), min(9, len(scored) - 1)]]
    candidates.extend(picks)

fig, axes = plt.subplots(5, 3, figsize=(10, 14))
for idx, (ax, p) in enumerate(zip(axes.flat, candidates)):
    ax.imshow(Image.open(p))
    col_idx = idx % 3
    ax.set_title(f"[{col_idx}] {p.name}", fontsize=9, fontweight="bold")
    ax.axis("off")

plt.suptitle("Обери по 1 найкращій плитці (0, 1 або 2) для кожного рядка-сцени та закрий вікно", fontsize=11)
plt.tight_layout()
plt.show()

chosen = []
for scene_idx in range(1, 6):
    row_files = candidates[(scene_idx - 1) * 3 : scene_idx * 3]
    names = ", ".join([f"{i}={p.name}" for i, p in enumerate(row_files)])
    ans = input(f"Сцена {scene_idx:02d} ({names}) -> введи номер [0/1/2, Enter=0]: ").strip()
    pick_idx = int(ans) if ans in {"0", "1", "2"} else 0
    chosen.append(row_files[pick_idx])

fig, axes = plt.subplots(1, 5, figsize=(16, 4))
for ax, p in zip(axes, chosen):
    ax.imshow(Image.open(p))
    ax.set_title(p.name, fontsize=10)
    ax.axis("off")

plt.suptitle("Приклади плиток 512×512 пкс із 5 відібраних сцен для розмітки", fontsize=12, fontweight="bold")
plt.tight_layout()
out_path = stats_dir / "taxonomy_tiles_preview.png"
plt.savefig(out_path, dpi=150)
print(f"\nГотово! Оновлене прев'ю збережено у {out_path}")