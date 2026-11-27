import glob
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling

files = sorted(glob.glob("raw_scenes/*.tif*"))
if not files:
    raise FileNotFoundError("У папці raw_scenes немає жодного .tif файлу!")

out_dir = Path("previews")
out_dir.mkdir(exist_ok=True)

print(f"Знайдено файлів для перевірки: {len(files)}\n" + "=" * 50)

for filepath in files:
    filename = os.path.basename(filepath)
    stem = os.path.splitext(filename)[0]
    print(f"Файл: {filename}")

    try:
        with rasterio.open(filepath) as src:
            gsd = abs(src.transform.a)
            w_m = src.width * gsd
            h_m = src.height * gsd
            area_ha = (w_m * h_m) / 10000

            print(f"  CRS: {src.crs}")
            print(f"  Розмір у пікселях: {src.width} x {src.height}")
            print(f"  Кількість каналів: {src.count} (тип даних: {src.dtypes[0]})")
            print(f"  Фактичний GSD: {gsd:.4f} м/піксель ({gsd*100:.2f} см/піксель)")
            print(f"  Фізичні розміри: {w_m:.1f} x {h_m:.1f} м (Площа: {area_ha:.2f} га)")

            scale = 1000 / max(src.width, src.height)
            out_w = max(1, int(src.width * scale))
            out_h = max(1, int(src.height * scale))

            bands = [1, 2, 3] if src.count >= 3 else [1]
            preview = src.read(
                bands,
                out_shape=(len(bands), out_h, out_w),
                resampling=Resampling.bilinear,
            )
            preview = np.transpose(preview, (1, 2, 0))

            if preview.shape[2] == 1:
                preview = np.repeat(preview, 3, axis=2)

            if preview.dtype != np.uint8:
                max_val = preview.max()
                if max_val > 0:
                    preview = np.clip(preview / max_val * 255, 0, 255).astype(np.uint8)
                else:
                    preview = preview.astype(np.uint8)

            out_path = out_dir / f"preview_{stem}.jpg"
            plt.figure(figsize=(10, 10))
            plt.imshow(preview)
            plt.axis("off")
            plt.tight_layout(pad=0)
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  Прев'ю збережено: {out_path}")

    except Exception as e:
        print(f"  Помилка при читанні {filename}: {e}")

    print("-" * 50)