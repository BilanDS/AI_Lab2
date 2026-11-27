import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

DATA_DIR = Path("dataset_cdw_v1")
IMG_DIR = DATA_DIR / "images"

CLASSES = [
    "mineral_waste",
    "wood",
    "metal",
    "mixed_waste",
    "machinery_containers",
]

MIN_AREA_PX = 450


def classify_segment(hsv_crop, gray_crop, mask):
    """Класифікує локальний фрагмент і відсіює гладкі дахи, асфальт та зелень."""
    m = mask > 0
    if np.sum(m) < MIN_AREA_PX:
        return None

    h_vals = hsv_crop[:, :, 0][m]
    s_vals = hsv_crop[:, :, 1][m]
    v_vals = hsv_crop[:, :, 2][m]
    g_vals = gray_crop[m]

    h_mean = float(np.mean(h_vals))
    s_mean = float(np.mean(s_vals))
    v_mean = float(np.mean(v_vals))
    s_std = float(np.std(s_vals))
    v_std = float(np.std(v_vals))

    # 1. Відсіюємо рослинність (зелений спектр) і глибокі чорні тіні
    if (30 <= h_mean <= 90 and s_mean > 40) or v_mean < 45:
        return None

    # 2. Відсіюємо занадто гладкі однорідні поверхні (цілі дахи, рівний асфальт)
    if v_std < 18 and s_std < 12:
        return None

    # 3. Будівельна техніка / контейнери (насичені жовто-помаранчеві або сині об'єкти)
    if ((12 <= h_mean <= 28 and s_mean > 115) or (95 <= h_mean <= 130 and s_mean > 105)) and v_std < 50:
        return "machinery_containers"

    # 4. Деревина (теплі жовто-коричневі відтінки)
    if 10 <= h_mean <= 25 and 45 <= s_mean <= 135 and v_mean > 85 and v_std < 48:
        return "wood"

    # 5. Метали / арматура / іржа (холодні синьо-сірі або іржаві з високим локальним контрастом)
    if ((85 <= h_mean <= 125 and s_mean > 32) or (1 <= h_mean <= 11 and s_mean > 85)) and v_std > 40:
        return "metal"

    # 6. Змішані відходи (строкаті купи з великим розкидом кольору та яскравості)
    if s_std > 30 or v_std > 48:
        return "mixed_waste"

    # 7. Мінеральні відходи (бетонні уламки, цегла, щебінь)
    if s_mean < 55 and 110 <= v_mean <= 235 and v_std >= 18:
        return "mineral_waste"

    return None


def generate_labelme_json(img_path):
    bgr = cv2.imread(str(img_path))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Локальна дисперсія текстури (відсікає гладкі дахи на етапі сегментації)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    tex_energy = cv2.GaussianBlur(np.abs(lap), (13, 13), 0)
    tex_u8 = np.clip(tex_energy * 2.5, 0, 255).astype(np.uint8)

    _, binary = cv2.threshold(tex_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    shapes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Відсікаємо дрібний шум і гігантські суцільні дахи (>40% кадру)
        if area < MIN_AREA_PX or area > 512 * 512 * 0.40:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w < 20 or h < 20:
            continue

        epsilon = 0.01 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 4:
            continue

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [approx - [x, y]], -1, 255, thickness=-1)

        label = classify_segment(hsv[y : y + h, x : x + w], gray[y : y + h, x : x + w], mask)
        if label is None:
            continue

        points = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]
        shapes.append({
            "label": label,
            "points": points,
            "group_id": None,
            "description": "uncertain=false",
            "shape_type": "polygon",
            "flags": {"uncertain": False},
        })

    lm_data = {
        "version": "5.5.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": img_path.name,
        "imageData": None,
        "imageHeight": 512,
        "imageWidth": 512,
    }

    json_path = img_path.with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(lm_data, f, ensure_ascii=False, indent=2)
    return len(shapes)


df = pd.read_csv(DATA_DIR / "manifest.csv")
total_shapes = sum(generate_labelme_json(IMG_DIR / fname) for fname in df["filename"])
print(f"Готово! Створено {len(df)} локальних JSON-файлів LabelMe ({total_shapes} полігонів).")