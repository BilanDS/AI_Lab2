import requests

url = "https://api.openaerialmap.org/meta"
seen_signatures = set()
unique_results = []

print("Шукаємо ортофотоплани БПЛА (руйнування, будівництво, завали) в базі OAM...\n")

queries = [
    {"bbox": "31.50,46.40,37.80,50.30", "gsd_to": 0.08, "limit": 100},
    {"platform": "uav", "gsd_to": 0.05, "limit": 100},
]

for q in queries:
    for page in range(1, 4):
        params = {**q, "page": page}
        try:
            resp = requests.get(url, params=params, timeout=25)
            results = resp.json().get("results", [])
        except Exception as e:
            print(f"Помилка запиту: {e}")
            break

        if not results:
            break

        for item in results:
            title = str(item.get("title", "Без назви")).strip()
            gsd = item.get("gsd", 0)
            date = str(item.get("acquisition_end", ""))[:10]
            download_url = item.get("uuid", "")
            file_size = item.get("file_size", 0)
            file_size_mb = round(file_size / (1024 * 1024), 1)

            if not (15 <= file_size_mb <= 500):
                continue

            sig = (file_size, date, round(gsd, 4))
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)

            props = item.get("properties", {})
            thumb_url = props.get("thumbnail", "Немає прев'ю")

            bbox = item.get("bbox", [0, 0, 0, 0])
            lon = round((bbox[0] + bbox[2]) / 2, 4) if len(bbox) == 4 else 0
            lat = round((bbox[1] + bbox[3]) / 2, 4) if len(bbox) == 4 else 0

            unique_results.append({
                "title": title,
                "date": date,
                "gsd_cm": round(gsd * 100, 2),
                "size_mb": file_size_mb,
                "coords": f"{lat}, {lon}",
                "thumb": thumb_url,
                "url": download_url,
            })

print(f"Знайдено нових унікальних знімків БПЛА: {len(unique_results)}\n" + "=" * 70)

for i, r in enumerate(unique_results[:40], 1):
    print(f"{i}. [{r['date']}] {r['title']}")
    print(f"   Координати: {r['coords']} | GSD: {r['gsd_cm']} см/пкс | Вага: {r['size_mb']} МБ")
    print(f"   Швидке прев'ю: {r['thumb']}")
    print(f"   Завантажити .tif: {r['url']}\n")