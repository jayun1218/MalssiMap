"""말씨 지도용 남한 지역 SVG 경로를 만듭니다.

출처: Natural Earth 1:10m Admin 1 – States, Provinces (퍼블릭 도메인)
  https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-1-states-provinces/
  GeoJSON: https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_10m_admin_1_states_provinces.geojson

17개 시도를 backend/regions.py 의 6개 지역으로 묶고(ISO 3166-2 코드 기준),
메르카토르 투영 → 지역별로 합치기 → 단순화한 뒤
frontend/src/app/_components/koreaRegions.ts 로 저장합니다.

실행 (shapely·numpy 필요: pip install shapely):
  python frontend/scripts/build_korea_map.py ne_10m_admin_1_states_provinces.geojson
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, shape
from shapely.ops import polylabel, unary_union

# 시도(ISO 3166-2) → 지역 키 (backend/regions.py 의 REGIONS 와 같은 키)
SIDO_TO_REGION = {
    "KR-11": "standard",     # 서울특별시
    "KR-28": "standard",     # 인천광역시
    "KR-41": "standard",     # 경기도
    "KR-42": "gangwon",      # 강원특별자치도 (옛 코드)
    "KR-51": "gangwon",      # 강원특별자치도 (2023년 이후 코드)
    "KR-43": "chungcheong",  # 충청북도
    "KR-44": "chungcheong",  # 충청남도
    "KR-30": "chungcheong",  # 대전광역시
    "KR-50": "chungcheong",  # 세종특별자치시
    "KR-45": "jeolla",       # 전북특별자치도 (옛 코드)
    "KR-52": "jeolla",       # 전북특별자치도 (2024년 이후 코드)
    "KR-46": "jeolla",       # 전라남도
    "KR-29": "jeolla",       # 광주광역시
    "KR-47": "gyeongsang",   # 경상북도
    "KR-48": "gyeongsang",   # 경상남도
    "KR-26": "gyeongsang",   # 부산광역시
    "KR-27": "gyeongsang",   # 대구광역시
    "KR-31": "gyeongsang",   # 울산광역시
    "KR-49": "jeju",         # 제주특별자치도
}
REGION_ORDER = ["standard", "gangwon", "chungcheong", "jeolla", "gyeongsang", "jeju"]

WIDTH = 400.0           # viewBox 너비
PAD = 8.0               # 바깥 여백
SIMPLIFY = 0.45         # 단순화 허용 오차 (viewBox 단위)
MIN_ISLAND_AREA = 1.2   # 이보다 작은 섬은 뺍니다 (viewBox 단위 면적)
KEEP_EAST_OF = 130.5    # 울릉도·독도는 작아도 남깁니다 (경도)
# Natural Earth 시도 데이터에는 독도가 없어서 경상북도에 점으로 더합니다 (동도·서도 중간, 경도·위도)
DOKDO = (131.8667, 37.2414)


def mercator(coords):
    lon = np.radians(coords[:, 0])
    lat = np.radians(coords[:, 1])
    return np.column_stack([lon, -np.log(np.tan(np.pi / 4 + lat / 2))])


def polygons(geom):
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]


def ring_to_d(coords):
    pts = [f"{x:.1f} {y:.1f}" for x, y in list(coords)[:-1]]
    return "M" + "L".join(pts) + "Z"


def main(src):
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    grouped = {r: [] for r in REGION_ORDER}
    east_islands = {r: [] for r in REGION_ORDER}
    for feat in data["features"]:
        props = feat["properties"]
        if props.get("adm0_a3") != "KOR":
            continue
        code = props.get("iso_3166_2")
        region = SIDO_TO_REGION.get(code)
        if region is None:
            raise SystemExit(f"모르는 시도 코드 {code} ({props.get('name_ko')}): SIDO_TO_REGION 에 더해 주세요")
        geom = shapely.transform(shape(feat["geometry"]), mercator)
        for poly in polygons(geom):
            # 경도는 투영 전 값으로 판단
            lon = math.degrees(poly.representative_point().x)
            (east_islands if lon > KEEP_EAST_OF else grouped)[region].append(poly)
    east_islands["gyeongsang"].append(shapely.transform(Point(*DOKDO).buffer(0.004), mercator))

    # 투영 좌표 → viewBox 좌표
    allgeom = unary_union([p for ps in list(grouped.values()) + list(east_islands.values()) for p in ps])
    minx, miny, maxx, maxy = allgeom.bounds
    k = (WIDTH - 2 * PAD) / (maxx - minx)
    height = (maxy - miny) * k + 2 * PAD

    def to_view(coords):
        return (coords - [minx, miny]) * k + PAD

    out = []
    for region in REGION_ORDER:
        merged = unary_union([shapely.transform(p, to_view).buffer(0.05) for p in grouped[region]])
        keep = [p for p in polygons(merged) if p.area >= MIN_ISLAND_AREA]
        # 작은 섬은 조금 키워서 보이게 하고, 겹치면 evenodd 로 구멍이 나지 않게 하나로 합칩니다
        islands = unary_union([shapely.transform(p, to_view).buffer(0.6) for p in east_islands[region]])
        keep += polygons(islands)
        simple = [p.simplify(SIMPLIFY, preserve_topology=True) for p in keep]
        d = "".join(
            ring_to_d(p.exterior.coords) + "".join(ring_to_d(i.coords) for i in p.interiors)
            for p in simple
            if not p.is_empty
        )
        main_poly = max(simple, key=lambda p: p.area)
        label = polylabel(main_poly, tolerance=0.5)
        out.append({"key": region, "d": d, "label": [round(label.x, 1), round(label.y, 1)]})

    lines = [
        "// 자동 생성 파일입니다. 직접 고치지 말고 frontend/scripts/build_korea_map.py 를 다시 실행하세요.",
        "// 지도 데이터: Natural Earth 1:10m Admin 1 (퍼블릭 도메인), naturalearthdata.com",
        "",
        "export type RegionKey = \"gyeongsang\" | \"jeolla\" | \"chungcheong\" | \"gangwon\" | \"jeju\" | \"standard\";",
        "",
        f"export const KOREA_VIEWBOX = \"0 0 {WIDTH:.0f} {height:.0f}\";",
        "",
        "export const KOREA_REGION_SHAPES: { key: RegionKey; d: string; label: [number, number] }[] = [",
    ]
    for item in out:
        lines.append(f"  {{ key: \"{item['key']}\", label: [{item['label'][0]}, {item['label'][1]}], d: \"{item['d']}\" }},")
    lines.append("];")
    dest = Path(__file__).resolve().parent.parent / "src" / "app" / "_components" / "koreaRegions.ts"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{dest} ({dest.stat().st_size / 1024:.1f} KB), viewBox 0 0 {WIDTH:.0f} {height:.0f}")
    for item in out:
        print(item["key"], item["label"], len(item["d"]))


if __name__ == "__main__":
    main(sys.argv[1])
