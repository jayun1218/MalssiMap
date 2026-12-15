"use client";

import { useState } from "react";
import { KOREA_REGION_SHAPES, KOREA_VIEWBOX, type RegionKey } from "./koreaRegions";

export type RegionProbabilities = Record<RegionKey, number>;

// 순서는 backend/regions.py 의 REGIONS 와 칭호 카드(page.tsx)와 같습니다. 같은 확률이면 이 순서로 놓아요.
const REGION_NAMES: Record<RegionKey, string> = {
  gyeongsang: "경상도",
  jeolla: "전라도",
  chungcheong: "충청도",
  gangwon: "강원도",
  jeju: "제주도",
  standard: "표준어",
};

// 목록에만 보여 주는 묶음 설명 (지도는 이 시도들을 한 색으로 칠합니다)
const REGION_AREAS: Record<RegionKey, string> = {
  standard: "서울·인천·경기",
  gangwon: "강원",
  chungcheong: "대전·세종·충북·충남",
  jeolla: "광주·전북·전남",
  gyeongsang: "부산·대구·울산·경북·경남",
  jeju: "제주",
};

// 한 가지 파란색의 단계 (0% → 100%). 어두운 배경에서는 확률이 높을수록 밝아집니다.
const RAMP = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"];

function hexToRgb(hex: string) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function rampColor(value: number) {
  const t = Math.min(Math.max(value, 0), 1) * (RAMP.length - 1);
  const i = Math.min(Math.floor(t), RAMP.length - 2);
  const f = t - i;
  const a = hexToRgb(RAMP[i]);
  const b = hexToRgb(RAMP[i + 1]);
  const mix = a.map((c, k) => Math.round(c + (b[k] - c) * f));
  return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`;
}

// 밝은 칸 위에서는 어두운 글자를 씁니다
function labelInk(value: number) {
  return value >= 0.62 ? "#0f172a" : "#f8fafc";
}

const percent = (value: number) => `${Math.round(value * 100)}%`;

export default function DialectMap({ probabilities }: { probabilities: RegionProbabilities }) {
  const [active, setActive] = useState<RegionKey | null>(null);

  const ranked = (Object.keys(REGION_NAMES) as RegionKey[])
    .map((key) => ({ key, value: probabilities[key] ?? 0 }))
    .sort((a, b) => b.value - a.value);
  // 화면에 보이는 퍼센트가 1등과 2등이 같으면 어느 한 곳만 강조하지 않습니다
  const hasClearTop = ranked.length > 1 && Math.round(ranked[0].value * 100) > Math.round(ranked[1].value * 100);
  const top = hasClearTop ? ranked[0].key : null;

  // 강조한 지역은 맨 위에 그려야 테두리가 이웃에 가리지 않습니다
  const drawOrder = [...KOREA_REGION_SHAPES].sort((a, b) => {
    const rank = (k: RegionKey) => (k === active ? 2 : k === top ? 1 : 0);
    return rank(a.key) - rank(b.key);
  });

  return (
    <div className="grid grid-cols-1 md:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] gap-6 md:gap-8 items-center">
      <figure className="relative w-full max-w-md mx-auto">
        <svg
          viewBox={KOREA_VIEWBOX}
          className="w-full h-auto"
          role="group"
          aria-label={`지역별 사투리 확률 지도. ${ranked
            .map((r) => `${REGION_NAMES[r.key]} ${percent(r.value)}`)
            .join(", ")}`}
        >
          {drawOrder.map((shape) => {
            const value = probabilities[shape.key] ?? 0;
            const isTop = shape.key === top;
            const isActive = shape.key === active;
            return (
              <path
                key={shape.key}
                d={shape.d}
                fill={rampColor(value)}
                fillRule="evenodd"
                stroke={isActive || isTop ? "#f8fafc" : "#020617"}
                strokeWidth={isActive ? 2.5 : isTop ? 2 : 1.25}
                strokeLinejoin="round"
                className="transition-[fill] duration-700 cursor-pointer outline-none"
                tabIndex={0}
                aria-label={`${REGION_NAMES[shape.key]} ${percent(value)}`}
                onMouseEnter={() => setActive(shape.key)}
                onMouseLeave={() => setActive(null)}
                onFocus={() => setActive(shape.key)}
                onBlur={() => setActive(null)}
                onClick={() => setActive(shape.key)}
              >
                <title>{`${REGION_NAMES[shape.key]} (${REGION_AREAS[shape.key]}) ${percent(value)}`}</title>
              </path>
            );
          })}

          {KOREA_REGION_SHAPES.map((shape) => {
            const value = probabilities[shape.key] ?? 0;
            const isTop = shape.key === top;
            const ink = labelInk(value);
            const halo = ink === "#f8fafc" ? "#020617" : "#e2f0fe";
            // 제주는 섬이 작아서 섬 오른쪽에 글자를 둡니다
            const [x, y] = shape.key === "jeju" ? [shape.label[0] + 40, shape.label[1] - 2] : shape.label;
            const anchor = shape.key === "jeju" ? "start" : "middle";
            const onIsland = shape.key !== "jeju";
            return (
              <g key={`label-${shape.key}`} pointerEvents="none" textAnchor={anchor}>
                <text
                  x={x}
                  y={y - 4}
                  fontSize={isTop ? 17 : 15}
                  fontWeight={isTop ? 800 : 600}
                  fill={onIsland ? ink : "#f8fafc"}
                  stroke={onIsland ? halo : "#020617"}
                  strokeWidth={3}
                  strokeOpacity={0.55}
                  paintOrder="stroke"
                >
                  {REGION_NAMES[shape.key]}
                </text>
                <text
                  x={x}
                  y={y + 15}
                  fontSize={isTop ? 20 : 15}
                  fontWeight={isTop ? 800 : 500}
                  fill={onIsland ? ink : "#f8fafc"}
                  stroke={onIsland ? halo : "#020617"}
                  strokeWidth={3}
                  strokeOpacity={0.55}
                  paintOrder="stroke"
                  style={{ fontVariantNumeric: "tabular-nums" }}
                >
                  {percent(value)}
                </text>
              </g>
            );
          })}
        </svg>
        <figcaption className="mt-3 flex items-center gap-3 text-xs text-slate-400">
          <span>0%</span>
          <span
            className="h-2 flex-1 rounded-full"
            style={{ background: `linear-gradient(to right, ${RAMP.join(", ")})` }}
            aria-hidden="true"
          />
          <span>100%</span>
        </figcaption>
      </figure>

      <ol className="space-y-2" aria-label="지역별 확률 순위">
        {ranked.map(({ key, value }) => {
          const isTop = key === top;
          const isActive = key === active;
          return (
            <li
              key={key}
              tabIndex={0}
              onMouseEnter={() => setActive(key)}
              onMouseLeave={() => setActive(null)}
              onFocus={() => setActive(key)}
              onBlur={() => setActive(null)}
              className={`rounded-2xl px-4 py-3 border transition-colors outline-none focus-visible:ring-2 focus-visible:ring-blue-300 ${
                isActive
                  ? "bg-slate-800/80 border-slate-500"
                  : isTop
                    ? "bg-blue-500/10 border-blue-400/40"
                    : "bg-slate-900/40 border-slate-800/80"
              }`}
            >
              <div className="flex items-center gap-3">
                <span
                  className="w-3.5 h-3.5 rounded-[4px] shrink-0 ring-1 ring-white/20"
                  style={{ backgroundColor: rampColor(value) }}
                  aria-hidden="true"
                />
                <div className="flex-1 min-w-0">
                  <p className={`leading-tight ${isTop ? "text-white font-bold" : "text-slate-200 font-medium"}`}>
                    {REGION_NAMES[key]}
                    {isTop && <span className="ml-2 text-xs font-semibold text-blue-300">가장 가까워요</span>}
                  </p>
                  <p className="text-xs text-slate-500 truncate">{REGION_AREAS[key]}</p>
                </div>
                <span
                  className={`tabular-nums ${isTop ? "text-xl font-extrabold text-white" : "text-base font-semibold text-slate-300"}`}
                >
                  {percent(value)}
                </span>
              </div>
              <div className="mt-2 h-1.5 rounded-full bg-slate-800 overflow-hidden" aria-hidden="true">
                <div
                  className="h-full rounded-full transition-[width] duration-700"
                  style={{ width: `${Math.max(value * 100, 1)}%`, backgroundColor: "#338ced" }}
                />
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
