// 백엔드 API 주소. 배포할 때는 NEXT_PUBLIC_API_URL 에 백엔드 공개 주소를 넣으세요.
// NEXT_PUBLIC_ 값은 `next build` 할 때 코드에 박히므로, 바꾸면 다시 빌드해야 합니다.
export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");

export function apiUrl(path: string): string {
  return `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
}
