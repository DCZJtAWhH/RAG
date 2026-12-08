export type KnowledgeStatus = "pending" | "processing" | "indexed" | "failed";

export interface KnowledgeInput {
  category: string;
  questions: string[];
  answer: string;
}

export interface KnowledgeRecord extends KnowledgeInput {
  id: number;
  status: KnowledgeStatus;
  last_error: string | null;
  updated_at: string;
}

export interface KnowledgePage {
  page: number;
  page_size: number;
  total: number;
  items: KnowledgeRecord[];
}

export interface FieldError {
  loc: (string | number)[];
  msg: string;
}

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    public readonly detail: unknown,
  ) {
    super(typeof detail === "string" ? detail : "请求失败，请稍后重试。");
  }
}

export async function request<T>(
  path: string,
  options?: RequestInit,
  readJson: (response: Response) => Promise<unknown> = (response) => response.json(),
): Promise<T> {
  const response = await fetch(`/api/v1${path}`, options);
  if (!response.ok) {
    const error = await readJson(response).catch(() => null) as { detail?: unknown } | null;
    throw new ApiError(response.status, error?.detail);
  }
  return readJson(response) as Promise<T>;
}

export async function createKnowledge(input: KnowledgeInput): Promise<KnowledgeRecord> {
  return request("/knowledge", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
}

export async function listKnowledge(
  page: number,
  pageSize: number,
  status: KnowledgeStatus | undefined,
  signal: AbortSignal,
): Promise<KnowledgePage> {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
  if (status) params.set("status", status);
  return request(`/knowledge?${params}`, { signal });
}

export async function retryKnowledge(id: number): Promise<KnowledgeRecord> {
  return request(`/knowledge/${id}/retry`, { method: "POST" });
}

export interface SearchResult extends KnowledgeInput {
  knowledge_id: number;
  fusion_rank: number;
  rerank_score: number;
}

export interface SearchInput {
  query: string;
  category?: string;
}

export interface SearchDebug {
  top_k: { dense: number; bm25: number; fusion: number; rerank: number };
  candidate_counts: { fused: number; indexed: number; returned: number };
  timings_ms: { embedding: number; recall: number; postgres: number; rerank: number; total: number };
}

export interface SearchResponse {
  results: SearchResult[];
  debug: SearchDebug;
}

export async function searchKnowledge({ query, category }: SearchInput): Promise<SearchResponse> {
  return request("/retrieval/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, category: category?.trim() || undefined }),
  });
}
