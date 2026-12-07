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

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api/v1${path}`, options);
  if (!response.ok) {
    const error: { detail?: unknown } | null = await response.json().catch(() => null);
    throw new ApiError(response.status, error?.detail);
  }
  return response.json() as Promise<T>;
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
}

export async function searchKnowledge(query: string): Promise<{ results: SearchResult[] }> {
  return request("/retrieval/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
}
