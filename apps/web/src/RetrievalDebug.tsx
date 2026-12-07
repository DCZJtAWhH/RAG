import { SearchOutlined } from "@ant-design/icons";
import { Alert, Button, Empty, Form, Input } from "antd";
import { useState } from "react";
import { ApiError, searchKnowledge } from "./api";
import type { SearchDebug, SearchInput, SearchResponse } from "./api";

const stageLabels = {
  embedding: "查询向量化",
  recall: "混合召回与融合",
  postgres: "回查知识",
  rerank: "精排",
};

function searchError(failure: unknown): string {
  if (!(failure instanceof ApiError)) return "无法连接到检索服务。";
  const detail = failure.detail;
  if (detail && typeof detail === "object" && "message" in detail && typeof detail.message === "string") {
    if ("stage" in detail && typeof detail.stage === "string" && Object.hasOwn(stageLabels, detail.stage)) {
      return stageLabels[detail.stage as keyof typeof stageLabels] + " · " + detail.message;
    }
    return detail.message;
  }
  return failure.message;
}

function DebugMetrics({ top_k: topK, candidate_counts: counts, timings_ms: timings }: SearchDebug) {
  return (
    <section className="work-panel retrieval-panel search-metrics" aria-labelledby="search-metrics-title">
      <h2 id="search-metrics-title">检索指标</h2>
      <dl className="record-detail">
        <dt>配置 Top K</dt>
        <dd>Dense {topK.dense} · BM25 {topK.bm25} · 融合 {topK.fusion} · 精排 {topK.rerank}</dd>
        <dt>候选数量</dt>
        <dd>融合 {counts.fused} · 已建库 {counts.indexed} · 返回 {counts.returned}</dd>
        <dt>阶段耗时</dt>
        <dd className="search-timings">
          {Object.entries(stageLabels).map(([stage, label]) => (
            <span key={stage}>{label} {timings[stage as keyof typeof stageLabels]} ms</span>
          ))}
          <span>总计 {timings.total} ms</span>
        </dd>
      </dl>
    </section>
  );
}

export function RetrievalDebug() {
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const results = response?.results;

  async function search(input: SearchInput) {
    setLoading(true);
    setError("");
    setResponse(null);
    try {
      setResponse(await searchKnowledge(input));
    } catch (failure) {
      setError(searchError(failure));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page-content retrieval-page">
      <h1>检索调试</h1>
      <div className="work-panel retrieval-panel">
        <Form layout="vertical" onFinish={search} disabled={loading} requiredMark={false}>
          <Form.Item
            label="查询"
            name="query"
            rules={[{ required: true, whitespace: true, message: "请输入查询内容。" }]}
          >
            <Input.TextArea autoSize={{ minRows: 2, maxRows: 6 }} placeholder="输入要检索的问法" />
          </Form.Item>
          <Form.Item label="分类（可选）" name="category">
            <Input allowClear placeholder="输入要精确匹配的分类" />
          </Form.Item>
          <div className="form-actions">
            <Button type="primary" htmlType="submit" icon={<SearchOutlined />} loading={loading}>
              执行检索
            </Button>
          </div>
        </Form>
      </div>
      <div className="search-feedback" aria-live="polite" aria-busy={loading}>
        {loading && <p>正在检索…</p>}
        {error && <Alert type="error" title="检索失败" description={error} showIcon />}
        {response && <DebugMetrics {...response.debug} />}
        {results && results.length === 0 && (
          <div className="work-panel retrieval-panel"><Empty description="未找到匹配的知识" /></div>
        )}
        {results && results.length > 0 && (
          <section aria-labelledby="search-results-title">
            <h2 id="search-results-title">检索结果 · {results.length} 条</h2>
            <ol className="search-results">
              {results.map((result, index) => (
                <li className="work-panel retrieval-panel" key={result.knowledge_id}>
                  <p className="search-result-meta">
                    <strong>第 {index + 1} 名</strong> · 知识 ID {result.knowledge_id} · {result.category}
                  </p>
                  <p className="search-result-meta">
                    融合排名 {result.fusion_rank} · 精排分数 {result.rerank_score}
                  </p>
                  <dl className="record-detail">
                    <dt>问法</dt>
                    <dd><ol>{result.questions.map((question, index) => <li key={index}>{question}</li>)}</ol></dd>
                    <dt>答案</dt>
                    <dd className="record-answer">{result.answer}</dd>
                  </dl>
                </li>
              ))}
            </ol>
          </section>
        )}
      </div>
    </div>
  );
}
