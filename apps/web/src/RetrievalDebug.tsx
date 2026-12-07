import { SearchOutlined } from "@ant-design/icons";
import { Alert, Button, Empty, Form, Input } from "antd";
import { useState } from "react";
import { ApiError, searchKnowledge } from "./api";
import type { SearchResult } from "./api";

function searchError(failure: unknown): string {
  if (!(failure instanceof ApiError)) return "无法连接到检索服务。";
  const detail = failure.detail;
  if (detail && typeof detail === "object" && "message" in detail && typeof detail.message === "string") {
    return detail.message;
  }
  return failure.message;
}

export function RetrievalDebug() {
  const [results, setResults] = useState<SearchResult[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function search({ query }: { query: string }) {
    setLoading(true);
    setError("");
    setResults(null);
    try {
      const response = await searchKnowledge(query);
      setResults(response.results);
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
        {results && results.length === 0 && (
          <div className="work-panel retrieval-panel"><Empty description="未找到匹配的知识" /></div>
        )}
        {results && results.length > 0 && (
          <section aria-labelledby="search-results-title">
            <h2 id="search-results-title">检索结果 · {results.length} 条</h2>
            <ol className="search-results">
              {results.map((result) => (
                <li className="work-panel retrieval-panel" key={result.knowledge_id}>
                  <p className="search-result-meta">知识 ID {result.knowledge_id} · {result.category}</p>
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
