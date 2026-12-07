import { ReloadOutlined } from "@ant-design/icons";
import { Alert, Button, Empty, Select, Table } from "antd";
import type { TableColumnsType } from "antd";
import { useEffect, useState } from "react";
import { ApiError, listKnowledge, retryKnowledge } from "./api";
import type { KnowledgePage, KnowledgeRecord, KnowledgeStatus } from "./api";
import { KnowledgeStatusTag, statusLabels } from "./KnowledgeStatusTag";

const statusOptions = [
  { value: "", label: "全部状态" },
  ...Object.entries(statusLabels).map(([value, label]) => ({ value, label })),
];
const dateFormat = new Intl.DateTimeFormat("zh-CN", { dateStyle: "short", timeStyle: "medium" });

const detailColumns: TableColumnsType<KnowledgeRecord> = [
  { title: "分类", dataIndex: "category", width: 155 },
  {
    title: "问法",
    dataIndex: "questions",
    render: (questions: string[]) => (
      <div className="question-preview">
        {questions[0]}
        {questions.length > 1 && <small>另有 {questions.length - 1} 条问法</small>}
      </div>
    ),
  },
  {
    title: "更新时间",
    dataIndex: "updated_at",
    width: 190,
    className: "numeric-cell",
    render: (value: string) => <time dateTime={value}>{dateFormat.format(new Date(value))}</time>,
  },
];

type RetryFeedback = { record: KnowledgeRecord } | { error: string };

export function KnowledgeList() {
  const [status, setStatus] = useState<KnowledgeStatus | "">("");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [refresh, setRefresh] = useState(0);
  const [data, setData] = useState<KnowledgePage | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retryingId, setRetryingId] = useState<number | null>(null);
  const [retryFeedback, setRetryFeedback] = useState<RetryFeedback | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError("");
    listKnowledge(page, pageSize, status || undefined, controller.signal)
      .then((result) => {
        if (controller.signal.aborted) return;
        const lastPage = Math.max(1, Math.ceil(result.total / pageSize));
        if (page > lastPage) {
          setPage(lastPage);
        } else {
          setData(result);
        }
      })
      .catch((failure: unknown) => {
        if (controller.signal.aborted) return;
        setData(null);
        setError(failure instanceof ApiError ? failure.message : "无法加载建库状态，请刷新重试。");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [page, pageSize, refresh, status]);

  async function handleRetry(id: number) {
    setRetryingId(id);
    setRetryFeedback(null);
    try {
      setRetryFeedback({ record: await retryKnowledge(id) });
    } catch (failure) {
      const reason = failure instanceof ApiError ? failure.message : "无法提交重试，请稍后再试。";
      setRetryFeedback({ error: `知识 ${id} · ${reason}` });
    } finally {
      setRetryingId(null);
      setRefresh((value) => value + 1);
    }
  }

  const columns: TableColumnsType<KnowledgeRecord> = [
    { title: "知识 ID", dataIndex: "id", width: 100, className: "numeric-cell" },
    {
      title: "建库状态",
      width: 210,
      render: (_, record) => (
        <div className="record-status">
          <KnowledgeStatusTag status={record.status} />
          {record.status === "failed" && (
            <>
              {record.last_error && <small>{record.last_error}</small>}
              <Button
                size="small"
                aria-label={`重试建库 · 知识 ${record.id}`}
                loading={retryingId === record.id}
                disabled={loading || (retryingId !== null && retryingId !== record.id)}
                onClick={(event) => {
                  event.stopPropagation();
                  void handleRetry(record.id);
                }}
              >
                重试建库
              </Button>
            </>
          )}
        </div>
      ),
    },
    ...detailColumns,
  ];

  return (
    <div className="page-content">
      <h1>建库状态</h1>
      <div className="work-panel status-panel">
        <div className="list-toolbar">
          <div className="filter-control">
            <label htmlFor="status-filter">筛选状态</label>
            <Select
              id="status-filter"
              value={status}
              options={statusOptions}
              onChange={(value: KnowledgeStatus | "") => {
                setStatus(value);
                setPage(1);
              }}
            />
          </div>
          <Button icon={<ReloadOutlined />} loading={loading} onClick={() => setRefresh((value) => value + 1)}>
            刷新状态
          </Button>
        </div>
        {error && <Alert className="page-alert" type="error" title={error} showIcon />}
        {retryFeedback && (
          "record" in retryFeedback ? (
            <Alert className="page-alert" type="success" showIcon title={
              <span className="submission-result">
                知识 {retryFeedback.record.id} 已重新排队
                <KnowledgeStatusTag status={retryFeedback.record.status} />
              </span>
            } />
          ) : <Alert className="page-alert" type="error" title={retryFeedback.error} showIcon />
        )}
        <Table<KnowledgeRecord>
          columns={columns}
          dataSource={data?.items ?? []}
          rowKey="id"
          loading={loading}
          scroll={{ x: 820 }}
          locale={{ emptyText: loading ? "正在加载记录…" : <Empty description="暂无符合条件的知识" /> }}
          expandable={{
            expandRowByClick: true,
            expandedRowRender: (record) => (
              <dl className="record-detail">
                <dt>问法</dt>
                <dd><ol>{record.questions.map((question, index) => <li key={index}>{question}</li>)}</ol></dd>
                <dt>答案</dt>
                <dd className="record-answer">{record.answer}</dd>
              </dl>
            ),
          }}
          pagination={{
            current: page,
            pageSize,
            total: data?.total ?? 0,
            showTotal: (total) => `共 ${total} 条`,
            showSizeChanger: true,
            pageSizeOptions: [10, 20, 50, 100],
            onChange: (nextPage, nextSize) => {
              setPage(nextSize !== pageSize ? 1 : nextPage);
              setPageSize(nextSize);
            },
          }}
        />
      </div>
    </div>
  );
}
