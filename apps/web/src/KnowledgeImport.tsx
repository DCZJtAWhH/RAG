import { Alert, Button, Form, Modal, Pagination } from "antd";
import { useRef, useState } from "react";
import { ApiError, importKnowledge, previewKnowledgeImport, validateKnowledgeDraft } from "./api";
import type { FieldError, KnowledgeImportPreview, KnowledgeImportRow, KnowledgeInput } from "./api";
import { KnowledgeFields, knowledgeFieldLabel, showKnowledgeErrors } from "./KnowledgeFields";

interface ImportDraft extends KnowledgeImportPreview {
  filename: string;
}

interface ImportRowErrors {
  line: number;
  errors: FieldError[];
}

const PAGE_SIZE = 10;

export function KnowledgeImport() {
  const fileInput = useRef<HTMLInputElement>(null);
  const [draft, setDraft] = useState<ImportDraft>();
  const [editing, setEditing] = useState<KnowledgeImportRow>();
  const [page, setPage] = useState(1);
  const [operation, setOperation] = useState<"preview" | "import">();
  const [retryRequired, setRetryRequired] = useState(false);
  const [imported, setImported] = useState<number>();
  const [error, setError] = useState("");
  const rows = draft?.rows ?? [];
  const categories = new Set(rows.map(({ knowledge }) => knowledge.category.trim()).filter(Boolean));
  const invalidCount = rows.filter((row) => row.errors.length > 0).length;
  const currentPage = Math.min(page, Math.max(1, Math.ceil(rows.length / PAGE_SIZE)));
  const pageStart = (currentPage - 1) * PAGE_SIZE;
  const busy = operation !== undefined;
  const controlsLocked = busy || retryRequired;

  async function load(file: File) {
    setOperation("preview");
    setError("");
    setImported(undefined);
    try {
      const preview = await previewKnowledgeImport(file);
      setDraft({ ...preview, filename: file.name });
      setPage(1);
    } catch (failure) {
      setError(failure instanceof ApiError ? failure.message : "无法解析文件，请重试。");
    } finally {
      setOperation(undefined);
    }
  }

  function updateRows(nextRows: KnowledgeImportRow[]) {
    if (!draft) return;
    setDraft({ ...draft, rows: nextRows });
    setPage(Math.min(currentPage, Math.max(1, Math.ceil(nextRows.length / PAGE_SIZE))));
    setError("");
  }

  async function confirm() {
    if (!draft || !rows.length || invalidCount || busy) return;
    setOperation("import");
    setError("");
    try {
      const result = await importKnowledge(draft.import_id, rows.map(({ knowledge }) => knowledge));
      setImported(result.imported_count);
      setRetryRequired(false);
      setDraft(undefined);
    } catch (failure) {
      const uncertain = !(failure instanceof ApiError) || failure.status >= 500;
      setRetryRequired(uncertain);
      if (failure instanceof ApiError && failure.status === 422 && Array.isArray(failure.detail)) {
        const rowErrors = new Map(
          (failure.detail as ImportRowErrors[]).map(({ line, errors }) => [line, errors]),
        );
        updateRows(rows.map((row, index) => ({ ...row, errors: rowErrors.get(index + 1) ?? [] })));
        setError("请修正标记的知识后再确认录入。");
      } else if (uncertain) {
        setError("暂时无法确认保存结果，请重试确认录入。");
      } else {
        setError(failure.message);
      }
    } finally {
      setOperation(undefined);
    }
  }

  return (
    <section className="work-panel knowledge-import">
      <Button
        className="knowledge-import-file"
        disabled={controlsLocked}
        aria-describedby="knowledge-import-instructions"
        onClick={() => fileInput.current?.click()}
      >选择 JSONL 文件</Button>
      <input
        ref={fileInput}
        type="file"
        accept=".jsonl,.ndjson"
        aria-label="选择 JSONL 文件"
        disabled={controlsLocked}
        hidden
        onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = "";
          if (file) void load(file);
        }}
      />
      <p id="knowledge-import-instructions" className="knowledge-import-note">
        UTF-8 编码，每行一条标准问答，包含 category、questions 和 answer。最多 2 MiB、1,000 条。
      </p>
      {operation === "preview" && <p role="status">正在解析文件…</p>}
      {error && <Alert type="error" title={error} showIcon />}
      {imported !== undefined && (
        <Alert
          type="success"
          title={`已录入 ${imported} 条知识，已提交后台建库。`}
          action={<Button type="link" href="#status">查看建库状态</Button>}
          showIcon
        />
      )}
      {draft && (
        <section className="knowledge-import-preview" aria-labelledby="knowledge-import-title">
          <div className="knowledge-import-summary">
            <h2 id="knowledge-import-title">待录入知识</h2>
            <p className="knowledge-import-note">{draft.filename}</p>
            <p role="status">
              {rows.length} 条知识 · {categories.size} 个分类
              {invalidCount > 0 && ` · ${invalidCount} 条待修正`}
            </p>
          </div>
          {rows.length === 0 && <p className="knowledge-import-note">待录入列表为空，请重新选择文件。</p>}
          <ul className="knowledge-import-rows">
            {rows.slice(pageStart, pageStart + PAGE_SIZE).map(({ line, knowledge, errors }) => (
              <li key={line} className="knowledge-import-row">
                <div className="knowledge-import-row-header">
                  <h3>文件第 {line} 行</h3>
                  <div className="knowledge-import-row-actions">
                    <Button
                      disabled={controlsLocked}
                      aria-label={`编辑第 ${line} 行`}
                      onClick={() => setEditing({ line, knowledge, errors })}
                    >编辑</Button>
                    <Button
                      danger
                      disabled={controlsLocked}
                      aria-label={`删除第 ${line} 行`}
                      onClick={() => updateRows(rows.filter((row) => row.line !== line))}
                    >删除</Button>
                  </div>
                </div>
                <dl className="record-detail">
                  <dt>分类</dt>
                  <dd>{knowledge.category || "—"}</dd>
                  <dt>问法</dt>
                  <dd><ol>{knowledge.questions.map((question, index) => (
                    <li key={index}>{question || "—"}</li>
                  ))}</ol></dd>
                  <dt>答案</dt>
                  <dd className="record-answer">{knowledge.answer || "—"}</dd>
                </dl>
                {errors.length > 0 && (
                  <ul className="knowledge-import-row-errors">
                    {errors.map((issue, index) => (
                      <li key={index}>
                        {[knowledgeFieldLabel(issue), issue.msg].filter(Boolean).join(" · ")}
                      </li>
                    ))}
                  </ul>
                )}
              </li>
            ))}
          </ul>
          <Pagination
            current={currentPage}
            pageSize={PAGE_SIZE}
            total={rows.length}
            showSizeChanger={false}
            showLessItems
            hideOnSinglePage
            onChange={setPage}
          />
          <div className="form-actions">
            <Button
              type="primary"
              loading={operation === "import"}
              disabled={busy || rows.length === 0 || invalidCount > 0}
              onClick={() => void confirm()}
            >{retryRequired ? "重试" : ""}确认录入 {rows.length} 条</Button>
          </div>
        </section>
      )}
      {editing && (
        <DraftEditor
          row={editing}
          onCancel={() => setEditing(undefined)}
          onSave={(knowledge) => {
            updateRows(rows.map((row) => row.line === editing.line ? { ...row, knowledge, errors: [] } : row));
            setEditing(undefined);
          }}
        />
      )}
    </section>
  );
}

function DraftEditor({ row, onCancel, onSave }: {
  row: KnowledgeImportRow;
  onCancel: () => void;
  onSave: (knowledge: KnowledgeInput) => void;
}) {
  const [form] = Form.useForm<KnowledgeInput>();
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  async function save(input: KnowledgeInput) {
    if (saving) return;
    setSaving(true);
    setError("");
    try {
      onSave(await validateKnowledgeDraft(input));
    } catch (failure) {
      setError(showKnowledgeErrors(form, failure));
    } finally {
      setSaving(false);
    }
  }

  return (
    <Modal
      open
      title={`编辑文件第 ${row.line} 行`}
      okText="保存修改"
      cancelText="取消"
      confirmLoading={saving}
      cancelButtonProps={{ disabled: saving }}
      onOk={() => form.submit()}
      onCancel={() => { if (!saving) onCancel(); }}
    >
      {error && <Alert className="page-alert" type="error" title={error} showIcon />}
      <Form
        form={form}
        name="knowledge-import-draft"
        initialValues={row.knowledge}
        layout="vertical"
        requiredMark={false}
        disabled={saving}
        onFinish={save}
      >
        <KnowledgeFields />
      </Form>
    </Modal>
  );
}
