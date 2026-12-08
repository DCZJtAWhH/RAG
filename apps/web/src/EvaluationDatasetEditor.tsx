import { Button, Input, Select } from "antd";
import { useEffect, useRef, useState } from "react";
import type { EvaluationCaseInput, EvaluationVersion } from "./evaluationApi";

interface DraftCase {
  case_id: string;
  query: string;
  category: string;
  tags: string[];
  ids: string;
}

interface Props {
  version: EvaluationVersion;
  busy: boolean;
  saving: boolean;
  onSave: (cases: EvaluationCaseInput[]) => void;
}

export function EvaluationDatasetEditor({ version, busy, saving, onSave }: Props) {
  const [draft, setDraft] = useState<DraftCase[]>(() => version.cases.map((item) => ({
    case_id: item.case_id,
    query: item.query,
    category: item.category ?? "",
    tags: item.tags,
    ids: item.expected_knowledge_ids.join(", "),
  })));
  const [editing, setEditing] = useState<number | null>(null);
  const editor = useRef<HTMLFieldSetElement>(null);
  const current = editing === null ? undefined : draft[editing];

  useEffect(() => {
    if (editing !== null) editor.current?.scrollIntoView({ block: "nearest" });
  }, [editing]);

  function update(fields: Partial<DraftCase>) {
    setDraft((items) => items.map((item, index) => index === editing ? { ...item, ...fields } : item));
  }

  function addCase() {
    setEditing(draft.length);
    setDraft([...draft, { case_id: "", query: "", category: "", tags: [], ids: "" }]);
  }

  function removeCase() {
    setDraft(draft.filter((_, index) => index !== editing));
    setEditing(null);
  }

  function save() {
    onSave(draft.map(({ ids, category, ...item }) => ({
      ...item,
      category: category.trim() ? category : null,
      expected_knowledge_ids: ids.split(/[\s,，]+/).filter(Boolean).map((id) => {
        const value = Number(id);
        return /^\d+$/.test(id) && Number.isSafeInteger(value) ? value : id;
      }),
    })));
  }

  return (
    <div className="evaluation-fields">
      <div className="evaluation-table-container">
        <table className="evaluation-table" aria-label="题目预览">
          <thead><tr><th>题目 ID</th><th>操作</th><th>查询</th><th>分类</th><th>标签</th><th>标注知识 ID</th></tr></thead>
          <tbody>
            {draft.map((item, index) => (
              <tr key={index}>
                <td>{item.case_id || "待填写"}</td>
                <td><Button type="link" size="small" disabled={busy} onClick={() => setEditing(index)} aria-label={`编辑 ${item.case_id || "新题"}`}>编辑</Button></td>
                <td>{item.query || "待填写"}</td>
                <td>{item.category || "全部"}</td>
                <td>{item.tags.join("、") || "—"}</td>
                <td>{item.ids || "库外题"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {current && (
        <fieldset ref={editor} className="evaluation-editor" disabled={busy}>
          <legend>编辑题目</legend>
          <div className="evaluation-field">
            <label htmlFor="evaluation-case-id">题目 ID</label>
            <Input id="evaluation-case-id" value={current.case_id} onChange={(event) => update({ case_id: event.target.value })} />
          </div>
          <div className="evaluation-field">
            <label htmlFor="evaluation-query">查询</label>
            <Input.TextArea id="evaluation-query" rows={2} value={current.query} onChange={(event) => update({ query: event.target.value })} />
          </div>
          <div className="evaluation-field">
            <label htmlFor="evaluation-category">分类</label>
            <Input id="evaluation-category" value={current.category} onChange={(event) => update({ category: event.target.value })} />
          </div>
          <div className="evaluation-field">
            <label htmlFor="evaluation-tags">标签</label>
            <Select id="evaluation-tags" mode="tags" disabled={busy} value={current.tags} onChange={(tags) => update({ tags })} />
          </div>
          <div className="evaluation-field">
            <label htmlFor="evaluation-knowledge-ids">标注知识 ID</label>
            <Input id="evaluation-knowledge-ids" value={current.ids} onChange={(event) => update({ ids: event.target.value })} placeholder="用逗号分隔，留空为库外题" />
          </div>
          <div className="evaluation-actions">
            <Button onClick={() => setEditing(null)}>收起编辑</Button>
            <Button danger onClick={removeCase}>移除本题</Button>
          </div>
        </fieldset>
      )}
      <div className="evaluation-actions">
        <Button disabled={busy} onClick={addCase}>添加题目</Button>
        <Button type="primary" disabled={busy} loading={saving} onClick={save}>保存为新版本</Button>
      </div>
    </div>
  );
}
