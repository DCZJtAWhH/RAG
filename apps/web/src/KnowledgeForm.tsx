import { Alert, Button, Form, Tabs } from "antd";
import { useState } from "react";
import { createKnowledge } from "./api";
import type { KnowledgeInput, KnowledgeRecord } from "./api";
import { KnowledgeFields, showKnowledgeErrors } from "./KnowledgeFields";
import { KnowledgeImport } from "./KnowledgeImport";
import { KnowledgeStatusTag } from "./KnowledgeStatusTag";

const initialValues: KnowledgeInput = { category: "", questions: [""], answer: "" };

export function KnowledgeForm() {
  return (
    <div className="page-content knowledge-page">
      <h1>知识录入</h1>
      <Tabs items={[
        { key: "single", label: "单条录入", children: <SingleKnowledgeForm /> },
        { key: "batch", label: "批量录入", children: <KnowledgeImport /> },
      ]} />
    </div>
  );
}

function SingleKnowledgeForm() {
  const [form] = Form.useForm<KnowledgeInput>();
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState<KnowledgeRecord | null>(null);
  const [error, setError] = useState("");

  async function submit(input: KnowledgeInput) {
    setSaving(true);
    setError("");
    setSaved(null);
    try {
      const record = await createKnowledge(input);
      form.resetFields();
      setSaved(record);
    } catch (failure) {
      setError(showKnowledgeErrors(form, failure));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="single-knowledge">
      <p className="page-description">同一条知识可包含多种问法，所有问法共用一个答案。</p>
      {saved && (
        <Alert
          className="page-alert"
          title={
            <span className="submission-result">
              已保存 · 知识 ID <strong>{saved.id}</strong> <KnowledgeStatusTag status={saved.status} />
            </span>
          }
          action={<Button type="link" href="#status">查看建库状态</Button>}
          showIcon
          type="success"
        />
      )}
      {error && <Alert className="page-alert" type="error" title={error} showIcon />}
      <div className="work-panel knowledge-form">
        <Form
          form={form}
          name="single-knowledge"
          layout="vertical"
          initialValues={initialValues}
          disabled={saving}
          onFinish={submit}
          requiredMark={false}
        >
          <KnowledgeFields />
          <div className="form-actions">
            <Button type="primary" htmlType="submit" loading={saving}>保存知识</Button>
          </div>
        </Form>
      </div>
    </div>
  );
}
