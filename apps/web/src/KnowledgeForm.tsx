import { DeleteOutlined, PlusOutlined } from "@ant-design/icons";
import { Alert, Button, Form, Input } from "antd";
import { useState } from "react";
import { ApiError, createKnowledge } from "./api";
import type { FieldError, KnowledgeInput, KnowledgeRecord } from "./api";
import { KnowledgeStatusTag } from "./KnowledgeStatusTag";

const initialValues: KnowledgeInput = { category: "", questions: [""], answer: "" };

export function KnowledgeForm() {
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
      if (failure instanceof ApiError && failure.status === 422 && Array.isArray(failure.detail)) {
        for (const { loc, msg } of failure.detail as FieldError[]) {
          const [scope, field, index] = loc;
          if (scope === "body" && (field === "category" || field === "answer")) {
            form.setFields([{ name: field, errors: [msg] }]);
          } else if (scope === "body" && field === "questions" && typeof index === "number") {
            form.setFields([{ name: ["questions", index], errors: [msg] }]);
          } else {
            setError(msg);
          }
        }
      } else {
        setError(failure instanceof ApiError ? failure.message : "无法连接到服务，请稍后重试。");
      }
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="page-content">
      <h1>知识录入</h1>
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
          layout="vertical"
          initialValues={initialValues}
          disabled={saving}
          onFinish={submit}
          requiredMark={false}
        >
          <Form.Item
            label="分类"
            name="category"
            rules={[{ required: true, whitespace: true, message: "请输入分类。" }]}
          >
            <Input placeholder="例如 账户安全" />
          </Form.Item>
          <Form.List name="questions">
            {(fields, { add, remove }) => (
              <fieldset className="questions-field">
                <legend>问法</legend>
                {fields.map(({ key, name, ...field }) => (
                  <div className="question-row" key={key}>
                    <Form.Item
                      {...field}
                      name={name}
                      rules={[{ required: true, whitespace: true, message: "请输入问法。" }]}
                    >
                      <Input aria-label={`问法 ${name + 1}`} placeholder="例如 如何修改邮箱？" />
                    </Form.Item>
                    {fields.length > 1 && (
                      <Button
                        type="text"
                        icon={<DeleteOutlined />}
                        aria-label={`移除问法 ${name + 1}`}
                        onClick={() => remove(name)}
                      />
                    )}
                  </div>
                ))}
                <Button className="add-question" icon={<PlusOutlined />} onClick={() => add("")}>
                  添加问法
                </Button>
              </fieldset>
            )}
          </Form.List>
          <Form.Item
            label="答案"
            name="answer"
            rules={[{ required: true, whitespace: true, message: "请输入答案。" }]}
          >
            <Input.TextArea rows={5} placeholder="输入标准答案" />
          </Form.Item>
          <div className="form-actions">
            <Button type="primary" htmlType="submit" loading={saving}>保存知识</Button>
          </div>
        </Form>
      </div>
    </div>
  );
}
