import { DeleteOutlined, PlusOutlined } from "@ant-design/icons";
import { Button, Form, Input } from "antd";
import type { FormInstance } from "antd";
import { ApiError } from "./api";
import type { FieldError, KnowledgeInput } from "./api";

export function knowledgeFieldLabel({ loc }: FieldError) {
  const [, field, index] = loc;
  if (field === "category") return "分类";
  if (field === "answer") return "答案";
  if (field === "questions") return typeof index === "number" ? `问法 ${index + 1}` : "问法";
  return "";
}

export function showKnowledgeErrors(form: FormInstance<KnowledgeInput>, failure: unknown) {
  if (!(failure instanceof ApiError)) return "无法连接到服务，请稍后重试。";
  if (failure.status !== 422 || !Array.isArray(failure.detail)) return failure.message;

  const messages = [];
  for (const { loc, msg } of failure.detail as FieldError[]) {
    const [scope, field, index] = loc;
    if (scope === "body" && (field === "category" || field === "answer")) {
      form.setFields([{ name: field, errors: [msg] }]);
    } else if (scope === "body" && field === "questions" && typeof index === "number") {
      form.setFields([{ name: ["questions", index], errors: [msg] }]);
    } else {
      messages.push(msg);
    }
  }
  return messages.join("。");
}

export function KnowledgeFields() {
  return (
    <>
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
    </>
  );
}
