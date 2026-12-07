import { Tag } from "antd";
import type { KnowledgeStatus } from "./api";

export const statusLabels: Record<KnowledgeStatus, string> = {
  pending: "待向量化",
  processing: "建库中",
  indexed: "已建库",
  failed: "建库失败",
};

const statusColors: Record<KnowledgeStatus, string> = {
  pending: "gold",
  processing: "processing",
  indexed: "success",
  failed: "error",
};

export function KnowledgeStatusTag({ status }: { status: KnowledgeStatus }) {
  return <Tag color={statusColors[status]}>{statusLabels[status]}</Tag>;
}
