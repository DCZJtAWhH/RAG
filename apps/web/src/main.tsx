import { DatabaseOutlined } from "@ant-design/icons";
import { ConfigProvider } from "antd";
import zhCN from "antd/locale/zh_CN";
import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Evaluation } from "./Evaluation";
import { listDatasets } from "./evaluationApi";
import { KnowledgeForm } from "./KnowledgeForm";
import { KnowledgeList } from "./KnowledgeList";
import { RetrievalDebug } from "./RetrievalDebug";
import "./styles.css";

const pages = [
  { id: "knowledge", label: "知识录入", component: KnowledgeForm },
  { id: "status", label: "建库状态", component: KnowledgeList },
  { id: "retrieval", label: "检索调试", component: RetrievalDebug },
];

const evaluationPage = { id: "evaluation", label: "检索评测", component: Evaluation };

function AdminConsole() {
  const [hash, setHash] = useState(location.hash);
  const [evaluationEnabled, setEvaluationEnabled] = useState(false);
  const availablePages = evaluationEnabled ? [...pages, evaluationPage] : pages;
  const page = availablePages.find(({ id }) => hash === `#${id}`) ?? pages[0];

  useEffect(() => {
    function updatePage() {
      setHash(location.hash);
    }
    window.addEventListener("hashchange", updatePage);
    return () => window.removeEventListener("hashchange", updatePage);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    listDatasets(controller.signal)
      .then(() => {
        if (!controller.signal.aborted) setEvaluationEnabled(true);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  const Page = page.component;
  return (
    <ConfigProvider
      locale={zhCN}
      theme={{
        token: {
          colorPrimary: "#14675f",
          colorText: "#192b32",
          borderRadius: 6,
          controlHeight: 40,
          fontFamily: '"PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, sans-serif',
        },
      }}
    >
      <a className="skip-link" href="#main-content" onClick={(event) => {
        event.preventDefault();
        document.getElementById("main-content")?.focus();
      }}>跳到内容</a>
      <header className="site-header">
        <div className="header-inner">
          <div className="console-title">
            <span className="console-icon"><DatabaseOutlined /></span>
            知识库管理台
          </div>
          <nav aria-label="管理台导航">
            {availablePages.map(({ id, label }) => (
              <a key={id} href={`#${id}`} aria-current={page.id === id ? "page" : undefined}>{label}</a>
            ))}
          </nav>
        </div>
      </header>
      <main id="main-content" tabIndex={-1}>
        <Page />
      </main>
    </ConfigProvider>
  );
}

createRoot(document.getElementById("root")!).render(<AdminConsole />);
