import { Alert, Button } from "antd";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { EvaluationDatasetEditor } from "./EvaluationDatasetEditor";
import { EvaluationRuns } from "./EvaluationRunReport";
import { evaluationMessage, getVersion, importDataset, listDatasets, saveVersion } from "./evaluationApi";
import type { EvaluationCaseInput, EvaluationDataset, EvaluationVersion } from "./evaluationApi";

export function Evaluation() {
  const [datasets, setDatasets] = useState<EvaluationDataset[]>([]);
  const [version, setVersion] = useState<EvaluationVersion>();
  const [name, setName] = useState("");
  const [file, setFile] = useState<File>();
  const [operation, setOperation] = useState<"load" | "import" | "save" | null>("load");
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const busy = operation !== null;

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const catalog = await listDatasets(controller.signal);
        const first = catalog[0];
        const initial = first ? await getVersion(first.id, first.versions[0].version, controller.signal) : undefined;
        if (controller.signal.aborted) return;
        setDatasets(catalog);
        setVersion(initial);
      } catch (failure) {
        if (!controller.signal.aborted) setError(evaluationMessage(failure));
      } finally {
        if (!controller.signal.aborted) setOperation(null);
      }
    }
    void load();
    return () => controller.abort();
  }, []);

  const dataset = datasets.find(({ id }) => id === version?.dataset_id);

  function showNewVersion(created: EvaluationVersion) {
    const summary = { id: created.id, version: created.version, created_at: created.created_at };
    setDatasets((catalog) => {
      const existing = catalog.find(({ id }) => id === created.dataset_id);
      if (existing) {
        return catalog.map((item) => item === existing ? { ...item, versions: [summary, ...item.versions] } : item);
      }
      return [{ id: created.dataset_id, name: created.dataset_name, versions: [summary] }, ...catalog];
    });
    setVersion(created);
  }

  async function openVersion(datasetId: number, versionNumber: number) {
    setOperation("load");
    setError("");
    setFeedback("");
    try {
      setVersion(await getVersion(datasetId, versionNumber));
    } catch (failure) {
      setError(evaluationMessage(failure));
    } finally {
      setOperation(null);
    }
  }

  async function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || busy) return;
    setOperation("import");
    setError("");
    setFeedback("");
    try {
      showNewVersion(await importDataset(name, file));
      setFeedback("已导入题集");
      setName("");
      setFile(undefined);
      if (fileInput.current) fileInput.current.value = "";
    } catch (failure) {
      setError(evaluationMessage(failure));
    } finally {
      setOperation(null);
    }
  }

  async function save(cases: EvaluationCaseInput[]) {
    if (!version || busy) return;
    setOperation("save");
    setError("");
    setFeedback("");
    try {
      const created = await saveVersion(version.dataset_id, cases);
      showNewVersion(created);
      setFeedback(`已保存版本 ${created.version}`);
    } catch (failure) {
      setError(evaluationMessage(failure));
    } finally {
      setOperation(null);
    }
  }

  return (
    <div className="page-content evaluation-page">
      <h1>检索评测</h1>
      {error && <Alert className="page-alert" type="error" title={error} showIcon />}
      {feedback && <p role="status" className="evaluation-feedback">{feedback}</p>}
      <section className="work-panel evaluation-panel" aria-labelledby="evaluation-import-title">
        <h2 id="evaluation-import-title">导入题集</h2>
        <form className="evaluation-form" onSubmit={upload}>
          <label>题集名称<input required disabled={busy} value={name} onChange={(event) => setName(event.target.value)} /></label>
          <label>JSONL 文件<input ref={fileInput} type="file" accept=".jsonl,.ndjson" required disabled={busy}
            onChange={(event) => setFile(event.target.files?.[0])} /></label>
          <Button htmlType="submit" loading={operation === "import"} disabled={busy || !name.trim() || !file}>导入题集</Button>
        </form>
      </section>
      <section className="work-panel evaluation-panel" aria-labelledby="evaluation-dataset-title">
        <h2 id="evaluation-dataset-title">题集版本</h2>
        {version && dataset ? (
          <>
            <div className="evaluation-form">
              <div className="evaluation-field">
                <label htmlFor="evaluation-dataset">题集</label>
                <select id="evaluation-dataset" value={dataset.id} disabled={busy} onChange={(event) => {
                  const chosen = datasets.find(({ id }) => id === Number(event.target.value));
                  if (chosen) void openVersion(chosen.id, chosen.versions[0].version);
                }}>
                  {datasets.map(({ id, name }) => <option value={id} key={id}>{name}</option>)}
                </select>
              </div>
              <div className="evaluation-field">
                <label htmlFor="evaluation-version">题集版本</label>
                <select id="evaluation-version" value={version.version} disabled={busy} onChange={(event) =>
                  void openVersion(dataset.id, Number(event.target.value))}>
                  {dataset.versions.map(({ version, id }) => <option value={version} key={id}>版本 {version}</option>)}
                </select>
              </div>
            </div>
            <EvaluationDatasetEditor key={version.id} version={version} busy={busy} saving={operation === "save"} onSave={save} />
          </>
        ) : <p role="status">{busy ? "正在加载题集…" : "暂无题集。请先导入 UTF-8 JSONL 文件。"}</p>}
      </section>
      {version && <EvaluationRuns key={version.id} versionId={version.id} disabled={busy} />}
    </div>
  );
}
