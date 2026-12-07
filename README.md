# RAG V1

录入标准问答后，Worker 在后台建库。管理台可查看状态、重试失败的知识并调试检索。检索 API 使用 Dense 与原生 BM25 召回、RRF 融合和硅基流动精排。

## 准备外部服务

通过独立的 Docker Compose 项目启动 PostgreSQL 和 Milvus，并将服务端口绑定到本机。由该项目提供已创建的 PostgreSQL 业务数据库及其账号，以及可用的 Milvus 数据库。验收环境使用 PostgreSQL 17、Milvus Standalone 2.6.25、Python 3.11 和 Node.js 24。

安装 `uv` 后，从仓库根目录进入 `apps/api`，复制配置示例并填入实际连接信息。

```powershell
cd apps/api
Copy-Item .env.example .env
uv sync --locked --python 3.11
```

FastAPI、Worker 和发布命令均从 `apps/api` 读取 `.env`。同名进程环境变量优先。将 `DATABASE_URL`、`MILVUS_URI` 和 `MILVUS_DB_NAME` 指向外部部署，Milvus 启用认证时填写 `MILVUS_TOKEN`。向后端提供 `SILICONFLOW_API_KEY`。连接信息和密钥只保存在部署环境。

## 发布

在 `apps/api` 依次执行两个独立命令。

```powershell
uv run --locked alembic upgrade head
uv run --locked python -m rag_service.init_milvus
```

迁移管理目标 PostgreSQL 数据库的 RAG 业务表。Milvus 初始化创建知识集合和索引，或校验现有结构并补建缺失的索引，随后加载集合。若提示结构不兼容，请确认 `MILVUS_COLLECTION` 和文本长度配置。使用新集合前应确认现有知识的建库状态与目标集合一致。

## 启停

在三个终端分别运行下列命令。FastAPI 和 Worker 启动时只检查配置及外部连接，依赖准备完成后才开始服务。

| 组件 | 工作目录 | 命令 |
| --- | --- | --- |
| FastAPI | `apps/api` | `uv run --locked uvicorn rag_service.app:create_app --factory --host 127.0.0.1 --port 8000` |
| Worker | `apps/api` | `uv run --locked python -m rag_service.worker` |
| 管理台 | `apps/web` | 依次运行 `npm ci`、`npm run build`、`npm run preview -- --port 4173 --strictPort` |

打开管理台 `http://127.0.0.1:4173` 使用录入、建库状态和检索调试。管理台在本机将 `/api` 请求代理到 8000 端口，调用方可直接访问 API 文档 `http://127.0.0.1:8000/docs`。

用 `Ctrl+C` 停止对应的 RAG 组件，重新执行该组件的启动命令即可重启。PostgreSQL 和 Milvus 继续由各自的 Compose 项目运行。

## 验收

在管理台录入问答并记录返回的知识 ID。在状态页手动刷新，确认记录变为「已建库」，然后在检索调试页用相关问法查询同一 ID。失败记录可以在状态页查看原因，执行「重试」后仍用原 ID 跟踪。也可通过公开 API 查看分页状态和检索诊断。

自动化测试需要独立的测试环境。在 `apps/api` 运行 `uv run --locked pytest` 前，设置 `RAG_TEST_DATABASE_URL` 和 `RAG_TEST_MILVUS_URI`。测试账号需要在隔离实例创建临时数据库和集合的权限。要用硅基流动运行固定样例，另设置 `RAG_TEST_REAL_SILICONFLOW_API_KEY`，然后运行 `uv run --locked pytest -s tests/test_retrieval_acceptance.py`。 [12 条固定样例](apps/api/tests/fixtures/retrieval_acceptance.json)
