# RAG V1

录入标准问答后，Worker 在后台建库。管理台可查看状态、重试失败的知识并调试检索。检索 API 使用 Dense 与原生 BM25 召回、RRF 融合和硅基流动精排。

## 准备外部服务

通过独立的 Docker Compose 项目启动 PostgreSQL 和 Milvus。两个项目都需要预先创建的共享网络 `rag-backend`。在 Windows 上，从仓库根目录打开 PowerShell，设置 PostgreSQL 密码并启动服务。验收环境使用 PostgreSQL 17、Milvus Standalone 2.6.25、Python 3.11 和 Node.js 24。

```powershell
docker network inspect rag-backend *> $null
if ($LASTEXITCODE -ne 0) { docker network create rag-backend }

$env:POSTGRES_PASSWORD = 'replace_me'
docker compose --project-directory docker/postgresql up -d --wait
docker compose --project-directory docker/milvus up -d --wait
```

将 `replace_me` 换成实际密码。已有 PostgreSQL 实例时沿用原密码。本机通过 `127.0.0.1:5432` 连接 PostgreSQL 的 `rag` 数据库（用户 `rag_user`），通过 `http://127.0.0.1:19530` 连接 Milvus。若设置了 `POSTGRES_PORT`，使用该端口连接 PostgreSQL。

安装 `uv` 后，从仓库根目录进入 `apps/api`，复制配置示例并填入实际连接信息。

```powershell
cd apps/api
Copy-Item .env.example .env
uv sync --locked --python 3.11
```

在 `apps/api` 运行 `uv run --locked poe --help` 可查看所有后端任务。

FastAPI、Worker 和发布命令均从 `apps/api` 读取 `.env`。同名进程环境变量优先。将 `DATABASE_URL`、`MILVUS_URI` 和 `MILVUS_DB_NAME` 指向外部部署，Milvus 启用认证时填写 `MILVUS_TOKEN`。向后端提供 `SILICONFLOW_API_KEY`。连接信息和密钥只保存在部署环境。

## 发布

在 `apps/api` 依次执行两个独立命令。

```powershell
uv run --locked poe migrate
uv run --locked poe init-milvus
```

迁移管理目标 PostgreSQL 数据库的 RAG 业务表。Milvus 初始化创建知识集合和索引，或校验现有结构并补建缺失的索引，随后加载集合。若提示结构不兼容，请确认 `MILVUS_COLLECTION` 和文本长度配置。使用新集合前应确认现有知识的建库状态与目标集合一致。

## 启停

在三个终端分别运行下列命令。FastAPI 和 Worker 启动时只检查配置及外部连接，依赖准备完成后才开始服务。

| 组件 | 工作目录 | 命令 |
| --- | --- | --- |
| FastAPI | `apps/api` | `uv run --locked poe api` |
| Worker | `apps/api` | `uv run --locked poe worker` |
| 管理台 | `apps/web` | 依次运行 `npm ci`、`npm run build`、`npm run preview -- --port 4173 --strictPort` |

打开管理台 `http://127.0.0.1:4173` 使用录入、建库状态和检索调试。管理台在本机将 `/api` 请求代理到 8000 端口，调用方可直接访问 API 文档 `http://127.0.0.1:8000/docs`。

在「知识录入 → 批量录入」选择 UTF-8 JSONL 文件。每行包含分类 `category`、问法数组 `questions` 和答案 `answer`。文件最多 2 MiB、1,000 条。解析后可逐条编辑或删除，点击「确认录入」才会保存当前列表。已保存的知识可在「建库状态」页跟踪。

用 `Ctrl+C` 停止对应的 RAG 组件，重新执行该组件的启动命令即可重启。PostgreSQL 和 Milvus 继续由各自的 Compose 项目运行。

## Debian 12 容器部署

在安装了 Docker Engine 和 Compose 插件的服务器上，从仓库根目录执行以下命令。外部网络 `rag-backend` 连接 API、Worker、PostgreSQL 和 Milvus 的 `standalone` 服务。etcd 和 MinIO 使用 Milvus 项目的默认网络。

### 启动 PostgreSQL 和 Milvus

首次部署时创建共享网络。部署到已有环境时，沿用原来的 Compose 项目名和 PostgreSQL 凭据。如果已有数据库容器尚未接入共享网络，Compose 会重建相应的容器，请安排在维护窗口执行。

```bash
docker network inspect rag-backend >/dev/null 2>&1 || docker network create rag-backend

docker compose --project-directory docker/postgresql up -d --wait
docker compose --project-directory docker/milvus up -d --wait
```

启动 PostgreSQL 前，在当前 Shell 环境或 `docker/postgresql/.env` 中提供 `POSTGRES_PASSWORD`。如果原部署用了自定义项目名，在对应的 Compose 命令中继续使用原来的 `-p` 参数。后续用对应的 `--project-directory` 参数管理各自的数据库项目。

### 构建并启动后端

首次部署时创建后端配置，随后填入有效的 `DATABASE_URL` 和 `SILICONFLOW_API_KEY`。PostgreSQL 和 Milvus 的容器地址分别是 `postgres:5432` 和 `http://standalone:19530`。若数据库密码含有 URL 保留字符，在连接 URL 中对密码做百分号编码。其他应用配置可参考 [Python 配置示例](apps/api/.env.example)。

```bash
test -e docker/backend/.env || install -m 600 docker/backend/.env.example docker/backend/.env
```

填好配置后，构建两个镜像。用 API 镜像启动两个一次性容器，依次执行 PostgreSQL 迁移、Milvus 初始化，再启动常驻服务。更新后端版本时也按同一顺序执行。

```bash
export RAG_IMAGE_TAG="$(git rev-parse --short HEAD)"

docker compose -f docker/backend/docker-compose.yml build &&
  docker compose -f docker/backend/docker-compose.yml run --rm api poe migrate &&
  docker compose -f docker/backend/docker-compose.yml run --rm api poe init-milvus &&
  docker compose -f docker/backend/docker-compose.yml up -d --no-build
```

API 发布到宿主机的 `127.0.0.1:8000`，供同机管理台或反向代理访问。Worker 在后台消费建库任务。两个容器都使用 `unless-stopped` 重启策略。

```bash
curl -fsS --retry 15 --retry-connrefused --retry-delay 2 http://127.0.0.1:8000/docs -o /dev/null
docker compose -f docker/backend/docker-compose.yml ps
docker compose -f docker/backend/docker-compose.yml logs --tail 100 api worker
```

## 测试部署的检索评测

在测试部署的 API 和 Worker 配置中设置 `EVALUATION_ENABLED=true`，执行 PostgreSQL 迁移后重启服务。打开现有管理台并选择「检索评测」。Docker Compose 部署的 API 和 Worker 共用 `docker/backend/.env`。未启用该配置时，管理台隐藏入口，评测接口不可用。

导入 UTF-8 JSONL 题集，每行填写 `case_id`、`query` 和整数数组 `expected_knowledge_ids`，也可填写 `category` 和 `tags`。空标注数组表示库外题。编辑后保存生成新版本，旧版本和已有运行继续保留。选择版本发起运行，Worker 按队列处理并逐项保存结果。

可设置 `EVALUATION_CODE_VERSION` 为部署对应的 Git 提交 SHA。留空时，运行记录使用已安装后端源码的 SHA-256 指纹。检索 P95 使用最近秩法，即排序后的第 `ceil(0.95 × 样本数)` 项。各次运行直接使用测试部署当前连接的 PostgreSQL 和 Milvus。

报告展示全题集和各标签的指标与样本数，并列出库外题的返回内容。选择同一题集版本的运行与方案进行对比时，可查看共同样本和运行配置。质量指标和耗时按各指标的共同样本计算，执行错误率按各方自己的已结束题目计算。独立 RRF 的融合 Recall@50 使用状态过滤前的候选，对比该指标时采用各方均完成融合的有答案题。

## 验收

在管理台录入问答并记录返回的知识 ID。在状态页手动刷新，确认记录变为「已建库」，然后在检索调试页用相关问法查询同一 ID。失败记录可以在状态页查看原因，执行「重试」后仍用原 ID 跟踪。也可通过公开 API 查看分页状态和检索诊断。

自动化测试需要独立的测试环境。在 `apps/api` 运行 `uv run --locked poe test` 前，设置 `RAG_TEST_DATABASE_URL` 和 `RAG_TEST_MILVUS_URI`。测试账号需要在隔离实例创建临时数据库和集合的权限。要用硅基流动运行固定样例，另设置 `RAG_TEST_REAL_SILICONFLOW_API_KEY`，然后运行 `uv run --locked poe test-acceptance`。 [12 条固定样例](apps/api/tests/fixtures/retrieval_acceptance.json)
