# RAG 检索服务 V1 开发规格

## 1. 本期范围

V1 交付一个独立的知识检索服务及管理台。操作人员按标准格式录入问答，后台完成向量化和索引写入，调用方通过检索 API 获取相关知识片段。

- **服务端**提供标准问答录入、异步建库、状态查询、失败重试、混合检索和精排。
- **前端**提供知识录入、建库状态和检索调试三个功能。
- **知识维护**采用只新增模式。本期的建库是将已整理的问答写入索引。文档解析与切分、存量知识编辑和删除、模型微调、自动化评估平台和答案生成留待后续。V1 使用固定样例验收检索效果。

## 2. 技术栈与项目结构

| 部分 | 选型 |
| --- | --- |
| 前端 | React、TypeScript、Vite、Ant Design |
| 后端 | Python、FastAPI、Pydantic |
| 业务数据 | 外部 PostgreSQL、SQLAlchemy 2、Alembic。FastAPI 的 PostgreSQL 访问使用异步模式和 `asyncpg`。 |
| 索引与检索 | 外部 Milvus、PyMilvus。使用原生 BM25、内置 `chinese` analyzer（Jieba）和 RRF。 |
| 模型推理 | 硅基流动托管的 `BAAI/bge-m3` 和 `BAAI/bge-reranker-v2-m3`。BGE-M3 稠密向量为 1024 维。 |
| 后台任务 | 独立 Python Worker，从 PostgreSQL 认领可执行的建库记录。 |

采用 Monorepo，`apps/web` 放管理台，`apps/api` 放 FastAPI 和 Worker。后端在 `apps/api/src/rag_service/` 按 `indexing/`、`retrieval/`、`integrations/`、`db/` 和 `workers/` 组织，`apps/api/alembic/` 保存 PostgreSQL 迁移。

PostgreSQL 和 Milvus 作为外部服务独立部署。RAG 的 FastAPI 和 Worker 通过同一份 `.env` 连接。

## 3. 外部依赖部署与连接配置

### 部署边界

| 组件 | 部署与维护方式 |
| --- | --- |
| PostgreSQL | 由外部基础设施的 `docker-compose.yml` 独立维护，负责容器启停、端口、数据卷和数据库账号。 |
| Milvus | 由外部基础设施的 `docker-compose.yml` 独立维护，负责 Milvus 及其部署所需组件、端口、数据卷和访问凭据。 |
| RAG 服务 | 独立启动前端、FastAPI 和 Worker。FastAPI 和 Worker 根据 `.env` 中的地址连接已运行的 PostgreSQL 和 Milvus。两项基础设施的启停和运维由外部部署负责。 |

### 后端 `.env` 示例

```dotenv
DATABASE_URL=postgresql+asyncpg://rag_user:replace_me@postgres.example.internal:5432/rag
MILVUS_URI=http://milvus.example.internal:19530
MILVUS_DB_NAME=default
MILVUS_TOKEN=
SILICONFLOW_API_KEY=replace_me
```

- 将示例主机名和端口替换为 FastAPI、Worker 以及初始化脚本执行环境实际可达的地址。应用在容器中运行时，地址也要从容器内验证。
- 外部部署预先提供目标 PostgreSQL 数据库和连接凭据。Milvus 开启认证时填写 `MILVUS_TOKEN`，使用已有的 Milvus 数据库。
- 仓库提交 `.env.example`，实际 `.env` 在部署环境配置。连接凭据和硅基流动 API Key 只供后端使用。

### 应用发布顺序

1. 先由外部 Docker Compose 部署启动 PostgreSQL 和 Milvus，并确认应用运行环境可以访问两项服务。
2. 配置 RAG 后端的 `.env`。通过独立部署脚本执行 `alembic upgrade head`，只维护目标 PostgreSQL 数据库中的 RAG 业务表。
3. 通过独立初始化脚本，使用同一份连接配置创建或校验 RAG 使用的 Milvus 集合和索引。
4. 启动 RAG 应用。应用启动阶段读取配置并检查连接，业务表迁移和集合初始化在发布步骤中显式执行。

## 4. 知识格式与存储

一条标准问答对应一条知识记录。

| 字段 | 类型 | 约定 |
| --- | --- | --- |
| `category` | 字符串 | 必填，去掉首尾空白，用于分类展示和精确过滤。 |
| `questions` | 字符串数组 | 至少一条有效问法，每条去掉首尾空白，按录入顺序保存。 |
| `answer` | 字符串 | 必填，去掉首尾空白。 |

将 `questions` 按顺序与 `answer` 拼成固定格式的检索文本，例如：

```text
问：如何修改邮箱？
问：绑定的邮箱可以更换吗？
答：在账户设置中进入安全页面，验证身份后修改邮箱。
```

同一份检索文本用于文档向量化、Milvus BM25 和精排候选。分类单独存储和过滤。录入时校验空值和文本长度，长度上限按所用模型与 Milvus 文本字段的限制配置。

| 存储 | 表或集合 | 内容 |
| --- | --- | --- |
| PostgreSQL | `knowledge_chunks` | 原文权威源。保存 `id`、三项知识字段、建库状态、尝试次数、错误摘要、下次重试时间、任务租约及创建、更新和建库完成时间。 |
| Milvus | `knowledge_chunks` | 保存同一个 `id`、`category`、供 BM25 分词的原始检索文本、1024 维稠密向量和 BM25 稀疏向量字段。 |

PostgreSQL 生成知识 ID，Milvus 将其作为主键并关闭自动 ID。重复处理同一条记录时以同一个 ID 执行 `upsert`。

## 5. 建库流程与失败恢复

1. FastAPI 校验录入内容，提交 PostgreSQL 事务，保存原文并将状态设为 `pending`（待向量化）。返回知识 ID 和当前状态。
2. Worker 定期扫描到期任务，通过条件更新原子地认领一条记录，递增尝试次数，写入本次认领标识和租约到期时间，将状态置为 `processing`（建库中）。未达到尝试上限的过期任务可重新认领。数据库认领事务提交后再调用外部 API，单次处理的调用超时预算应短于租约时长。
3. Worker 生成检索文本，调用硅基流动 Embedding API，校验返回 1024 维向量，再以该知识 ID 写入 Milvus。
4. Milvus 确认写入后，Worker 凭本次认领标识将 PostgreSQL 状态更新为 `indexed`（已建库），保存完成时间。过期任务的旧执行者无法覆盖新执行者写入的任务状态。
5. 请求超时、限流和上游临时故障在未达到尝试上限时退回 `pending`，记录错误和下一次执行时间。参数错误、返回维度不符，以及执行失败或租约过期且已达到尝试上限时，进入 `failed`（建库失败）。状态更新都校验本次认领标识。后台状态页支持将失败记录重置为 `pending`，重置尝试次数并立即重新排队，沿用原知识 ID。

| 故障点 | 恢复行为 |
| --- | --- |
| PostgreSQL 已提交，Worker 尚未处理就退出 | Worker 恢复后扫描并认领待处理记录。 |
| Worker 处理中断 | 租约到期后重新认领，从 PostgreSQL 读取原文并重跑。 |
| Milvus 写入超时，写入结果未知 | 按相同主键重试 `upsert`。 |
| Milvus 已写入，PostgreSQL 状态更新失败 | 重新认领后对同一主键执行 `upsert`，再补记成功状态。 |

检索只返回 PostgreSQL 状态为 `indexed` 的记录。Milvus 命中后，服务按 ID 批量回查 PostgreSQL，确认状态并获取要返回的原文。

## 6. 检索链路

| 顺序 | 步骤 | V1 默认值 |
| --- | --- | --- |
| 1 | 使用与建库一致的 BGE-M3 模型对查询做向量化 | 1024 维 |
| 2 | Milvus 执行 Dense 向量召回和原生 BM25 召回。指定分类时，两路使用相同的分类过滤条件。 | 每路 Top-50 |
| 3 | 使用 `hybrid_search` 和 RRF 融合两路候选 | 融合 Top-50 |
| 4 | 按 ID 批量回查原文，保留已建库记录，再将原始查询与候选文本送入 BGE Reranker | 返回 Top-10，候选不足时返回实际数量 |

召回、融合和精排数量由后端配置维护。检索结果按精排顺序返回 `knowledge_id`、`category`、`questions`、`answer`、融合排名和精排分数。调试信息包括配置的 Top K、实际候选数量和各阶段耗时。无命中时返回空列表。上游调用失败时返回明确的阶段错误，便于区分「没有命中」和「检索失败」。

## 7. 前端功能与接口

| 前端功能 | 用户操作 | 对应 API |
| --- | --- | --- |
| 知识录入 | 输入分类、多条问法和答案。提交后显示知识 ID 与当前建库状态。 | `POST /api/v1/knowledge` |
| 建库状态 | 分页查看知识，按状态筛选，查看更新时间和失败原因，对失败记录发起重试。 | `GET /api/v1/knowledge`、`POST /api/v1/knowledge/{id}/retry` |
| 检索调试 | 输入查询和可选分类，查看命中问答、融合排名、精排分数、候选数量和各阶段耗时。 | `POST /api/v1/retrieval/search` |

状态页在存在待处理或建库中记录时轮询刷新。检索调试页区分加载中、无命中和调用失败。

## 8. 验收标准

1. 通过管理台录入一条合法问答，PostgreSQL 保存原文并返回 ID，页面最终显示已建库，Milvus 存在同 ID 的索引记录。
2. 重复执行同一知识 ID 的建库任务，Milvus 最终可检索到一条对应记录。空分类、空问法和空答案会在录入时被拦截。
3. 模拟 Worker 中断及 Milvus 写入成功后 PostgreSQL 状态更新失败，恢复 Worker 后，同一 ID 可以重新处理并最终更新为已建库。
4. 模拟上游临时故障与重试耗尽，状态页可见失败原因，手动重试沿用原知识 ID。
5. 使用包含中文同义问法、精确关键词、中英混排或型号的固定样例，检查预期知识能否命中。指定分类时，结果全部属于该分类。
6. 检索默认采用两路各 50、融合 50、精排 10。候选不足时返回实际数量，调试页能区分空结果与上游报错。
7. PostgreSQL 和 Milvus 由外部 Docker Compose 启动。RAG 服务填写 `.env` 后可以独立启动并访问两项外部服务。停止或重启 RAG 服务时，两个外部服务保持运行。
8. 单独执行脚本可在现有 PostgreSQL 和 Milvus 实例上准备 RAG 业务表、集合和索引。重复启动应用时仅检查配置与连接。

## 实现参考

- [硅基流动 Embedding API](https://api-docs.siliconflow.cn/docs/api/embeddings-post)
- [硅基流动 Rerank API](https://api-docs.siliconflow.cn/docs/api/rerank-post)
- [Milvus 原生 BM25](https://milvus.io/docs/v2.5.x/full-text-search.md)
- [Milvus 混合检索与 RRF](https://milvus.io/docs/v2.5.x/multi-vector-search.md)
- [Milvus 中文 analyzer](https://milvus.io/docs/v2.5.x/chinese-analyzer.md)
- [Milvus Upsert](https://milvus.io/docs/v2.5.x/upsert-entities.md)
