# 工单跟踪

在 `DCZJtAWhH/RAG` 的 GitHub Issues 中跟踪工单和规格说明。在仓库目录中使用 `gh`，它会根据 Git 远程地址识别目标仓库。

## 工单操作

- 创建工单使用 `gh issue create --title "..." --body-file <file>`。单行正文也可以用 `--body`。
- 读取工单使用 `gh issue view <number> --json number,title,body,labels,comments`。
- 列出工单使用 `gh issue list --state open --json number,title,body,labels,comments`，按需指定 `--label` 和 `--state`。
- 创建子工单使用 `gh issue create --parent <parent> ...`。关联已有工单使用 `gh issue edit <parent> --add-sub-issue <child>`。旧版 `gh` 可用 `gh api --method POST repos/{owner}/{repo}/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>`。无法使用子工单时，在子工单正文开头写 `Part of #<parent>`。
- 评论使用 `gh issue comment <number> --body-file <file>`。
- 添加或移除标签使用 `gh issue edit <number> --add-label "..."` 或 `--remove-label "..."`。
- 关闭工单使用 `gh issue close <number> --comment "..."`。
- 技能要求发布工单时，创建 GitHub Issue。技能要求获取工单时，按编号读取正文、标签和评论。

## 拉取请求分流

**PRs as a request surface: no.**

此项设为 `yes` 时，`/triage` 对外部 PR 使用同一套标签和状态。读取 PR 使用 `gh pr view <number> --comments` 和 `gh pr diff <number>`。列出待分流的外部 PR 时，查询打开的 PR 并排除作者关联为 `OWNER`、`MEMBER` 或 `COLLABORATOR` 的记录。用 `gh pr comment`、`gh pr edit --add-label` 或 `--remove-label`、`gh pr close` 更新 PR。遇到单独的编号时，先尝试 `gh pr view <number>`，再尝试 `gh issue view <number>`。

## Wayfinder 工单

- 使用带 `wayfinder:map` 标签的工单记录笔记、目前的决策和待澄清事项。
- 每项工作对应一个子工单，类型标签为 `wayfinder:<type>`，其中类型取 `research`、`prototype`、`grilling` 或 `task`。无法使用子工单时，在父工单正文维护任务列表，并在子工单正文开头写 `Part of #<parent>`。
- 使用 GitHub 的工单依赖记录阻塞关系。先用 `gh api repos/{owner}/{repo}/issues/<blocker> --jq .id` 获取阻塞工单的数据库 ID，再运行 `gh api --method POST repos/{owner}/{repo}/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`。无法使用工单依赖时，在子工单正文开头写 `Blocked by: #<n>, #<n>`，并检查所列工单是否全部关闭。
- 按父工单中的顺序，选择第一个开放、未分配且无未关闭阻塞项的子工单。使用原生依赖时，通过 `issue_dependencies_summary.blocked_by` 判断是否仍有阻塞项。
- 认领时运行 `gh issue edit <n> --add-assignee @me`。解决后，在子工单评论中记录答案并关闭工单，再把结论和链接加入父工单的决策记录。
