# tsz-agent

所有面向用户的沟通使用简体中文。项目使用 Python 3.13、uv、FastAPI、PydanticAI、SQLAlchemy 和独立的 Agent PostgreSQL。依赖以 `pyproject.toml` 和 `uv.lock` 为准。

## 入口与边界

- `src/tsz_agent/app.py` 启动 API。`src/tsz_agent/api/supervisor.py` 和 `src/tsz_agent/supervisor/` 按板块生成智能词库建议，`src/tsz_agent/api/v1.py` 还提供助手、模型账号、探测、选择和账本。Rust 持有用户身份、编辑权限、正式词库和发布事务，Agent 只写自己的执行状态、候选和回执。候选保持 `requires_human_review=true`，核对后的草稿由 Rust 保存和发布。
- `src/tsz_agent/worker.py` 消费旧版 `/v1/runs` 命题队列。当前 Rust 已退役该委托链路，学习单选在 Rust 按已发布词义出题。维护旧协议时，正确项和干扰项只能引用旧版 Rust 授权接口返回的有效已发布词义，模型只选引用。草稿保持 `requires_human_review=true`，审核撤销、乱序及来源变化须使失效案例不再用于新任务。审核案例作为派生参考，生效的通用规则在仓库版本化维护，模型自评和未经确认的总结不入规则。
- Agent 无业务数据库权限。密钥、账号凭据、完整 HTTP headers 和原始异常消息不进入日志。模型调用保留已知回执，未知费用用 `null`。普通测试不授权账号登录、真实模型探测或使用付费与套餐额度。
- API 和 worker 启动均不自动迁移。确认数据库归属后显式运行 Alembic，迁移及回退保护见 [发布说明](deploy/README.md)。

## 开发与交付

- 新任务先 `git fetch origin`，基于最新 `origin/main` 创建独立 worktree 和 `codex/` 任务分支。已有本任务 checkout 或 PR 时复用，保留用户改动并保持每个 checkout/index 单一写入者。首次空仓初始化没有 main 时可直接使用任务分支。
- 小改动直接实施并定向验证。功能改动先核对已有能力、契约和依赖，再按风险记录设计与验收。Bug 先固定版本、保留可重复失败，再定位根因、做最小修复并沿原路径验证。方案和授权明确时继续实施，只为影响产品行为、范围、不可逆风险或缺少授权的决定提问。
- Superpowers 可用时，按阶段使用新功能的 `brainstorming`、多步骤实施的 `writing-plans`、排障的 `systematic-debugging`、回归的 `test-driven-development` 和收尾的 `verification-before-completion`。业务逻辑及可稳定复现的 Bug 优先测试先行。纯文案、静态样式和文档按风险定向检查。插件不可用时按上述项目流程推进并如实说明。复用同一设计、审查和验证证据，按宿主能力与授权使用子代理。
- 本地环境、测试和已授权交付分别使用 [dev-env](.agents/skills/dev-env/SKILL.md)、[test](.agents/skills/test/SKILL.md) 和 [ship](.agents/skills/ship/SKILL.md)。`.agents/skills` 维护流程，`.claude/skills` 提供兼容入口。
- 提交、推送、合并和部署均按用户授权推进，正常执行已有 hooks 和 CI。已授权发布使用本仓 [Agent 发布工作流](.github/workflows/deploy-tshb-test.yml)。

## 验证入口

- 开发命令、配置与验收入口见 [README](README.md)。数据库测试仅用任务独占的 loopback `tsz_agent_test`，按 [测试流程](.agents/skills/test/SKILL.md) 分别设置迁移与测试数据库变量。代码改动按风险跑受影响检查，最终门以 [CI](.github/workflows/ci.yml) 为准。纯文档检查格式、引用和规则一致性。
- 契约改动按实际消费者核对新旧组合。运行 `uv run python -m tsz_agent.export_openapi --check` 验证 Agent OpenAPI 与来源校验 schema。Rust 接口以对应 Rust checkout 的 OpenAPI 和实现为准。[两端对接约定](docs/integration.md)
- 按改动路径选择验收。智能词库检查 Rust → Agent API 的权限、生成和草稿回读，维护旧版命题协议才核对授权回调与 worker。分别报告本地检查、模拟、真实服务联调、真实模型与跳过项。服务就绪、模型目录和模拟回执分别只证明各自覆盖的行为。
