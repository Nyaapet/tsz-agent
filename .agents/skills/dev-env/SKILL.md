---
name: dev-env
description: 诊断或按授权准备 tsz-agent API/worker、本地独立 Postgres、Rust 对接和模型配置，核实两进程版本及凭据隔离；不执行服务器部署。
---

# Agent 本地环境

遵循 [AGENTS.md](../../../AGENTS.md)。诊断默认只读；已授权本地准备时可启动本任务独立资源，不能接管未知进程或沿用生产/其他任务数据库。

1. 从 Git 身份核实任务 checkout、SHA/脏差异、Python 3.13 与 uv 锁文件；记录涉及的 API 和 worker 各自的 PID、cwd、启动时间、构建来源。默认 8390 仅为定位起点，当前 HEAD 不证明旧进程加载版本。
2. 读取 [运行说明](../../../README.md) 与 `src/tsz_agent/config.py`，脱敏核实 Agent 数据库、Rust base URL、两个方向的服务凭据来源。Agent 不连接业务数据库；密钥、完整 headers、原始异常及整份 env 不输出。
3. API/worker 启动不自动迁移。核实数据库归属和 schema 后，才显式执行 `uv run --env-file .env alembic upgrade head`；启动入口分别为 `uv run --env-file .env uvicorn tsz_agent.app:create_app --factory --host 127.0.0.1 --port <port>` 和 `uv run --env-file .env python -m tsz_agent.worker`。不以启动试探未知库。
4. 按任务入口核对模型与 provider。智能词库和词库助手从 API 调用配置的 DeepSeek。探测与旧命题核对实际模型选择，使用 ChatGPT 时 API 和 worker 共享私有 auth 目录，隔离测试使用专用目录，禁止复制或输出用户凭据。诊断不自动登录、探测或使用真实额度，真实调用沿用用户明确授权及预算。
5. `/healthz` 检查进程，受保护的 `/readyz` 检查 API 数据库、迁移版本与相关表。智能词库按 Rust → Agent API 链路验收。当前 Rust 已退役旧命题回调，仅维护旧命题协议时检查 worker、授权回调和已固定模型。模型推理须用相应实际调用验证。

Rust 接口或页面代理问题按实际涉及 checkout 读取各仓 dev-env；版本和接口以真实调用、当前 OpenAPI 与 [对接约定](../../../docs/integration.md) 核实。测试数据库与 provider 隔离细节见 [test](../test/SKILL.md)。
只停止本任务拥有且身份明确的进程，不批量 kill、清库或删除共享 auth 目录。记录服务句柄、日志与临时资源清理方式，结束定向清理并复查。
交付涉及进程的版本、URL、数据与服务去向、模型来源和已验证/待验证项。服务器发布仍需核实其专用流程和对应授权，不套用 Rust 部署脚本。
