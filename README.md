# tsz-agent

天生会背的 Agent 服务。智能词库由 `tsz-admin` 经 `tsz-rust` 调用智能词库板块 API，Agent 生成待编辑的候选并记录来源与执行回执。草稿保存、发布与权限校验由 `tsz-rust` 执行。Agent 使用独立 PostgreSQL。

`v1` 仍提供词库助手、模型连接与调用账本。旧命题委托、审核事件和 worker 仍保留兼容实现。当前 `tsz-rust` 已退役旧命题委托和回调，学习单选由 Rust 按已发布词义出题。[两端对接约定](docs/integration.md)

## 本地运行

Python 3.13，依赖用 uv 安装。CI 和容器目前使用 uv 0.11.16，版本见 [CI](.github/workflows/ci.yml) 与 [Dockerfile](Dockerfile)。复制 `.env.example` 为 `.env`，配置独立的 Agent 数据库、`TSZ_AGENT_TSZ_BASE_URL` 及两个方向各自的随机服务凭据（至少 32 字符）。具体字段见 [配置定义](src/tsz_agent/config.py)。运行智能词库及旧版词库助手时使用 DeepSeek 配置。

先在仓库根目录安装依赖并迁移独立数据库，再启动 API。

### ARM64 与 multi-platform 镜像

现有 `tshb-test` 发布工作流继续构建 `linux/amd64` 归档。需要在 Apple silicon 或 Docker Sandboxes 中运行 Agent 时，使用 Buildx 的独立入口：

```sh
# 本地 ARM64 验证，镜像会加载到当前 Docker Engine
MULTIPLATFORM_PLATFORMS=linux/arm64 \
  deploy/build-multiplatform.sh load tsz-agent:arm64 .

# 生成包含 amd64 与 arm64 的 OCI manifest 归档
MULTIPLATFORM_OUTPUT=/tmp/tsz-agent.oci \
  deploy/build-multiplatform.sh oci tsz-agent:multi .

# 发布到有权限的 registry
MULTIPLATFORM_PLATFORMS=linux/amd64,linux/arm64 \
  deploy/build-multiplatform.sh push registry.example.com/tsz-agent:TAG .
```

`load` 模式只接受一个平台。multi-platform manifest 需要 `push` 或 `oci` 输出，不能直接加载到本地 Docker image store。

```sh
uv sync --locked
uv run --env-file .env alembic upgrade head
uv run --env-file .env uvicorn tsz_agent.app:create_app --factory --host 127.0.0.1 --port 8390
```

旧命题队列默认通过 `DEEPSEEK_API_KEY` 直连 DeepSeek API 的 `deepseek-flash`。如已选择 ChatGPT，确认账号授权有效。维护此队列时，在另一终端启动 worker。

```sh
uv run --env-file .env python -m tsz_agent.worker
```

API 和 worker 的启动与迁移独立执行。`GET /healthz` 检查进程。`GET /readyz` 使用 Agent 服务 Bearer 凭据，检查数据库、当前 Alembic revision 和相关表。worker 启动也校验数据库就绪。真实 Rust 请求、模型调用和账号授权按实际链路另行验证。

## 智能词库 Super-Agent

词库工作台使用随包附带的 [DeepSeek V4.1 Flash 分词器](src/tsz_agent/supervisor/deepseek_flash/README.md)，在本地估计模型输入用量并提取过长历史的重点，无需联网下载词表或配置 Hugging Face 账号。先用 `uv sync --locked` 安装依赖，依赖就绪后可用 `uv run --offline --locked --env-file .env uvicorn tsz_agent.app:create_app --factory --host 127.0.0.1 --port 8390` 启动。模型生成仍需配置供应商服务。[上下文压缩和统计事件](docs/integration.md#词库-ai-工作台)

`supervisor/runtime.py` 持久化版本化计划、板块状态和供应商回执。`workflow.py` 管理板块顺序，`lexicon.py` 定义提示词、输出结构和校验，`tools.py` 负责受限词典检索，`gateway.py` 负责有界模型请求。词形和语法、释义、常见译词、关系、例句与译文等板块均由此 API 执行。

运行上节的显式迁移后启动 API。设置 `TSZ_AGENT_SUPERVISOR_ENABLED=true` 并提供 `DEEPSEEK_API_KEY`，Rust 通过服务凭据查询 `GET /v2/lexicon/capability`。有道、牛津、韦氏和剑桥各有独立的实时查询与正文解析代码。网页查询未取得资料时，可设置 `TSZ_AGENT_DICTIONARY_SEARCH_KEY` 从 Brave Search 获取摘要。模型地址默认 DeepSeek，隔离验收可将 `TSZ_AGENT_SUPERVISOR_MODEL_URL` 指向本机兼容服务并使用专属模拟凭据。运行数据归 Agent 独立数据库。

取得自动访问授权后，可在 Agent 环境中设置 `TSZ_AGENT_YOUDAO_PUBLIC_LOOKUP_ENABLED=true`。此入口遵循 `dict.youdao.com` 的 robots 规则，从公开词条提取词性、英美音标和词形。关闭直查且未取得搜索摘要时，有道显示「未配置」。直查遇到拒绝访问或限流时，Agent 停止直查并记录来源状态。[有道词典服务条款](https://c.youdao.com/dict/law/youdao_dict_service.html)

牛津和剑桥从各自主词条提取词性及英美音标。剑桥优先读取主词条列出的词形，并从独立词形页补充有明确词头对应关系的动词变形。韦氏的读音标记以原站记法展示，并保留词条列出的变形。站点拒绝访问时记录该来源的访问状态。

取得韦氏对本应用自动查询和使用返回资料的授权后，在 Agent 的私有配置中设置 `TSZ_AGENT_MERRIAM_WEBSTER_API_KEY` 并重启 API。韦氏随后改用官方 Collegiate API，只取匹配词条的词性、原站读音标记及词条列出的变形。未配置时沿用网页查询。API 失效或限流会显示该来源不可用。授权与品牌展示要求见[韦氏 API 条款](https://dictionaryapi.com/info/terms-of-service)及[官方 FAQ](https://dictionaryapi.com/info/frequently-asked-questions)。

Rust 提供当前的编辑者、草稿和词库参考，`POST /v2/lexicon/advance` 按 run ID 和绑定快照每次推进一个板块，返回已有候选、来源和进度。同一 run 重放已保存结果，未知的供应商结果不重发。符合条件的面板可读取候选或用新 run 强制生成。编辑需人工核对并在后台保存。发布涉及这些契约时先确认混合版本兼容，再按 Agent 迁移和服务、Rust、Admin 的依赖顺序更新。[候选复用与强制刷新](docs/features/lexicon-candidate-reuse/README.md)

## 本机 ChatGPT 账号登录

支持直连 DeepSeek API 和个人 ChatGPT 账号并存。ChatGPT 通过官方 Sign in with ChatGPT 授权套餐调用，不需要 OpenAI API Key，也不读取 Codex 的登录凭据。配套后台在「个人设置 → 模型账号」管理账号，在「出题模型」测试和保存 Agent 模型配置。该配置用于旧命题队列，智能词库生成继续使用自己的 DeepSeek 配置。也可使用本机命令行管理账号。三端接口、权限与兼容说明见[后台登录接入记录](docs/features/chatgpt-admin/README.md)。

```sh
uv run python -m tsz_agent.auth login chatgpt
uv run python -m tsz_agent.auth status chatgpt
uv run python -m tsz_agent.auth models chatgpt
```

在本机浏览器完成账号登录与套餐使用授权。默认凭据目录为 `~/.config/tsz-agent/chatgpt`，目录权限 `0700`，凭据文件 `0600`，不要提交或共享。可用 `--auth-dir /absolute/private/path` 或环境变量 `TSZ_AGENT_CHATGPT_AUTH_DIR` 指定独立目录；从 `.env` 加载该变量时命令需加 `uv run --env-file .env`。API 与 worker 必须使用同一目录。

ChatGPT 登录默认启用，无需额外设置环境变量；如需关闭，在 `.env` 设置 `TSZ_AGENT_CHATGPT_ENABLED=false` 后重启 API/worker。模型目录来自当前账号的授权结果，不硬编码模型名；先调用 `POST /v1/model-probes` 显式探测，待 `GET /v1/model-probes` 中相应模型为 `available`，再用已有 `PUT /v1/model-selection` 选择：

```json
{"source":"chatgpt","provider_id":"<已登录账号的 client_id>","model_id":"<目录返回的 model_id>"}
```

内部接口继续要求 `TSZ_AGENT_API_TOKEN`。模型列表不等于推理成功；探测会使用套餐额度。可用下面的命令管理多个已授权账号，`--account` 使用 `status` 返回的 `client_id`：

```sh
uv run python -m tsz_agent.auth login chatgpt --account <client_id>
uv run python -m tsz_agent.auth use chatgpt --account <client_id>
uv run python -m tsz_agent.auth logout chatgpt --account <client_id>
```

`login` 不指定账号时添加账号，指定时重新授权原账号；只有身份验证成功才替换凭据。切换账号后重新探测与选择，任务创建时固定账号和模型，旧任务继续绑定原账号。退出会尝试远端撤销，再清除本地 token，保留注册关系；远端撤销未确认会明确提示。登录过期、撤销、无套餐授权或额度耗尽时停止该路径，不自动更换账号或切到付费 API。

ChatGPT 路径使用 `store=false` 的流式 Responses API，不执行工具，只接受最终完成事件中的文本 JSON。已知 token 与缓存回执写入原有账本，套餐费用保持 `null`。当前官方预览不支持 `max_output_tokens`，本地预算只能限制后续调用并在回执超额时拒绝结果，**不能保证供应商单次硬 token 上限**；超时、断流及取消也不代表未消费额度。请在 [ChatGPT Usage](https://chatgpt.com/settings/usage) 设置应用使用限制。

该实现用于符合官方条件的个人本地/自托管使用；商业或远程托管应用须另行确认接入资格。协议依据：[官方授权流程](https://developers.openai.com/siwc/token-sharing-open-source/sign-in)、[套餐调用限制](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)。需要关闭 ChatGPT 登录入口时显式设置 `TSZ_AGENT_CHATGPT_ENABLED=false`。

## 自托管服务器上的 ChatGPT 登录

服务器使用 `TSZ_AGENT_CHATGPT_LOGIN_MODE=ssh`；本机开发继续使用默认 `local`。`deploy/compose.yaml` 默认启用服务器模式，并为 API/worker 挂载同一个私有 `chatgpt-auth` 卷。新安装按文件中的命令使用 `--project-name tsz-agent`；已有部署保留原项目名，登录时用 `--container` 指定实际 API 容器。镜像中目录为 `/var/lib/tsz-agent/chatgpt`，属主为运行用户，目录/文件权限为 `0700`/`0600`。已有绑定目录也可继续使用，但必须让 API、worker 和容器内命令读取相同路径。

在**你的电脑**的本任务 Agent checkout 中，使用已有 SSH 配置运行（SSH 主机名按部署环境替换）：

```bash
uv run python -m tsz_agent.auth login chatgpt --ssh-host tshb-test
```

默认目标容器是 `tsz-agent-api-1`；自定义容器名时加 `--container <名称>`。SSH 用户必须能执行该容器中的命令；程序保留 SSH 主机校验，不关闭验证，也不读取服务器 `.env` 或向本机分发服务 token。

程序先在服务器持久化主机身份及短期交接记录，再在本机启动原有官方 PKCE/OIDC 登录。只把本次选中账号通过 SSH 标准输入交给服务器；服务器保留自身 host ID、其他账号和当前选择。空账号库自动选中首个账号；添加其他账号后，在后台显式切换。指定已有 `client_id` 可重新授权同一账号：

```bash
uv run python -m tsz_agent.auth login chatgpt --ssh-host tshb-test --account <client_id>
```

成功后本机暂存凭据自动删除，后续仅服务器刷新。交接结果未知时，私有暂存包保留在本机凭据目录的 `handoffs/<交接ID>/`，目录/文件权限为 `0700`/`0600`；按终端提示恢复或取消，不要手工复制 token：

```bash
uv run python -m tsz_agent.auth login chatgpt --ssh-host tshb-test --resume <交接ID>
```

```bash
uv run python -m tsz_agent.auth login chatgpt --ssh-host tshb-test --cancel-handoff <交接ID>
```

恢复会先确认服务器回执，已完成的交接只返回结果，不覆盖服务器后来轮转的 token。取消不会撤销一个已经完成迁移的共享会话；已完成时仅确认结果并清除本机副本。退出或其他重授权会阻止迟到交接重新写回旧凭据。待提交交接有效期 10 分钟，超时后需重新授权。

回到「个人设置 → 模型账号」刷新并选择账号，再到「出题模型」测试和保存。服务器模式不再返回无法抵达的本机回调链接。`GET /v1/chatgpt/setup` 返回 `login_method: local|ssh`。使用服务器模式时，确认 Agent API 和 worker 同版本，避免旧进程写凭据时丢弃交接字段。配套 Rust 和 Admin 须识别 setup 响应才能展示登录指引。本机凭据通过 SSH 标准输入交接。

流程依据：[官方自托管 VM 说明](https://developers.openai.com/siwc/token-sharing-open-source/self-hosted-vms)。真实账号授权由账号持有人在官方页面完成，合成测试不代表真实账号或套餐已验收。

## 服务接口

Rust 使用 `Authorization: Bearer <TSZ_AGENT_API_TOKEN>` 访问 Agent，`/healthz` 可免鉴权。浏览器经 Rust 的用户或管理端接口读取结果，服务凭据只在服务端使用。

| 路径 | 用途 |
| --- | --- |
| `/v2/lexicon/{capability,advance,candidates,refresh,dictionary-reference}` | 智能词库能力、生成进度、候选复用与词典参考 |
| `/v2/lexicon/{form-assistant,example-assistant}` | 核对单条词形或例句候选并建议修改 |
| `/v2/lexicon/studio/chat` | 工作台流式问答、整理编辑规则和试生成预览，支持直接传入截图 |
| `/v1/lexicon-assistant/*` | 旧版词库助手的能力、问答和词形建议 |
| `/v1/chatgpt/*`、`/v1/model-probes`、`/v1/model-selection` | 账号管理、显式模型探测与模型选择 |
| `/v1/model-calls`、`/v1/model-costs`、`/v1/model-costs/overview` | 调用、用量、缓存和费用预估 |
| `/v1/runs`、`/v1/review-events` | 退役命题链路的兼容接口，包含任务状态、取消和审核反馈 |

[对接约定](docs/integration.md) 说明数据归属、版本及回执。具体请求由 [Agent OpenAPI](docs/openapi.json) 描述。旧版 Rust 委托的 [来源校验 schema](docs/tsz-input.schema.json) 由 Agent 输入模型导出，Rust 接口以对应版本的 OpenAPI 和实现为准。

## 验证

针对智能词库选跑相关 `tests/test_supervisor*.py`，针对旧命题、存储或模型按调用链选跑相应测试。契约变更检查两个 JSON 导出：

```sh
uv run python -m tsz_agent.export_openapi --check
```

数据库测试仅接受当前任务独占的 loopback `tsz_agent_test`，fixture 会清空 Agent 测试表。以 `TSZ_AGENT_DATABASE_URL` 指向该库并显式迁移，再把相同地址传入 `TEST_DATABASE_URL`。未配置 `TEST_DATABASE_URL` 时集成测试会跳过。最终质量门与环境隔离见 [测试流程](.agents/skills/test/SKILL.md) 和 [CI](.github/workflows/ci.yml)。

模拟模型与词典响应可验证调用边界和故障处理。真实联调用指定版本检查 Rust 权限、生成和保存后回读，真实模型质量按单独授权的样本和额度验收。

### 质量样本

旧版命题的质量评测输入按 `evaluate.Suite` 格式保存：冻结目标与候选，独立标注禁止选项/是否应提出修订。评测样本不作为提示示例。默认只检查样本结构：

```sh
uv run python -m tsz_agent.evaluate --suite evals/example.json
```

在用户明确授权付费试跑及预算后，配置真实 API Key 并加 `--live`。开发样例用于回归，质量仍需教研标注和人工审核。

智能词库释义使用独立的 [回归样本](evals/lexicon_definitions.json)。默认离线回放历史候选，输出实际正文、词义索引差异与每条词义的人工审核标准：

```sh
uv run python evals/lexicon_definitions.py
```

取得真实模型调用授权后加 `--live`，每个选中的样本调用一次 DeepSeek（不指定 `--case` 时运行全部样本），使用当前代码的释义提示词、实时词典参考与输出校验器。评估不写入词库或共享候选缓存。缺失、多出或重复的词义索引会标出；新候选正文需按 `criterion` 人工复核，`baseline_verdict` 只描述对应的历史产出。等级、方式和语法绑定尚无生成候选，未纳入本套正文回归。

## 部署

API 和 worker 使用同一 Linux 镜像，Compose 的 API 端口仅绑定宿主 loopback。数据库和 Rust 使用各容器可达的地址。启用测试服 CD 后，由 main 提交对应的成功 CI 触发发布。发布前显式迁移独立 Agent 库。配置、镜像校验和回退保护见 [Agent 测试服发布](deploy/README.md)。

## 功能记录

- [智能词库候选复用](docs/features/lexicon-candidate-reuse/README.md)
- [ChatGPT 后台与自托管登录](docs/features/chatgpt-admin/README.md)
- [超管 AI 账本](docs/features/admin-ai-ledger/README.md)与[费用预估](docs/features/model-cost-overview/README.md)
- [旧命题模型输入精简](docs/features/compact-model-input/README.md)
