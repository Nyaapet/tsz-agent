# 管理后台 ChatGPT 登录

目标：超管在「个人设置 → 模型账号」登录和管理 ChatGPT 账号，在「出题模型」测试并选择模型。默认直连 DeepSeek API。

## 2026-11-02：自托管登录补全

服务器登录改用本机官方 OAuth + SSH 账号交接；详细命令和恢复步骤见[运行说明](../../../README.md#自托管服务器上的-chatgpt-登录)。Agent 复用 `codex/agent-stability-test-20261102`，Rust/Admin 分别在各自 `codex/chatgpt-selfhosted-login` 工作区实施。没有新增数据库迁移，尚未部署。

- 新增独立 `GET /v1/chatgpt/setup` 与超管代理 `GET /api/v1/admin/chatgpt/setup`，只返回 `login_method: local|ssh`，旧账号 DTO 不增加字段。新 Rust 遇旧 Agent 的 setup 404、新前端遇旧 Rust 的 setup 404 时维持旧本机模式；其他错误不回退。服务器模式拒绝原有 loopback 登录发起。
- 选定账号通过 SSH stdin 交接，保留 SSH 主机校验。VM 保留 host ID、其他账号和原 active；空账号库选中首个账号。本地暂存成功后清除，未知结果可恢复；同交接重放不覆盖 VM 后续轮转。注销或重授权使迟到交接停止生效。
- 本机和服务器均复用原有 PKCE、OIDC 验证、权限隔离和刷新串行锁。只迁移本应用凭据，不读取 Codex 凭据，不把 token 交给浏览器，不自动更换当前出题模型。
- Compose 为 API/worker 挂载相同私有卷，Docker 用户拥有 `0700` 目录和 `0600` 文件。升级须先更新两个 Agent 进程，再更新 Rust 和 Admin；旧 worker 写凭据时会丢弃未知交接字段，不能在交接期间混用。旧 consumer 严格 DTO 仍保持兼容。
- 浏览器还复现了账号/模型兄弟组件 key 相同导致账号区随刷新累积的问题，现已区分 key 并补回归。

本轮验证：Agent 286 通过、4 项可选实机测试跳过；api-client 671 通过；后台登录/模型连接相关 13 项通过，类型和管理端构建通过；Rust 超管代理集成、fmt、全目标/全 feature Clippy 通过。真实本地 Admin → Rust → Agent → 存储链路验证了账号回读、显式探测/模型选择和整页重载持久化；375px 页面无横向溢出。OpenAI OAuth/模型响应及 SSH 传输使用合成替身，真实回调 HTTP、PKCE/OIDC 校验、服务器 CLI stdin 和文件写入均实际执行，不代表真实账号授权或实际 SSH 网络迁移成功。

新镜像构建因 Docker Hub/GHCR 元数据超时未完成；补充使用已有不可变 Linux 运行时挂载当前源码，在禁网、只读根目录下验证跨容器交接持久化、UID 10001、目录/文件权限与 host ID 保留。该证据不能替代新 Dockerfile 完整构建。隔离回执见容器工作区 `.task-artifacts/chatgpt-selfhosted-20261102/`，最终清理状态及完整记录见 `output/agent-stability-2026-11-02.md`。

## 依赖与范围

- 复用：Agent 已实现的官方 OAuth、独立本地凭据、模型适配与账本；主线已有 Rust 超管门禁、模型探测/选择代理和 Ant Design 模型设置。
- 新增：Agent 账号与短期登录尝试接口、Rust 白名单投影、前端账号区域，以及 `chatgpt` 模型来源的三端严格枚举同步。
- 无新增数据库迁移。本次交付包含三个仓库的配套 PR，不合并或部署。

本任务 checkout：`tsz-agent/codex/chatgpt-login`；配套 `tsz-rust/codex/chatgpt-admin`、`tsz/codex/chatgpt-admin`。均为各自已核实主分支基线加本任务工作区差异。

## 交互与权限

页面从 Rust 超管 API 发起登录，Agent 启动 `127.0.0.1` 的短期回调监听，前端展示官方授权链接并轮询结果。浏览器必须位于运行 Agent 的同一台电脑。完成后重新读取账号与模型目录；探测和模型切换仍由用户显式触发。刷新页面可恢复同一待完成尝试；取消、过期或 API 重启后不会继续使用旧授权事务。

页面展示邮箱、注册标识、已保存登录状态、套餐权限与当前账号。状态反映已保存授权，实际模型可用性由探测回执确认。新增账号、重授权与切换均不改变已有任务固定的账号和模型。首次授权套餐后展示用途说明，浏览器仅保存此说明的确认标记。

所有后台接口要求超管；普通管理员和未登录请求不得触达 Agent。Agent 接口要求服务 token，账号与授权响应 `Cache-Control: no-store`。账号 DTO 严格拒绝额外字段，访问/刷新/ID token、主机凭据与上游异常原文不传到浏览器。Rust 和 api-client 同时校验官方授权源与 loopback 回调，恢复中的授权链接也遵守同一校验。

账号文件锁等待和远端撤销各有 5 秒预算；撤销超时后仍清除本地 token，并返回远端撤销未确认。ChatGPT 目录查询（含凭据续期）整体限制为 5 秒，失败仅隐藏该平台；相关 Rust 代理等待 20 秒，短于前端普通请求的 30 秒截止时间。

一次只允许一个页面登录尝试；账号切换/退出在待授权期间被拒绝。尝试留在单个 API 进程内，最多保留 32 个未过期记录；本机 API 应使用单进程。退出尝试远端撤销并清除本地 token；远端撤销未确认时明确提示到 ChatGPT 设置断开应用。

## 接口

| 后台接口 | Agent 接口 | 作用 |
|---|---|---|
| `GET /api/v1/admin/chatgpt` | `GET /v1/chatgpt/accounts` | 账号状态与待完成尝试 |
| `POST /api/v1/admin/chatgpt/login` | `POST /v1/chatgpt/login` | 添加账号或重新授权 |
| `GET/DELETE /api/v1/admin/chatgpt/login/{attempt_id}` | `GET/DELETE /v1/chatgpt/login/{attempt_id}` | 状态、取消 |
| `PUT /api/v1/admin/chatgpt/account` | `PUT /v1/chatgpt/account` | 切换目录所用账号 |
| `DELETE /api/v1/admin/chatgpt/accounts/{client_id}` | `DELETE /v1/chatgpt/accounts/{client_id}` | 退出指定账号 |

后台通过 `/api/v1/admin/ai-models/probes` 和 `/api/v1/admin/ai-models/model` 探测并选择模型，`source=chatgpt`，`provider_id` 为已授权注册的 client ID。须先探测再选择。API/worker 共用 `TSZ_AGENT_CHATGPT_AUTH_DIR`；ChatGPT 登录默认启用，显式设置 `TSZ_AGENT_CHATGPT_ENABLED=false` 可关闭。

## 验证与兼容

代码验证覆盖：账号投影与鉴权、真实 loopback 回调的拒绝/取消/恢复、UI 错误与退出提示、ChatGPT 模型保存后独立重读、严格 schema 与不可信链接拒绝。

本地验收使用本任务独立 PostgreSQL/Redis 和本任务构建的 Rust/Agent、Vite dev 代理。后台登录、Rust 超管权限、Rust → Agent 服务鉴权、模型探测登记、选择写库及刷新重读为真实三端 HTTP/存储路径。OpenAI 账号与模型供应商使用明确标记的合成 fixture，不证明真实 ChatGPT 授权或真实模型可用；未触发付费模型调用。测试结束清理独立库、Redis、合成凭据和进程。

2026-10-29 验收结果：Agent 完整质量门通过（204 项测试通过、4 项因缺少对应运行时跳过）；api-client 660 项测试通过；后台相关 UI 18 项测试通过，lint、类型检查、格式与构建通过；Rust fmt、全 target/all-feature clippy、10 项相关测试及 OpenAPI 导出通过。内置浏览器验证真实后台登录、发起/恢复/取消授权、模拟账号状态、探测后选择并保存模型、刷新重读、退出后不自动切换模型，以及 390px 账号区域无横向溢出。临时资源已清理并独立核实目录不存在、专用监听端口关闭；脱敏截图与回执保存在本任务 `output/chatgpt-admin-acceptance/`，不纳入发布包。

新前端遇到旧 Rust 的账号端点会显示账号状态不可用，原有模型路径仍可用。新 Rust 支持旧 Agent 的原有模型来源；旧 Agent 不支持账号端点时新增账号区不可用。旧 Rust/前端不能解析 `chatgpt` 模型来源，因此使用 ChatGPT 前需先升级消费者，最后升级本机 Agent 并完成账号授权；回退前显式切回旧版本可识别的模型，并处理固定为 ChatGPT 的在途任务。没有新增迁移需要回退。

官方套餐通道的单次输出硬上限限制及费用未知口径沿用本仓 README。本次不改变线上服务配置，也不将个人本地授权方式扩展为商业托管授权。
