# Agent 测试服自动发布

配置 CD 后，[Deploy Agent to tshb-test](../.github/workflows/deploy-tshb-test.yml) 由本仓 main 的推送 CI 成功触发。工作流核对实际 main、同一提交的最新 CI run 和成功 attempt。它为该提交构建 Linux amd64 镜像，在隔离 PostgreSQL 上显式迁移，并检查 API 和 worker。测试服随后使用短时下载地址从 GitHub 制品存储拉取镜像。SSH 传输发布脚本和下载请求，GitHub 凭据留在 Actions。宿主机校验制品和镜像压缩包摘要、提交标签及两个容器实际使用的镜像。

制品达到 4 MiB 时由测试服并行下载 4 个字节范围，校验每段范围及最终归档摘要。制品信息接收、下载和解包共限时 35 分钟。下载期间 SSH 断开、45 秒收不到心跳、下载超时或校验失败时，测试服结束下载进程并清理本次临时目录。校验完成后重新确认候选版本，再进入发布事务。

## 一次性接入

准备既有的 Agent Docker Compose 实例。服务器需要 Docker Compose v2 或更新版本、Bash、Python 3、util-linux 的 flock 和 sha256sum。保留现有 Compose 项目名、独立数据库、配置路径和登录态卷，并确认部署账号能管理该 Compose 实例。目录应包含：

- .env，服务自己的数据库、Rust 地址和凭据。示例字段见上一级 .env.example。
- 默认使用 deploy/compose.yaml。现有实例使用多份 Compose 文件时，按现有顺序配置原文件列表。API 和 worker 共用 TSZ_AGENT_IMAGE。
- 已初始化的独立 Agent PostgreSQL 数据库，包括 Agent 表和 Alembic 版本。首次安装先显式初始化独立库，再接入 CD。上线前确认该库有可恢复的备份。

在本仓 GitHub 配置：

| 类型 | 名称 | 值 |
| --- | --- | --- |
| 仓库变量 | TSZ_AGENT_TSHB_TEST_DIR | 上述服务器部署目录的绝对路径。配置后启用此 CD |
| 变量 | TSZ_AGENT_TSHB_TEST_DATABASE | 服务器 .env 指向的独立 Agent 数据库名，例如 tsz_agent |
| 可选变量 | TSZ_AGENT_TSHB_TEST_PROJECT | 已部署的 Compose 项目名。默认 tsz-agent |
| 可选变量 | TSZ_AGENT_TSHB_TEST_COMPOSE_FILES | 逗号分隔的 Compose 文件绝对路径。按原启动顺序填写，文件位于部署目录内。默认只读取 deploy/compose.yaml |
| tshb-test 环境 Secrets | TSHB_TEST_SSH_HOST、TSHB_TEST_SSH_USER | 测试服地址、部署账号 |
| tshb-test 环境 Secrets | TSHB_TEST_SSH_KEY、TSHB_TEST_SSH_KNOWN_HOSTS | 部署专用 SSH 私钥、已核验的主机密钥 |

使用 current 软链接和 Compose 叠加文件时，部署目录配置为其稳定的上级目录，并将 current/deploy/compose.yaml 和各叠加文件按顺序列入变量。CD 从稳定目录读取 .env 并保存发布状态。

目录变量在任务入口读取，请配置为**仓库变量**。其余变量可放在仓库或 tshb-test 环境。CD 保留服务器的 .env、Compose 文件和挂载卷。若在合入 CD 以后才配置变量，可重跑当前 main 的推送 CI 来触发首次自动发布。

在 `tshb-test` 的稳定部署目录 `.env` 中可设置 `TSZ_AGENT_SUPERVISOR_RUN_LIMIT=50`，将智能词库生成调整为每账号滚动十分钟最多 50 个新批次。未设置时仍为 12。值由服务启动时读取，由受控发布应用；其他环境不受影响。

## 迁移与恢复

- 发布前核对独立数据库名称和当前 Alembic revision。需要升级 schema 时，[发布脚本](publish.sh) 先停止 API 和 worker，再由一次性容器显式执行 Alembic 升级。新版 API 和 worker 启动后检查该版本要求的 revision，当前 head 为 `0013_model_sources`。[就绪检查](../src/tsz_agent/storage.py)
- 同一宿主机同时只允许一个发布事务。部署前再次确认候选和 CI 版本，旧候选退出。
- 验收要求受保护的 `/readyz` 返回 `ready`，API 和 worker 运行在同一候选镜像且没有发生重启。该门校验启动和数据库就绪，实际模型和 Rust 业务调用按改动范围另行验收。
- 数据库 revision 未变化时，候选启动失败可恢复已识别的旧镜像。若升级失败或新 schema 下服务启动失败，保留结果供恢复，CD 不自动降级数据库。
- 服务器的 .agent-cd/state 记录最后一次事务的提交、镜像、CI run/attempt、迁移前后版本和状态。accepted 表示验收通过。rolled_back 表示原镜像已恢复且本次发布失败。migration_failed、needs_recovery 和 stop_failed 需要先核对服务器状态。SSH 断开时按这份记录核实实际结果后再重跑。
- 手工管理部署时，以事务记录和 docker compose ps 的实际镜像为准。CD 在命令中指定本次镜像，.env 中原有的镜像设置仍由维护者管理。

升级 `0013_model_sources` 前先停止旧 API 和 worker，处理在途命题任务和探测。确认 API 与 worker 均能读取直连所需的 `DEEPSEEK_API_KEY`。如设置了旧免费档的 `TSZ_AGENT_ENTRY_ASSISTANT_MODEL`，启动前移除该配置。需要启用直连词条助手时，确认付费授权和配套版本后显式设为 `deepseek-flash`。其他值会触发配置校验失败。

该迁移仅更新 `agent_model_setting`。退役来源的选择恢复为默认直连模型，包含退役来源的探测批次失效。既有直连与 ChatGPT 选择、已锁定任务和历史账本保留。先升级 Agent 再切换配套 Rust 与 Admin。核对模型目录及当前选择，后续保存选择前重新探测。手工降级到 `0012` 不恢复已清除的选择和探测，回退前确认旧版可接受当前选择，避免混用新旧进程。

### 手工回退前核对

`0002` 调用账本、`0003` 缓存与耗时观测、`0004` 价格快照及金额、`0007` 助手账本、`0008_supervisor` 智能词库执行、`0012_example_review_v2` 例句复核证据各有数据保护，存在相应记录时会拒绝降级。保留业务回执、账本和历史结果。`0005` 和 `0006` 还会分别拦截仍在排队或运行的旧网关任务与仍在运行的模型探测。候选表和词典资料的丢失范围见[候选迁移说明](../docs/features/lexicon-candidate-reuse/README.md#迁移与验证)。[迁移代码](../migrations/versions)

手工回退 `0012` 前核对 Rust 的 `LEXICON_NEXT_ENTRY_ASSISTANT_ENABLED` 和 `LEXICON_NEXT_EXAMPLE_REVIEW_REQUIRED` 两个独立开关，关闭旧协议调用前先暂停受影响的发布写入，不能临时绕过已经启用的复核门禁。停止 Agent API、worker 和相关调用方，核对无在途写入及回退镜像对应的 Rust 版本。降级事务先取得排他锁，再检查已留存的复核证据、待结算直连生成记录及已保存的部分用量。若有相关记录，保留原 revision 和数据，不为回退清空。启动 `0011` 对应的旧镜像前移除 `TSZ_AGENT_ENTRY_ASSISTANT_MODEL=deepseek-flash`，或恢复目标旧版明确接受的原值；仅关闭 Supervisor 不能绕过旧版启动时的配置校验。回退后分别核对 API 与 worker 就绪，保持受影响入口关闭，直到配套版本就绪。正向发布也按先 Agent 后 Rust 执行上述过渡门禁，配套就绪并验收后再恢复受影响入口。

`0012` 不转换旧待审记录。测试资源清理由运维先用精确 `test_run` 只读列举 `agent_example_review_items` 和 `agent_example_review_batches`，以该范围内的完整 `item_keys` 核对所有批次引用（包括复用项），再从同批批次的 `attempts[].id` 对账到 `agent_model_calls`。同一个外部键可以存在于多个隔离范围，正式记录的 `test_run` 为 `NULL`。先停止该测试批写入；存在活动派发、待结算记录、未知费用或跨批引用时保留记录并报告，不直接删除。清理授权只覆盖已确认由该批独占的项、批次与调用记录；清理后以相同范围和键复查。普通历史/费用账本不按时间窗、profile 或词头删除。

如维护仍启用的旧命题队列，切换或回退 worker 前先处理在途及待重试任务，检查点兼容见[版本和恢复](../docs/integration.md#版本和恢复)。

单选练习补齐依赖 [0014_recognition](../migrations/versions/0014_recognition.py)。停旧版 API 和 worker 后升级，两者须同时使用新版本。每个义项的生成、判义、代入检查分别登记请求指纹与计费回执，外部调用状态不明时保留登记。回退前停止接收批次，核实在途请求并备份登记和用量。存在登记时迁移拒绝降级。应优先修复服务并保留登记，避免重复计费。
