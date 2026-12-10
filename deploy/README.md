# Agent 测试服自动发布

配置 CD 后，[Deploy Agent to tshb-test](../.github/workflows/deploy-tshb-test.yml) 由本仓 main 的推送 CI 成功触发。工作流核对实际 main、同一提交的最新 CI run 和成功 attempt，再为该提交构建 Linux amd64 镜像，在隔离 PostgreSQL 上显式迁移并检查 API 和 worker。两种交付方式都使用这份已验收的镜像。交付完成后再次核对 CI，宿主机在发布锁内校验提交标签，验收时核对两个容器实际使用的镜像。

- `archive`（默认）使用短时下载地址从 GitHub 制品存储下载镜像。宿主机校验制品与镜像压缩包的摘要，GitHub 凭据留在 Actions。
- `registry` 将同一镜像从 GitHub runner 推送到私有 OCI 仓库。推送标签包含提交 SHA、发布 run ID 和 attempt，重跑不会覆盖原标签。宿主机用推送返回的 manifest digest 拉取镜像。基础镜像、Python 依赖和应用代码各有独立镜像层。GitHub Actions 构建缓存和 runner 的 containerd 镜像存储用于复用不变的镜像层，实际传输量以接入验证为准。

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

## 切换到私有 OCI 仓库

先确认测试服的云厂商、地域和 VPC。在同云同地域选用私有 OCI 仓库。确认 GitHub runner 能通过 HTTPS 推送，测试服能通过同地域入口拉取。如果仓库给公网和 VPC 提供不同域名，两个入口应指向同一仓库并返回同一 manifest digest。

| 类型 | 名称 | 值 |
| --- | --- | --- |
| 可选仓库变量 | TSZ_AGENT_TSHB_TEST_IMAGE_TRANSPORT | `archive`（默认）或 `registry` |
| 仓库变量 | TSZ_AGENT_TSHB_TEST_REGISTRY_PUSH_REPOSITORY | GitHub runner 使用的完整镜像仓库名，格式为 `主机名/命名空间/仓库`，不含协议、标签或 digest |
| 可选仓库变量 | TSZ_AGENT_TSHB_TEST_REGISTRY_PULL_REPOSITORY | 测试服使用的同一镜像仓库名，默认使用推送仓库名 |
| tshb-test 环境 Secrets | TSHB_TEST_REGISTRY_USERNAME、TSHB_TEST_REGISTRY_PASSWORD | 仅用于该仓库的推送账号和令牌 |

在测试服为部署 SSH 用户配置对应拉取入口的只读 Docker 凭据或 credential helper，确保非交互 SSH 会话能使用。推送凭据留在 GitHub runner 的临时 Docker 配置中。保留仍需部署或恢复的镜像版本，避免仓库清理任务提前删除关联的 manifest。

启用 `registry` 后，用一次授权发布验证冷拉取，再用依赖锁文件未变的发布核对基础层和依赖层命中。分别记录 GitHub runner 推送、测试服拉取和容器验收耗时。只有实测 GitHub runner 推送不稳定时，再评估同 VPC 的专用发布 runner。该 runner 只处理仓库来源校验通过的 main 推送 CI，不承接 PR 作业。

### 归档回退

需要恢复归档交付时，将 `TSZ_AGENT_TSHB_TEST_IMAGE_TRANSPORT` 改回 `archive`，再由本仓当前 main 的推送 CI 成功触发一次新发布。两种方式共用宿主机的事务和恢复逻辑。如果旧发布曾中断，先核对发布状态和容器。归档的下载耗时仍取决于测试服到 GitHub 制品存储的链路。必要时可临时调高工作流的 45 分钟时限，为完整下载留出时间。

## 迁移与恢复

- 发布前核对独立数据库名称和当前 Alembic revision。需要升级 schema 时，[发布脚本](publish.sh) 先停止 API 和 worker，再由一次性容器显式执行 Alembic 升级。新版 API 和 worker 启动后检查该版本要求的 revision，当前 head 为 `0011_shared_lexicon_candidates`。[就绪检查](../src/tsz_agent/storage.py)
- 同一宿主机同时只允许一个发布事务。部署前再次确认候选和 CI 版本，旧候选退出。
- 验收要求受保护的 `/readyz` 返回 `ready`，API 和 worker 运行在同一候选镜像且没有发生重启。该门校验启动和数据库就绪，实际模型和 Rust 业务调用按改动范围另行验收。
- 数据库 revision 未变化时，候选启动失败可恢复已识别的旧镜像。若升级失败或新 schema 下服务启动失败，保留结果供恢复，CD 不自动降级数据库。
- 服务器的 .agent-cd/state 记录最后一次事务的提交、候选镜像引用与本地镜像 ID、CI run/attempt、迁移前后版本和状态。归档方式还记录镜像压缩包的 SHA-256。accepted 表示验收通过。rolled_back 表示原镜像已恢复且本次发布失败。migration_failed、needs_recovery 和 stop_failed 需要先核对服务器状态。SSH 断开时按这份记录核实实际结果后再重跑。
- 手工管理部署时，以事务记录和 docker compose ps 的实际镜像为准。CD 在命令中指定本次镜像，.env 中原有的镜像设置仍由维护者管理。

### 手工回退前核对

`0002` 调用账本、`0003` 缓存与耗时观测、`0004` 价格快照及金额、`0007` 助手账本、`0008_supervisor` 智能词库执行各有数据保护，存在相应记录时会拒绝降级。保留业务回执、账本和历史结果。`0005` 和 `0006` 还会分别拦截仍在排队或运行的 OpenCode 任务与仍在运行的模型探测。候选表和词典资料的丢失范围见[候选迁移说明](../docs/features/lexicon-candidate-reuse/README.md#迁移与验证)。[迁移代码](../migrations/versions)

如维护仍启用的旧命题队列，切换或回退 worker 前先处理在途及待重试任务，检查点兼容见[版本和恢复](../docs/integration.md#版本和恢复)。
