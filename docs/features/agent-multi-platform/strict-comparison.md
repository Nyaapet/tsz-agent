# ARM64 Docker Desktop 与 sbx 严格对照结果

## 测试条件

- 日期：2026-12-21
- 两边均使用 Apple silicon ARM64 镜像
- sbx runtime：4 CPU、4 GiB
- Docker Desktop 测试容器使用相同 CPU 和内存限制
- 使用相同的 PostgreSQL 18、Redis 7、Rust、Agent 和 Web 镜像
- Rust 与 Agent 使用独立测试数据库和测试服务凭据
- 未调用真实模型、账号或付费外部服务

## 结果

| 项目 | Docker Desktop | sbx | 状态 |
| --- | --- | --- | --- |
| Web ARM64 冷构建 | 55.11 秒 | registry DNS `ENOTFOUND`，未完成 | sbx 失败 |
| Rust `/readyz` | HTTP 200 | HTTP 200 | 通过 |
| Agent `/healthz` | HTTP 200 | HTTP 200 | 通过 |
| Rust → Agent capability | HTTP 200，`available=true` | HTTP 200，`available=true` | 通过 |
| Web HTTP | HTTP 200 | 容器内 HTTP 200 | 通过 |
| PostgreSQL `pgbench` | 平均约 4,010 TPS | 平均约 5,859 TPS | sbx 快约 46% |
| Redis SET/GET | 约 68k/84k requests/s | 约 200k/200k requests/s | sbx 更快，需结合网络与缓存状态判断 |
| 90 秒持续健康检查 | 0 次失败 | 0 次失败 | detached 模式通过 |
| 宿主侧虚拟化进程 | Docker Desktop VM 约 8.2 GiB RSS | `docker-docklet` 约 2.27 GiB RSS | sbx 读数较低 |
| sbx guest 内存 | 不适用 | `free -m` 约 922 MiB / 4 GiB | 单独记录 |

## 已确认的 sbx 限制

### 网络和镜像构建

sbx 使用相同 Web 构建上下文和 `--no-cache --pull=false` 时，无法解析 `registry.npmmirror.com`，构建因 `ENOTFOUND` 停止。当前网络策略不能保证 Web 冷构建所需的 npm registry 访问。

### 端口转发

生产 Compose 将 API 绑定到沙箱内的 `127.0.0.1`。使用 `sbx port publish` 后，Mac 访问该 API 端口出现 connection reset。容器内部请求正常，Web 和 Agent 端口在改用容器内检查时可用。迁移前需要单独设计沙箱端口绑定，不能直接沿用当前 loopback 绑定假设。

### 沙箱生命周期

使用普通 `sbx create` 后，无活动会话约 30 秒会自动停止 runtime，随之停止 PostgreSQL、Redis 和 Rust。使用 `sbx run --detach --name <sandbox>` 后，90 秒持续检查保持稳定。服务型开发必须显式采用 detached 生命周期。

### 热更新

本轮没有形成可采信的 HMR 对照结果。临时开发环境缺少部分 workspace 可选依赖，包括 `zustand` 和 `lightningcss`，而 sbx 同时受 registry DNS 失败影响。不能把当前结果写成热更新通过。

## 决策

sbx 的 ARM64 运行性能和 detached 模式下的短时稳定性达到可用水平，但网络、端口和开发热更新仍有实际阻塞。当前保留 Docker Desktop 作为日常开发和主力 Compose 环境，不继续迁移。

本次仍交付 ARM64/multi-platform 构建脚本，供后续镜像发布或独立沙箱实验使用。现有 `tshb-test` amd64 发布流程未改变。

## 清理

严格对照的 Compose 项目、容器、网络、测试 Volume、sbx 沙箱、Context、临时目录和测试凭据已清理。Docker Desktop 原有业务容器和 108 个 Volume 保持不变。
