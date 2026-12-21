# tsz-agent ARM64 与 multi-platform 镜像

## 目标

为 `tsz-agent` 增加可复用的 `linux/amd64,linux/arm64` 镜像构建入口，让 Apple silicon 上的 Docker Sandboxes 使用 ARM64 变体，同时保持 `tshb-test` 当前 amd64 归档发布流程不变。

## 范围

- 保持现有 `Dockerfile`、`deploy/smoke-image.sh` 和 tshb-test amd64 发布契约。
- 新增 Buildx multi-platform 构建入口，并验证镜像清单包含 amd64 与 arm64。
- 使用 ARM64 变体验证 Agent API、worker、独立 PostgreSQL、Redis、Compose、Buildx 和文件共享。
- 严格 Docker Desktop/sbx 对照结果见 [strict-comparison.md](strict-comparison.md)。
- 现阶段保留 Docker Desktop，不继续迁移。

## 非目标

- 本次不修改生产服务器架构或切换 `tshb-test` 部署到 multi-platform manifest。
- 本次不删除或迁移现有 Docker Desktop 容器、镜像、Volume 或用户文件。
- 本次不启用真实模型调用、账号登录或外部付费服务。

## 设计

新增脚本接受镜像引用和构建输出模式。`push` 模式使用 Buildx 构建 `linux/amd64,linux/arm64` 并推送 manifest。`oci` 模式把同一 multi-platform 结果写入 OCI 归档，用于无 registry 凭据时检查清单。`load` 模式只允许单一平台，供 sbx 的 ARM64 Engine 导入和运行测试。

Dockerfile 保持架构中立。依赖安装由 uv lockfile 决定，构建过程在目标平台执行。镜像标签和 revision label 沿用现有约定。当前部署工作流继续构建并归档 amd64 镜像，不受新入口影响。

## 验收

- ARM64 buildx image 能在 sbx Engine 中启动 API 和 worker。
- Agent 独立数据库迁移、`/readyz`、worker 稳定性和 Compose 启停通过。
- Web 容器能启动并由 Mac 访问 HTTP。
- Buildx 能在 sbx 内构建并运行 ARM64 测试镜像。
- 生产 Compose 的资源限制、只读根文件系统、tmpfs、端口和共享认证卷配置实际生效。
- 清理所有本次创建的容器、网络、Volume、沙箱和临时文件，保留镜像构建缓存并在交付中注明。

## 状态

- 设计：完成
- 实现：完成
- sbx 验收：功能链路完成，迁移停止
