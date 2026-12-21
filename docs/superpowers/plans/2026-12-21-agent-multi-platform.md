# tsz-agent ARM64 Multi-platform Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 为 `tsz-agent` 提供不改变现有 amd64 发布契约的 multi-platform 镜像构建入口，并用 ARM64 sbx 完整验证 Agent、Web 和生产 Compose 链路。

**Architecture:** 保持现有 Dockerfile 和 tshb-test amd64 工作流不变，新增明确区分 `push`、`oci` 和单平台 `load` 的 Buildx 脚本。通过 ARM64 `load` 镜像导入 sbx，复用现有 smoke probe 和生产 Compose 配置，使用专属 PostgreSQL、Redis、Web 测试容器和端口进行端到端验收。

**Tech Stack:** Docker Buildx、Docker Compose、Docker Sandboxes、Python 3.13、uv、FastAPI、PostgreSQL 18、Redis 7。

**Spec:** `docs/features/agent-multi-platform/README.md`

## Global Constraints

- 现有 `.github/workflows/deploy-tshb-test.yml` 继续构建和归档 `linux/amd64` 镜像。
- 不删除或迁移现有 Docker Desktop 容器、镜像、Volume、沙箱或用户文件。
- 不使用真实模型、账号登录或付费外部服务。
- sbx 测试资源使用唯一批次前缀并在结束后清理。
- multi-platform manifest 由 Buildx 生成，单平台 `load` 只用于本地 ARM64 验证。

## Review Focus

- ARM64 依赖没有可用 wheel 时，构建必须失败并报告，不回退到模拟层。
- multi-platform manifest 缺少任一目标平台时，构建验证必须失败。
- `load` 模式不能误把 multi-platform 输出导入本地 Engine。
- 生产 Compose 必须继续使用只读根文件系统、tmpfs、cap drop 和 512 MiB 限制。
- sbx 验收失败或中断时必须清理测试容器、网络、Volume、端口、沙箱和临时目录。

### Task 1: Multi-platform 构建入口

**Files:**
- Create: `deploy/build-multiplatform.sh`
- Create: `tests/test_multiplatform_build.py`
- Modify: `README.md`

**Interfaces:**
- Script invocation: `deploy/build-multiplatform.sh MODE IMAGE [CONTEXT]`
- `MODE=push` builds and pushes `linux/amd64,linux/arm64`.
- `MODE=oci` writes `MULTIPLATFORM_OUTPUT` as an OCI archive.
- `MODE=load` requires `MULTIPLATFORM_PLATFORMS` to contain one platform and loads it locally.

- [x] **Step 1: Add shell argument and platform validation tests**

Assert unsupported modes, missing image names, invalid platform lists, and `load` with multiple platforms return non-zero without invoking Docker.

- [x] **Step 2: Implement `deploy/build-multiplatform.sh`**

Validate mode, image reference, platform list, output path, and builder. Run Buildx with `--provenance=false`, revision labels when supplied, and mode-specific output. Refuse multi-platform `load`.

- [x] **Step 3: Add usage documentation**

Document registry push, OCI archive inspection, ARM64 local load, and the unchanged amd64 deployment workflow.

- [x] **Step 4: Run script unit tests**

Run `uv run pytest -q tests/test_multiplatform_build.py` and expect all tests to pass.

### Task 2: Build and inspect target images

**Files:**
- No source files beyond Task 1.

- [x] **Step 1: Build ARM64 image with `load` mode**

Build the current commit image for `linux/arm64` and verify `docker image inspect` reports `linux/arm64`.

- [x] **Step 2: Build both platforms into an OCI archive**

Run `MODE=oci` with `linux/amd64,linux/arm64`, inspect the OCI index, and assert both platforms are present.

- [x] **Step 3: Run existing Agent smoke verification on ARM64**

Use `deploy/smoke-image.sh` against the ARM64 image and a dedicated sbx Docker Context. Verify migrations, API readiness, and worker stability.

### Task 3: sbx Agent and production Compose acceptance

**Files:**
- No source files beyond Task 1.

- [x] **Step 1: Create isolated sbx resources**

Create a unique shell sandbox with explicit CPU and memory, import ARM64 Agent, PostgreSQL, Redis and Web images, and configure an isolated Compose project.

- [x] **Step 2: Run production Compose**

Start `deploy/compose.yaml` with a dedicated `.env`, verify API and worker use the ARM64 image, `/readyz` passes, resource limits and security options are effective, and stop/start preserves the database.

- [x] **Step 3: Verify Web service**

Start the ARM64 Web image or current standalone Web artifact, publish its sandbox port to loopback, and verify an HTTP response from the Mac.

- [x] **Step 4: Verify file sharing and Buildx**

Confirm host-to-container and container-to-host file writes, then build and run an ARM64 test image through the sbx Docker Context.

- [x] **Step 5: Capture performance and memory evidence**

Record Compose startup, API readiness, PostgreSQL and Redis throughput, `docker stats`, host `top`, and `sbx exec <name> free -m`. Keep host and guest readings separate.

- [x] **Step 6: Clean up and independently verify**

Remove only resources created by the test batch, stop the test sandbox and daemon, remove the temporary Docker Context, verify no test containers, volumes, networks, ports or files remain, and verify existing Docker Desktop resources are unchanged.
