# ACR 推送测速

本目录是独立 GitHub 沙箱仓库的模板。在 `tsz-agent` 中不注册工作流，不使用业务镜像、部署配置或测试服，也不需要改动现有发布工作流。

## 接入

仅在获得真实试验授权后操作：

1. 将 `.github/workflows/acr-push.yml` 和 `benchmark.sh` 按原相对路径复制到**没有部署联动的独立 GitHub 仓库**。工作流需位于该仓库默认分支。标准 GitHub 托管 runner 对公开仓库免费；使用私有沙箱时先确认可用额度。
2. 使用 ACR 个人版的**独立私有测试仓库**。配置沙箱仓库变量 `ACR_BENCHMARK_REPOSITORY` 为控制台给出的公网镜像仓库名（主机名/命名空间/仓库，不带协议、标签或 digest）。不要填写正式镜像仓库。
3. 在沙箱 GitHub Environment `acr-benchmark` 中设置 `ACR_BENCHMARK_USERNAME` 和 `ACR_BENCHMARK_PASSWORD`。使用专用 RAM 用户的 Registry 凭据，只授予该测试仓库所需的登录与推送权限，不使用主账号凭据。沙箱不配置 SSH 或部署相关的 Secrets。
4. 从默认分支手动运行 `Benchmark ACR push`。没有推送、PR、定时或部署触发器。建议在不同时段各运行一次，共三轮。

## 怎么看结果

每轮在同一个标准托管 runner 上构建两份 `linux/amd64` 合成镜像，依赖层约 90 MiB、应用层约 1 MiB，均为随机二进制数据。两份镜像仅应用层不同，且分别用 `bench-<run-id>-<attempt>-cold` 和 `bench-<run-id>-<attempt>-warm` 标签推送。脚本先核对本地层身份，再测登录和两次 `docker push`；不计构建时间，不拉取镜像，不连接测试服。

在 Actions 的运行摘要中比较耗时、Docker 报告的已有层数和推送回执的 manifest digest。冷推失败时不测热推；热推成功但没有层复用时，不能把耗时当作增量发布结果。初步可按三轮都成功、冷推 5 分钟内、热推 1 分钟内判断，不视为 SLA。同一 runner 的结果不能证明新 runner 也能复用压缩层，接入前应分别验证跨 runner 推送和测试服内网拉取。

测速会在 ACR 留下每轮两个测试标签。由维护者按测试仓库的保留策略清理；这个工作流不执行远端删除。
