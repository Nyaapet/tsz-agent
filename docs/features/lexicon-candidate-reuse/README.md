# 智能词库候选入库与复用

编辑可在支持的生成板块查看与当前输入匹配的候选和生成时间，核对后显式回填并保存。Rust 负责编辑权限、草稿版本检查和正式发布。

## 可复用的执行计划

请求的板块必须与 Agent 的实际执行计划一致。兼容模式支持单独生成 `forms` 或 `grammar`。协商扩展后，另支持单独生成 `senses`、`groups`、`definitions`、`equivalents`、`relations`、`examples`、`translations`，以及按顺序生成 `[senses, dialect]`。如果计划需要先补齐其他依赖，或请求「全部生成」，沿用按板块执行的原路径。已有 run 继续按原快照重放。

| Agent 请求头 | 查找范围 |
| --- | --- |
| 无候选扩展头 | 同一编辑者的词形或语法候选 |
| `x-tsz-next-section-candidates: v1` | 同一编辑者，可查扩展板块 |
| `x-tsz-next-shared-candidates: v1` | 词条、板块和输入指纹一致时可跨编辑者复用，未命中时尝试当前编辑者的原有候选 |

指纹包括实际生成输入、Rust 提供的内部发布参考、模型和板块规则、词典来源配置与资料快照。共享模式还纳入 `snapshot_id`，以区分作用于不同节点或范围的面板。候选按原生成者保留，跨编辑者查询取匹配的最新来源 run。命中时保留候选的生成时间及 `source_run_id`，结果使用本次请求的 run ID、草稿版本和快照。

生成完成且有通过校验的候选时，在执行完成事务中写入记录。同一键更新以来源 run 的创建顺序和 ID 为准。空结果、失败、已断连或超出执行期限的请求不更新复用记录。来源 run 保留原执行结果与回执。更新共享提示词、候选校验或词典提取时更新 `RULES_VERSION`。[候选指纹](../../../src/tsz_agent/supervisor/candidates.py)

## 对接协议

| 调用 | 行为 |
| --- | --- |
| Admin → Rust `POST /api/v1/admin/lexicon-next/entries/{id}/generation/candidates` | 使用当前面板生成输入，返回 `{candidate: null}` 或含 `source_run_id`、`generated_at` 和 `result` 的候选。只读已有记录。 |
| Admin → Rust `POST /api/v1/admin/lexicon-next/entries/{id}/generation` | 普通生成优先查候选。显式 `force_refresh: true` 使用新 run 执行生成，同一 run 续跑保留该选项。 |
| Rust → Agent `POST /v2/lexicon/{candidates,advance,refresh}` | 共用 `scope` 和 `materials` 请求结构与 Bearer 服务身份。Rust 从认证主体填充编辑者，在请求前和响应后核对当前编辑权限及草稿版本，并验证返回绑定。 |

Admin 通过 `x-tsz-next-generation-candidates: v1` 协商候选能力，通过 `x-tsz-next-section-candidates: v1` 协商扩展板块。当前 Rust 在符合条件时向 Agent 发送板块及共享两个头。旧客户端沿用兼容路径。Agent 的候选路由返回 404/405 时 Rust 返回未命中，刷新路由返回 404/405 时转发到原生成接口。其他上游错误按失败处理。

## 词典资料复用

显式重新生成会调用模型，优先读取 Agent 独立库中的词典资料。首次生成或只有部分来源时，仅查询缺失来源。已取得的短摘录、已确认无匹配可复用。不可用、未配置或缺少可验证来源的状态只留在该次结果中。资料先于模型调用保存，模型失败后仍可复用。同一词面和采集配置的并发缺失查询串行判定。

共享资料表保存允许复用的外部参考摘录、定位地址和采集时间。内部发布参考仍由 Rust 按权限读取。候选绑定生成时的资料快照，新增有效来源后需生成匹配新资料的候选。旧记录可按当前模式回退至兼容候选，无需历史回填。变更词典提取或访问策略时更新资料版本，需淘汰旧候选时再更新候选规则版本。面板的指定词典重查使用独立的 `POST /v2/lexicon/dictionary-reference`，直接取该来源。

## 迁移与验证

`0009_lexicon_candidates` 创建候选表，`0010_lexicon_materials` 创建词典资料表，`0011_shared_lexicon_candidates` 增加跨编辑者查找索引。启动新版 API 和 worker 前，在独立库显式执行迁移至 head。配套更新按 Agent、Rust、Admin 的依赖顺序推进，并核对旧客户端的兼容响应。[发布与回退](../../../deploy/README.md)

`0011` 的 downgrade 只删除索引。降到 `0009` 删除共享词典资料表，降到 `0008_supervisor` 还会删除候选表，原始执行和回执仍保留。回退前先停止 API 和 worker，核实目标版本的 schema 需求和数据影响。

在独占 `tsz_agent_test` 定向运行 [`tests/test_supervisor.py`](../../../tests/test_supervisor.py)，覆盖能力协商、跨编辑者复用、重新绑定、范围差异、强制刷新、乱序和词典资料失效。受控词典 HTTP 与模型响应验证隔离及调用次数。需要验证管理端时，使用指定版本检查重开、显式回填、保存及重新读取结果，实际词典和模型授权单独核实。
