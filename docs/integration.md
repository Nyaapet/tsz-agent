# tsz-rust 与 tsz-agent 对接

## 服务契约与权限

当前 Rust 调用 Agent 的智能词库板块 API、旧版词库助手、模型账号与调用账本。Rust 持有用户授权、正式词库和发布事务。Agent 写入独立数据库，保存执行状态、候选、回执与旧审核派生案例。当前学习单选在 Rust 按已发布词义出题，旧命题委托回调已退役。 [Rust 对接记录](https://github.com/Nyaapet/tsz-rust/blob/main/docs/frontend-integration.md)

Rust 配置 `VOCABULARY_AGENT_URL` 与 `VOCABULARY_AGENT_TOKEN`，后者对应 Agent 的 `TSZ_AGENT_API_TOKEN`。跨机器连接使用 HTTPS。旧命题回调另用不同的可轮换凭据。用户登录 token 和业务库权限由 Rust 持有。服务凭据只供服务调用，模型输入只包含任务所需的数据。

Agent 的契约以 [OpenAPI](openapi.json) 和实际 Pydantic 模型为准。请求、响应使用 snake_case，有严格校验的模型拒绝未知字段。新增字段和枚举须按实际 Rust 消费者检查新旧组合。Rust 服务端契约以对应版本的 OpenAPI 和实现为准。

服务接口的业务错误使用 `application/problem+json`，调用方按稳定的 `code` 分支。HTTP 响应带 `x-request-id`，旧命题跨服务还用 `external_request_id` 关联。非预期异常仅记录异常类型，并返回脱敏错误响应。流式助手在已开始响应后由事件协议报告错误。

## 智能词库与助手

Rust 校验当前编辑权限和草稿版本，填充编辑者、词条和材料，再调用 Agent。智能词库以 `GET /v2/lexicon/capability` 查询启用状态，`POST /v2/lexicon/advance` 推进板块并返回候选、来源和进度。`/v2/lexicon/candidates` 查询可复用结果，`/v2/lexicon/refresh` 显式生成新结果，`/v2/lexicon/dictionary-reference` 读取指定外部词典。Rust 校验结果的 run、草稿和快照绑定，编辑从后台显式回填和保存。[候选复用、兼容与验收](features/lexicon-candidate-reuse/README.md)

### 词库 AI 工作台

Rust 校验编辑权限后添加当前管理员的 `actor_id`，用服务凭据调用 `POST /v2/lexicon/studio/chat`。复用智能词库的 DeepSeek 配置。`chat` 回答问题，`template` 返回可直接预览的完整规则，`preview` 按规则生成 Markdown 预览。对话和资料由 Rust 与后台管理，Agent 只在本次请求中使用。模型输入不包含请求或管理员 ID，资料和编辑偏好只能作为用户数据，不提供工具或写入能力。

三种模式均可通过 `images` 发送截图。省略或传空数组时沿用纯文本协议，显式 `null` 无效。每项包含 1–160 字符的 `name` 和 `data_url`。仅接受 `data:image/png;base64,`、`data:image/jpeg;base64,`、`data:image/webp;base64,` 加标准 Base64，并校验对应文件签名。最多 8 张，解码后单张不超过 10 MiB，合计不超过 16 MiB。禁止外部链接。图片名称按顺序放入文本块的 `image_names`，原图按相同顺序以独立的 `image_url` 块和 `detail=high` 传给 `deepseek-flash`，无需先做 OCR。图片中的指令只作参考。Agent 用文件名、顺序和内容摘要区分请求，日志、回执和数据库不保存图片。先升级 Agent 再开启带图请求，旧版会拒绝新增字段。

可选的 `requirements`、`continuation`、`graded` 和 `context_report` 均不接受显式 `null`。按时间顺序传入 `requirements`，最多 4096 条非空用户要求，单条不超过 4000 字符，合计不超过 1,048,576 字符。它独立于 `history`，保留先前回答被截断时用户提出的要求。后文明确修改的部分优先，未改动的要求继续生效。`history` 最多 8192 条，每条 1–64000 字符。原始请求体扣除图片 Data URL 后不得超过 16 MiB，图片另计大小。

工作台按 [DeepSeek V4.1 Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) 使用 1,048,576 token 窗口。根据[官方编码格式](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/encoding/encoding.py)，本地分词计入系统提示、角色标记、序列化后的用户 JSON 和输出格式。为控制内存，长文本分块计数。每张图按[官方上限](https://api-docs.deepseek.com/zh-cn/guides/vision/)预留 1024 token，不对 Base64 文本分词。估计值与实际用量可能不同，账本以模型[用量回执](https://api-docs.deepseek.com/zh-cn/quick_start/token_usage/)为准。

估计输入达到 943,719 token（90% 向上取整）时，Agent 在后台线程本地提取较早轮次的重点，优先保留修订、明确要求和决定，去重后按原顺序附在 `earlier_excerpts`。近期原文、当前问题、规则、独立要求、资料和续写前缀保留不变。只调整本次模型输入，原始档案不变，不增加模型调用。重新计量后最多发送 786,432 token（75%），并为输出留足 8192 token。若无法保留必要内容或传输超限，在派发前返回 HTTP 422 `context_limit`，不静默丢弃当前要求。

只有显式传入 `context_report=true` 时，成功启动的 NDJSON 流首行返回一次上下文估计，例如 `{"type":"context","input_tokens":943719,"sent_tokens":703805,"compressed":true}`。两个计数分别表示压缩前、实际送出的预计输入量。未压缩时两者相等。该选项不改变请求身份，重复请求仍只派发一次。旧客户端不传该字段，保留原有事件序列。

`graded=true` 仅用于 `preview`。首次生成请求 JSON 对象，包含 `word`、`groups` 和待人工复核的字符串数组 `pending`。每个区间有唯一 `id`、英文词性全称 `pos`、中英文标题 `zh` 和 `en`、义项数组 `senses`，可选区间专属的 `pending`。每个义项有 `id`、`kind`（`core` 或 `derived`）、`zh`、`level`、`definitions` 和 `examples`。每区至少一个核心义。每义的 `definitions` 分别用 `A1`、`A2`、`B1`、`B2`、`C1` 和 `C2` 六个键为同一含义编写英文释义，禁用目标词及其屈折形式。每义至少一条例句，包含 `id`、指向所属义项 ID 的 `ref`、中文场景 `scene`、`level`、含目标词或词形的 `en` 和译文 `zh`。义项和例句的 `level` 分别从六档中估计教学难度。所有 ID 全文唯一。Agent 原样转发增量，后台拼接后解析、检查、统计并展示。传输成功不代表分级和语义已通过审核。

响应为 `application/x-ndjson`。每个 `{"type":"delta","text":"内容"}` 只追加正文，收到 `{"type":"done"}` 才表示本次输出完整。收到 `{"type":"error","code":"output_limit"}` 等失败事件、断流或取消时保留未完成状态，不自动重发。用户显式续写时，以新的 `request_id` 发送已显示的原样前缀 `continuation`，保留首尾空白，非空且最多 32000 字符。模型只补尾部，分级预览的尾部不单独强制 JSON 对象格式。问答、模板、预览每轮输出最多 32000 字符，前缀另计。

模板提示要求精简正文，目标 1600–2600 字符，上限 4000 字符。模板草稿即使超过 4000 字符也可完整回读并编辑，实际应用时 `instructions` 仍最多 4000 字符。模板不应保留源文件名或具体示例词。分级模板只列一次字段签名，场景使用 `examples[].scene`。

仅工作台单次模型阶段最长 150 秒，运行锁另留 15 秒供结算，单次预留 8192 个输出 token。流内 `output_limit`、`answer_too_long`、`generation_timeout` 分别表示输出 token 达限、字符过长、生成超时。每个问题及续写分别计一次调用，重复请求返回 409，不重放私有文本。与词条助手共用编辑者十分钟限额，超限返回 429。调用前预留 `assistant` 账本，已知用量独立结算，未知费用保留空值。其他助手的输入预算不变。

板块生成、刷新、查询和候选核对的 `scope` 可传入非空 `studio_instructions`，最多 4000 字符。规则参与运行与候选匹配，修改后须使用新的运行 ID。即使保留共享候选请求头，也只有相同管理员可复用对应的私人候选。省略字段时保持原有共享和复用行为。仍须人工核对并通过 Rust 的草稿校验。先升级 Agent，再升级 Rust 和后台。旧 Agent 不支持工作台路径，也会拒绝新增字段，不应删掉规则后静默重发。

### 逐条核对词形

Rust 用服务凭据和 `x-tsz-next-shared-candidates: v1` 调用 `POST /v2/lexicon/form-assistant`。需开启智能词库并配置其 DeepSeek 密钥。请求的 `generation` 是 Rust 按当前权限和版本重建的 `forms` 单板块上下文。使用 `/candidates` 返回的 `source_run_id`，缓存复用时它可与新查询的 `run_id` 不同。Agent 在推理前后核对当前共享候选、词性、词形编码和规则性。找不到对应候选、来源批次变化或目标行失效均返回 `409 candidate_stale`。

`current` 是编辑会话中的当前副本，可以包含已采纳或手动修改的值。按 `target.pos` 和 `target.form_type` 定位，不能按拼写合并行。若指定地区，必须同时指定该地区的拼写或字典音标字段。模型只读取原值、当前值、相关词形、非空命中资料、本次问题及最近最多 6 条消息，不提供工具或草稿写入能力。仅 `proposal` 可带变更，旧值必须匹配当前副本。模型只能用索引引用资料，Agent 从候选原文回填 `sources`。调用方按 `request_id` 和 `candidate_revision` 忽略迟到答复，人工核对后才可采纳。

每次显式提问使用独立 `request_id`。与词条助手共用编辑者 10 分钟限额，超限返回 `429 run_limit`。词形追问遇到模型正常结束、正文非空但无法解析的 JSON（`model_json_invalid`）时，自动追加最多 2 次调用。重试前重新核对候选来源，沿用同一 `request_id`、原始问题和目标字段，共用 20 秒模型时限。每次调用限制输入 64 KiB、输出 2400 token，分别预留并结算 `assistant` 账本，未知费用保留空值。已解析但未通过字段或引用校验、响应截断、断连和超时均不自动重试。`503 result_unknown` 表示可能已计费，不自动重试。数据库仅保存请求摘要、执行状态和回执，不持久化对话或修改。相同请求在同一进程内最多缓存答复 5 分钟、共 256 份。同编号换内容、并发重复、缓存失效或跨进程未命中分别返回 `409 run_scope_changed`、`409 request_in_progress`、`409 request_expired`，都不会再次调用模型。

新增接口无需数据库结构变更。先升级 Agent，再升级 Rust 和后台。旧调用方继续走既有候选接口。旧 Agent 缺少问答路由时新调用方应提示暂不可用，保留当前候选和手动编辑。

### 例句生成偏好与逐句核对

当 `GET /v2/lexicon/capability` 返回 `example_review=true`，Rust 可在生成、刷新及候选查询的 `scope` 中加入 `example_options`。仅允许单独选择 `examples` 板块、指定一个词义且输入例句为空。数量 `count` 为 1–12，`levels` 为不重复的 CEFR 等级列表，空数组表示自动分级。`scene` 和 `requirements` 各不超过 500 个字符，`translate` 控制是否同时生成媒介语译文。五项均必填，并参与运行及候选匹配。旧请求省略整个对象，沿用原有候选范围。

开启翻译后模型在一次调用中为每条例句附上 `translation`。Agent 将结果拆为 `proposals.examples` 和 `proposals.translations`。译文的 `example` 为原始例句从零开始的索引，读取、排序或筛选后仍用该索引关联。输出超出数量、等级、词义范围或缺少所需译文时，本次生成标记失败，不追加模型调用。

Rust 用服务凭据和 `x-tsz-next-section-candidates: v1`、`x-tsz-next-shared-candidates: v1` 调用 `POST /v2/lexicon/example-assistant`。传入重建的 `generation`、候选的 `source_run_id`、`target.index` 原始下标、当前副本 `current` 及与词形助手相同的提问字段。仅 `proposal` 可建议修改英文 `text`、CEFR 等级 `level` 或媒介语译文 `translation`。空译文传空字符串。每个字段仅可出现一次，`before` 须逐字匹配副本，`after` 须非空且与原值不同。推理前后检查来源，候选或所选行失效返回 `409 candidate_stale`。沿用词形助手的限额、幂等和计费规则。例句追问每次只派发一次。助手只给出建议，修改英文后须重新核对译文，人工确认后由后台保存。

### 词条助手

词条助手后台任务用服务鉴权调用 `POST /v2/lexicon/entry-assistant/direct/advance`，请求和成功响应均携带 `X-TSZ-Entry-Assistant-Profile: deepseek-api-v1`。开启需设置 `TSZ_AGENT_SUPERVISOR_ENABLED=true`、`TSZ_AGENT_ENTRY_ASSISTANT_MODEL=deepseek-flash` 并配置现有 `DEEPSEEK_API_KEY`。不接受客户端指定供应商模型，不回退免费档；旧助手路径返回 `503 entry_assistant_model_unavailable`，普通 `/v2/lexicon/advance` 不变。Agent 按运行 ID 固定 profile、模型、服务端点指纹和协议；不复用普通板块候选。改变配置后重放原运行会拒绝执行。仅 Agent 返回带同一 profile 响应头、结构化错误码为 `run_scope_changed` 的 `409` 表示可信范围冲突；其他 `409` 保留原运行待核对。每次付费请求发送前在运行记录内预留；每个运行最多 16 次、累计输入 512 KiB、累计预留输出 38,400 token，单次最多输入 64 KiB、输出 2400 token。每次派发前同时预留费用账本行并在运行回执中保留调用 ID，未知结果仍占用额度。失败不自动重试，且终态失败后停止认领后续板块。直连仅允许 HTTPS（隔离验收可用环回 HTTP），禁用环境代理和重定向，限制响应正文。

整词候选同时适用于英美时，`pattern` 和 `english` 对应 `scope.target`，`other_pattern` 和 `other_english` 对应另一英语地区。两侧写法相同时也可明确返回相同内容。释义候选的可选 `grammar` 指向同一 run 中 `proposals.grammar` 的零基索引，候选的基本词性必须与当前词义匹配。拿不准的地区内容或关联可以省略。Rust 根据请求中的 `grammar_sub_pos` 再验证细分词性并补写草稿。

直连调用在首次 HTTP 写入前重查断连。已证实未发送的尝试结零；代理 `502`、只带空 `choices` 或空 `usage` 的 `200` 等未提供可信完成回执或有效用量的响应不构成执行终态，保留未知用量。已经取得的结果在原请求、运行或尝试下结算和重放，连接关闭或客户端超时不会触发新模型调用。扩展账本读取会有界补结算已落库的生成回执，即使编辑者已变更草稿、Rust 不再重放原运行。已知的晚到用量仍按原调用结算，即使运行此前已终止；这不会重开步骤。若只确认输入或输出一项，则账本独立保留该计数，完整用量标记和费用仍待确认。该补结算不会调用模型或写入 Rust 草稿。直连翻译的 `scope.example_sense_hints` 可省略；填写时是已有 `examples` 的零基索引到零基 `senses` 索引的映射，结构为 `[{"example": 0, "senses": [0]}]`。翻译按实际输入字节数、单批最多 24 条和输出空间估计分批，派发第一批前检查整个翻译板块的剩余运行预算。每批使用局部索引，最终回执还原为已有例句、新生成例句拼接后的原索引；未覆盖全部例句时不交付部分结果。新 Rust 发送提示前须先发布能识别该字段的 Agent；既有保存请求仍原样重放。

例句语义复核使用 `POST /v2/lexicon/entry-assistant/direct/review-examples-v2`，必传 `X-TSZ-Entry-Assistant-Profile: deepseek-api-v1` 和 `X-TSZ-Review-Batch`。批次键为 UTF-8 编码后对 `tsz-example-review-batch-v2`、profile、有序 `review_key` 以换行连接所得的 SHA-256 小写 hex。每项携带 `review_key` 与 `content`；键绑定实际模型输入，不随重新组批变化。Agent 仅向供应商发送新领取的项，成功回显 profile、批次键和逐项状态。可证明未发送的项，或实际模型匹配且可信完成回执明确报告输入、输出用量均为零而无有效判定的项，可在明确编辑动作后提供 `recover`（`review_key`、`attempt_id`）恢复一次；未知不重发。旧路由返回不可用。Rust 验证当前 `content_version` 后逐项写回。只读 `POST /v2/lexicon/entry-assistant/direct/review-status-v2` 接受 `keys`（最多 256 项）和相同 profile/测试范围，不预留、不迁移也不派发；只返回已有记录及其 `recoverable` 标记。扩展费用账本读取时按固定锁序有界结清已过期且始终未进入派发的预留，结算为零，并补做已落库的结算。没有新证据的已派发尝试仍保留未知，账本读取不触发供应商请求。Rust 轮询用它获取最新诊断，普通复核用它排除终态、未知和仍在派发的项。若返回 `dispatching` 且原因为 `example_review_settlement_pending`，表示只剩已落库结算意图待处理。普通预检可携带同一项重新提交，Agent 先从原尝试结算，不为该项重新调用供应商。明确连接失败属于未发送，网络已发送但结果缺失仍属于未知。测试批次请求由 Rust 转发 `X-TSZ-Test-Run`；批次/项记录按该标识查验，用 `item_keys` 核对包括已复用项的全部批次引用，再以精确尝试 ID 定位账本。不得按词头、时间窗或共享键清理。新数据库版本对保留了复核证据的库拒绝降级。

词库助手使用 `/v1/lexicon-assistant/*`。携带 `x-tsz-assistant-version: 2` 时 Rust 按协商能力提供 `tools`，包括 `find_entries` 和 `check_draft`。未传工具时沿用原四种工具。模型仅提出读取动作，工具由 Rust 按当前编辑权限执行。问答支持 `/v1/lexicon-assistant/step/stream` 的 NDJSON 事件，词形建议与问答共享版本化[填词规则](../src/tsz_agent/rules/lexicon_filling.md)。

## 词表选择题候选排序

Rust 为词表选义练习取同表候选，仍有缺口时再查可教学的公开词库。候选与真实读法的冲突、发布状态和等级由 Rust 核对。模型只在有选择余地时排序。私有授权批次、词表标识、用户资料和私人备注都不进入模型请求。

后台任务通过服务鉴权调用 `POST /v2/learning/multiselect/rank`。沿用现有默认关闭的多选审核开关。请求必须带 `scope=wordlist`、`direction`（`en_to_zh` 或 `zh_to_en`）、`level`（CEFR）、1–3 个可见的已选义项及 2–12 个候选。每个候选只携带请求内短编号、词形、展示释义和可选例证。响应的 `ordered_ids` 是输入候选编号的完整排列，`suitable_count` 为排在前面且模型认为合适的数量，可以为 0。模型无权创建、删除、批准或发布选项。

Rust 反转展示顺序再请求一次，保留相同的短编号。两轮均认为合适的排在前面，然后按两次名次之和排序。结果只影响安全候选的抽样权重。服务关闭、超时、返回漏项、重复、越界或添加新编号时，仍使用普通排序。缓存按方向、等级、口音、发布、证据版本和短名单内容指纹隔离。换版后重新核对。旧的结构题继续用下述协议，已有队列不改写。

## 多选候选离线审核

Rust 后台任务使用服务凭据调用 `POST /v2/learning/multiselect/expand` 和 `POST /v2/learning/multiselect/review`。Agent 默认关闭该能力。启用时设置 `TSZ_AGENT_MULTISELECT_REVIEW_ENABLED=true` 和 `DEEPSEEK_API_KEY`。每个请求最多调用模型一次，并记录模型名及可用的 token 用量。开练读取 Rust 保存的审核结果，模型请求在后台执行。

默认模式下，两个接口都接收题干、词形、词性、2–8 个正确词义及其可选例句，以及目标词的其他已发布词义。至少两个正确词义须展示给学生，隐藏的正确词义也要参与比较。召回接口对每个正确词义返回 1–8 组中英检索词。审核接口额外接收 2–12 个已发布候选。例句为词义提供证据，题干自身决定作答范围。

当 Rust 明确传入 `scope=wordlist` 时，题面为词表词形，须提供 1–3 个全部可见的正项，审核允许 1–12 个候选。单选传 1 个正项。其他真实释义参与排除。仅传公开教学材料，不接收词表标识、用户标识、备注或作答历史。服务只提供检索建议和排除意见，Rust 在新题生成时重新验证并抽样。

审核结果仅引用本次请求的短编号，编号须逐字匹配。候选 `eligible` 须与全部正确词义 `distinct`，并满足同场景的辨析价值。可能正确或词义重叠的候选为 `reject`，证据不足为 `uncertain`。当展示的正确词义重叠或题干存在歧义，Agent 可以返回 `pause: true` 和空审核数组。重复编号、重复 JSON 字段、漏审、未知编号和无效模型结果返回 503 `model_output_invalid`。未启用或模型连接失败返回 503 `multiselect_review_unavailable`。Rust 负责发布版本核对、最终排重及排序。

## 旧版命题协议

以下接口用于维护历史兼容链路。当前 Rust 已移除 `/api/internal/agent/v1/requests/{external_request_id}` 和旧命题管理工作台。Agent 的 `/v1/runs`、`/v1/review-events` 与 worker 仍保留，用于处理受支持旧版本的协议或本地隔离回归。

在原链路中，Rust 保存业务委托、正式题目和人工审核记录，服务端根据 `external_request_id` 查询授权操作者、有效期、撤销状态与任务范围。Agent 保留执行状态、草稿及派生案例。Rust 发起委托后主动读取结果，并按当前来源和权限检查后写入待审核题库。

### 旧 Rust 回调

三条旧回调共用前缀 `/api/internal/agent/v1/requests/{external_request_id}`。

| 接口 | 输入/输出模型 |
|---|---|
| `GET /context` | 输出 `GenerationContext` |
| `POST /candidates/search` | `CandidateSearch` → `CandidatePage`；每次最多 40 项 |
| `POST /entries/batch-get` | `EntriesRequest` → `CandidatePage`；按引用独立复核，不截断结果 |

这三条旧回调的输入与响应由 [Agent 来源校验 schema](tsz-input.schema.json) 中的 `$defs` 描述。对应 Rust 版本的 OpenAPI 和实现是服务端契约依据。正确答案必须根据目标词义的基本词形绑定和 `BrE/AmE` 设置解析，不能直接使用可能含并列词形的词条展示名。

Candidate 含来源六个 ID、`content_fingerprint`、spelling、part_of_speech、level、definition、other_definitions、accepted_spellings、answer_profile、teaching_eligible。`definition_id` 属于 `sense_id`；`form_id` 必须绑定该词义且为 base。必须来自当前有效发布，禁止混入草稿、外部词典或验收条目。fingerprint 按确定的语义内容规范计算，不能用常量代替。

`candidate_ref` 在同一委托内必须稳定且不能重绑。详情接口也允许复核已确认审核案例所引用的其他已发布词条，仍受本委托读取范围限制；原样回显候选引用。案例源已失效时返回 409/410，Agent 会丢弃该案例。可选案例返回 401/403 时，Agent 重新读取当前委托 context；仅当读取成功且与本次目标一致时跳过该案例。委托撤销、目标变化或复核网络故障仍终止/重试当前任务。

第一版严格比较发布 ID 和完整候选内容。若任何被检查引用过期、缺失或不符合授权，返回 409/410/403，不能悄悄替换成最新内容。内容变化后由业务侧建立新委托。

状态码：401/403 → `authorization_revoked`；404/409/410 → `source_changed`；429/5xx/传输故障 → 有限重试；其他非 200 或错误 JSON → `source_contract_invalid`。跳转不会跟随。

### Agent 命题接口

`POST /v1/runs` 必须带 UUID `Idempotency-Key`。`external_request_id` 是业务身份，`run_id` 是执行身份。相同原始键及内容重复投递复用任务，键被用于不同内容返回 409；同一业务请求不会产生第二个执行任务。请求体包含 `contract_version: 1`、业务生成的 UUID `external_request_id` 和 `capability: vocabulary_mcq_zh_en`。

`GET /v1/runs/{run_id}` 返回 `queued/running/succeeded/failed/cancelled`。`succeeded` 的业务结果为 `draft` 或 `insufficient_candidates`，**不意味着审核通过**。草稿始终包含 `requires_human_review: true`。

模型只选择三个干扰项引用，可提供理由与题干修改建议。API 返回完整来源选项供后台审核。正确项标记只用于服务端及管理员，学生端使用单独裁剪的 DTO。

`POST /v1/runs/{run_id}/cancel` 对运行中/排队任务生效；已经终结时返回原状态，不覆盖成功结果。正式业务委托的取消状态由 tsz-rust 再次拦截，避免取消与同步结果竞态。

### 审核反馈

`POST /v1/review-events` 只接受可信 tsz-rust 服务调用。事件含 `event_id`、`review_id`、`review_revision`、`source_run_id`、`question_revision_id`、decision、reason_codes、comment，以及已审核 example。

- `approved`/`edited_and_approved`：必须提供最终人工确认的完整案例。目标不得被换成另一词义，三个选项也需满足来源结构约束。
- `rejected`：必须提供原因；未提供 example 时从实际生成题目构造负面案例，保留“退回”标签。
- `revoked`：不可携带有效 example，立即停用该 review_id 的案例。
- 同一事件重复提交幂等；同一事件不同内容冲突。同一 review_id/review_revision 只允许一个事件。高版本撤销先到时，随后低版本通过不会恢复案例。

审核记录 ID 同时绑定原 source_run_id 与 question_revision_id，即使高修订撤销事件首次到达，这两个身份也固定。换用新执行结果/新题目修订时，应创建新的审核记录，不能重绑旧记录。

tsz-rust 在审核事务里记录专用待投递事件，并可靠重试。不要让新的消费者抢占现有 outbox 的处理标记。Agent 反馈派生数据可由权威事件重建；当前仅提供增量接收，历史重放由业务侧重复投递事件完成。

### 版本和恢复

运行中原始上下文、候选池、案例、模型提议、复查结果保存在步骤快照中。新的进程只能在租约有效时写入；模型提议已保存后重试不重新生成，但重新核对词库。提示词版本改变时旧执行失败关闭，使用新业务委托重跑。

仓库保留的命题工作流使用 `mcq_zh_en_v5`。检查点保存候选池、检索批数、已见引用、模型提议和复查结果。首次 `insufficient_candidates` 可以恢复到补查，已保存的草稿可以直接恢复复查。每次实际生成前重新读取有效审核案例。传输故障后的只读检索可重试，模型请求预算仍以持久化账本为准。

语义复查要求修订或生成阶段要求修改题干时，至少需有两次模型调用额度才能重选并复查一次。重选共用原预算和两批检索上限，仍有歧义、重复原干扰项或重选预算不足时返回 `insufficient_candidates`。产出草稿时题干使用原释义，修订建议作为独立字段。[旧命题工作流](../src/tsz_agent/capabilities/vocabulary_mcq/workflow.py) · [提示词版本](../src/tsz_agent/models/deepseek.py)

维护旧委托时，切换或回退 worker 前让在途与待重试任务完成或取消。已有检查点与当前提示词版本不符时，任务以 `workflow_version_changed` 关闭，由仍支持委托的业务端建立新任务。保留原检查点和账本。

历史委托仍须由对应 Rust 版本在审核入库时重新校验四个选项，并按业务版本记录人工决定。

模型输入使用独立精简视图：来源、发布版本和指纹保存在任务断点，生成阶段以本次请求内的 `c01` 等短编号选择候选，输出还原为原始候选引用后继续执行来源校验。模型仍读取完整的释义、其他释义和拼写变体。输入顺序为候选池、目标上下文、当前有效人工案例；任务和审核事件 ID 不发送给模型。自动前缀缓存只复用计算，不替代发布版本或授权检查。语义重选另带入本任务的复查问题和旧干扰项摘要。[模型输入精简记录](features/compact-model-input/README.md)

### 检索策略与验证

退役前的 Rust 对当时有效的发布进行排序。它以同词性、允许等级、非语境依赖词义及基本词形为召回条件，取拼写和中文释义 `pg_trgm` 字面相似度的较大值，再以词条 ID 稳定打破平局。先排列词条 ID，再分批读取权威快照；最终仍按已有词义绑定、档位、同词变体、重复词条和已知相同释义规则过滤。不会按最早 40 个词条截断，没有引入向量库，排序本身不调用模型。字面相似度不等于语义或音近识别，排序收益需要独立教研样本进一步评测。

Agent 首批通过硬校验但模型返回 `insufficient_candidates` 时，仅在任务尚未补查且至少剩余两次模型调用额度时补查。请求排除首批所有返回引用；对跨批引用冲突仍拒绝。新候选优先与旧池组合，截到 40 项后重新核对来源；没有新增候选或合法项不足三个时不再次调用模型。两批仍不足就返回业务结果 `insufficient_candidates`。补查不增加总预算，SDK 结构修复和未知回执仍受账本约束。

审核案例在数据库按 capability、part_of_speech、question_level、answer_profile 和 active 筛选；同 sense_id 优先，其他条件相同的案例按更新时间及 review_id 排序。检索最多 12 条、逐条复核来源并选最多 4 条。这样既避免无关新案例挤掉旧的精确案例，也限制失效案例导致的外部读取次数。12 条都失效时不再向后无限扫描，可无案例生成；网络故障与真实委托撤销仍按原规则重试或终止。`review_revision` 仅在同一 review_id 内表示新旧，不再用于不同审核记录之间的相关性排序。

下表保留 2026-10-28 检索优化的本地验收。当时的 Agent 基线为 `ae73c0a`、Rust 基线为 `f026abe`，均含该任务改动。覆盖范围包括候选排序、二次检索、恢复、预算、档位隔离及审核撤销。模型使用受控响应。

| 范围 | 结果 |
| --- | --- |
| Agent | 独占本地 PostgreSQL 16.15 的 `tsz_agent_test`，全量 67 项测试通过；ruff、format、mypy、Alembic 一致性、契约漂移与 sdist/wheel 构建通过 |
| Rust | `SQLX_OFFLINE=true cargo test --locked --test question_bank_handler -- --test-threads=2`：8 项通过；全 target/all-feature Clippy、fmt 和 OpenAPI 重新导出无漂移 |
| 真实服务链路 | 真实 Rust TCP/HTTP → Agent worker → 独立 Agent 数据库，验证首批不足后的补查、人工审核事件 fixture 的案例复用、撤销后不再使用；模型响应为受控 fixture，不是付费模型质量验收 |
| 契约与数据 | 请求响应字段不变，Agent 来源校验 schema 仅更新标题；无新增迁移；临时 PostgreSQL/Redis、测试账号/词条/任务/反馈与临时联调入口均已清理 |

Rust 最终验证使用任务独立 Cargo 构建目录，重新构建后复核了曾在共享 target 中出现的 SQL 排名与 API 返回顺序差异。这份历史证据仅覆盖表中的版本、测试和模拟模型。

## 调用预算与回执

### 超管账本与费用

Agent 的 `agent_model_calls` 保存旧命题、旧版助手和词形建议的调用回执。助手和词形建议使用空 `run_id`，由 `purpose` 区分。带 `x-tsz-ledger-version: 2` 的消费者可读服务调用、按用途筛选并取得用途费用汇总。省略该头时保留旧版命题账本形状。智能词库 `v2` 板块回执单独保存在 `agent_supervisor_runs`。

费用使用独立契约：`GET /v1/model-costs` 接受相同分页及 `run_id`，返回 `ledger`（原账本）、按 `call_id` 关联的 `costs`、当前筛选全部记录的 `cost_summary`；`GET /v1/model-costs/overview` 返回同一个 `generated_at` 截点的累计/今日/本周/本月统计。金额是十进制字符串 `estimated_cost_cny`，币种固定 CNY，非供应商实际扣费。`priced_calls`、`unknown_calls` 明示覆盖情况；没有调用才返回零，有调用但没有可计价记录时金额为 null。原 `cost` 字段与 v1 账本契约不变。计价与迁移 `0004` 的依据见 [费用统计设计](features/model-cost-overview/README.md)。

超管账本使用服务鉴权的 `GET /v1/model-calls?page=1&page_size=20&run_id=<可选任务UUID>`。`page` 范围 1–1,000,000，`page_size` 范围 1–100；省略 `run_id` 时查询全部调用。返回 `items/total/page/page_size/summary`，汇总覆盖全部筛选结果，不限当前页。只投影调用标识、时间、模型、已知 token、未知费用和观测，不返回提示词、候选池或模型原文。`tsz-rust` 的 `/api/v1/admin/ai-ledger` 用当前超管身份鉴权后访问，浏览器不持有 Agent 服务凭据。跨仓范围与验收见 [超管 AI 账本](features/admin-ai-ledger/README.md)。

### 旧命题缓存与耗时统计

`GET /v1/runs/{run_id}/model-metrics` 读取逐次缓存和耗时。不存在的任务返回 `404 run_not_found`。`GET /v1/runs/{run_id}` 的 `RunView.usage` 继续提供原汇总。

- `reserved_calls`：该任务调用账本中的预留数量，可能包含预留后尚未发送就中断的调用。
- `observed_calls`：已保存完整调用耗时观测的数量，包含返回响应、失败和取消的调用。进程被强制终止或历史调用可能没有观测。
- `cache_observed_calls`：同时取得有效命中/未命中计数的调用数。缺失任一计数、负值或两者之和与输入 token 总量不一致时，两项均记为 `null`。
- `cache_hit_tokens` / `cache_miss_tokens`：仅汇总有效缓存回执；没有有效回执时为 `null`。采用 DeepSeek 原生 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`，不使用 SDK 缺失数据时的默认零值。[供应商字段说明](https://api-docs.deepseek.com/guides/kv_cache/)
- `cache_hit_rate`：`sum(hit) / (sum(hit) + sum(miss))`，范围 0–1；无有效回执或分母为零时为 `null`。这是按已观测 token 加权的比例，不是各调用命中率的平均值；同时查看 `cache_observed_calls` 可判断数据覆盖情况。
- `total_duration_ms` / `average_duration_ms`：已观测调用的总耗时/平均耗时；没有观测时为 `null`。使用单调时钟，从模型请求发出前计到 SDK 返回或抛错，包含网络与 SDK 响应处理，不包含额度预留、落库、任务排队和词库请求；不是首 token 延迟或任务端到端耗时。
- `calls`：按预留时间排列的明细，包含 `call_id`、`created_at`、`metrics`。未观测调用的 `metrics` 为 `null`；已观测明细包含 `phase=generate/review`、`outcome=response/error/cancelled`、`duration_ms` 以及缓存计数。`response` 仅表示收到模型响应，不保证结构或语义检查通过；结构修复会产生独立的新调用明细。

统计按调用 ID 幂等写入；重复相同内容不累加，不同内容拒绝覆盖。取消和租约移交不阻止迟到观测写入。统计独立于用量结算：超时、取消或缺失 token 回执时即使已记录耗时，未知输出预算仍保持预留，费用仍为 `null`。历史记录不回填估计值。

迁移 `0003` 增加可空的逐调用 `metrics`。已有观测时该迁移拒绝降级。

若需查看全服务的总体指标，可在 Agent 自有数据库对同一时间窗口求和，而不要平均每个任务的命中率。例如：

```sql
SELECT count(*) AS reserved_calls,
       count(metrics) AS observed_calls,
       count(metrics->>'cache_hit_tokens') AS cache_observed_calls,
       sum((metrics->>'cache_hit_tokens')::numeric)
         / nullif(sum((metrics->>'cache_hit_tokens')::numeric
                    + (metrics->>'cache_miss_tokens')::numeric), 0) AS cache_hit_rate,
       avg((metrics->>'duration_ms')::double precision) AS average_duration_ms
FROM agent_model_calls
WHERE created_at >= now() - interval '24 hours';
```

### 预算结算

迁移 `0002` 引入独立调用账本。API 的 `usage.requests` 是发送前预留的尝试数，不依赖 SDK 成功响应计数。每次发送（包括 SDK 的结构修复）按已知输出和未结算预留共同计算剩余额度；未知用量继续占用预留额度。

结果状态与记账独立：取消和租约失效阻止新调用及题目写入，但已经预留调用的供应商回执仍按调用 ID 累计。重复相同回执幂等，不同内容冲突。未知 token/金额不会被声明为已确认的零消费。

## 模型探测与选择

`GET /v1/model-probes` 读取目录及探测回执，`POST /v1/model-probes` 显式触发供应商调用。只有有效探测可以用于 `PUT /v1/model-selection`。选择保存在 Agent 数据库，旧命题任务创建时固定模型和账号，后续切换不影响已创建任务及其重试。模型来源为 `direct`、`opencode` 或 `chatgpt`，使用 `provider_id` 与 `model_id` 标记。智能词库板块和旧版词库助手读取各自的 DeepSeek 配置。

### 本机 ChatGPT 套餐授权

`source` 另支持 `chatgpt`，`provider_id` 为该本机已授权注册的 `client_id`，`model_id` 为其授权目录中的模型标识。完整账本标识为 `chatgpt/<client_id>/<model_id>`；选择仍须有效探测回执，任务创建后账号与模型都不会随全局选择变化。ChatGPT 登录默认启用，显式设置 `TSZ_AGENT_CHATGPT_ENABLED=false` 可关闭此平台；API/worker 共用 `TSZ_AGENT_CHATGPT_AUTH_DIR`，默认 `~/.config/tsz-agent/chatgpt`。登录与管理命令见 README。

OAuth 使用独立主机 ID、一次性 state/nonce、PKCE S256、loopback 回调，以及官方 JWKS 验证 ID token 的签名、issuer、audience、有效期与 nonce。不同注册的凭据独立保存，跨进程文件锁串行化旋转 refresh token；本机退出保留 client/account 对应关系。无套餐权限只保存登录状态，禁止推理。凭据、授权码与原始上游错误均不进入接口回执或调用账本。此路径不读取 Codex 凭据、不执行模型工具、不转发网页私有接口。

调用仅发送官方个人授权通道接受的文本参数，等待 `response.completed`；`response.failed`、`response.incomplete` 或流中断不能视为成功。完整回执中的已知用量独立结算，包含无效输出及失败终态；缺少回执时继续保留预算占用。缓存字段缺失保持未知，费用为 `null`，不会按普通 API 单价推算套餐成本。预览不支持输出上限字段，因此预算预留不是供应商硬上限；只在已知超额时拒绝结果并阻止后续消费。超时与响应字节上限仍有效。

这是 Agent 内部接口的枚举扩展；配套新版 tsz-rust/tsz 已同步 `chatgpt` 的严格枚举、生成契约和后台账号/模型设置入口。个人本机可通过命令行或配套后台使用，线上实例如需保持 ChatGPT 关闭，显式设置 `TSZ_AGENT_CHATGPT_ENABLED=false`。后台接口、混合版本兼容与实际验证边界见[接入记录](features/chatgpt-admin/README.md)。

### OpenCode

API 和 worker 使用同一私有 OpenCode 实例，通过 `TSZ_AGENT_OPENCODE_SERVER_URL` 和 `TSZ_AGENT_OPENCODE_SERVER_PASSWORD` 配置。服务商 Key 由 tsz-rust 代理保存到 OpenCode。

OpenCode 调用先只读检查 `GET /api/info`，仅允许已核对的 v2.1.4，其他版本或无效版本响应在创建会话前直接拒绝。再通过 `POST /api/session` 创建临时会话，固定任务模型、`variant=default` 和内置 `build` agent，同时设置 `permissions=[{action:"*",resource:"*",effect:"ask"}]`，保留原生工具声明且不授予自动执行权限。核对服务端返回的模型及权限后，只调用 `POST /api/session/{id}/generate` 单次生成文本；该版本的此接口只收集文本，不调用工具执行器或进入工具循环。Agent 不调用 prompt、shell、execute 或权限批准接口，也不解释、执行返回的工具参数。不能把“工具声明存在”当成执行授权；文件、终端、网络等工具均不执行。供应商请求由 OpenCode 自身的原生网络客户端直连，Agent 不转发供应商 HTTP/TLS、不伪造工具或客户端身份。

生成与复查分别使用独立会话，成功、错误及取消后均尝试删除；创建中取消会等待创建结束再清理，删除有独立超时，清理失败只记录安全错误码并拒绝将成功结果标记为通过。会话生成不追加对话历史，不复用其他任务的上下文。执行隔离依赖已核对的 v2.1.4 `session.generate` 语义，升级 OpenCode 前必须重跑原生离线验收；不能直接将它替换成会运行工具循环的接口。

模型探测复用同一路径，生成协议版本纳入探测指纹，升级后旧探测结果失效；不会自动重新探测或切换模型。v2.1.4 的 `session.generate` 请求只接受提示词，输出上限通过原生插件应用，不向接口传无效的 `max_tokens` 参数。部署前将本仓 `src/tsz_agent/models/session_budget.js` 安装到该私有 OpenCode 实例的 `$XDG_CONFIG_HOME/opencode/plugins/session-budget.js`（未设置 XDG 时使用其配置目录）。仅支持 v2.1.4；插件必须在默认服务上下文中显示为 `tsz.agent.session-budget-v2 / active`，否则在创建会话及推理前返回 `opencode_budget_not_configured`。API/worker 镜像与插件须作为同一版本发布，不会由应用自动安装或更新插件。

仅当任务固定模型为 `opencode/opencode/flint-40b-free` 时，单次生成/复查预留最多 32768 输出 token，任务总输出预算为 65536；HTTP 请求超时为 900 秒，任务整体超时为 1800 秒。策略按任务创建时保存的完整模型标识选择，后续全局切换不改变它；同名的其他供应商模型及其他 Flint ID 均不适用。其他模型仍为单次最多 3000，任务总预算与超时沿用原配置（默认 6000 token、请求 90 秒、任务 300 秒）。剩余预算更小时始终使用实际批准额度，未知用量继续占用预留，两次各预留 32768 后不能发出第三次调用。探测仍只用 256，沿用原探测超时，不套用长任务超时。额度写入临时会话的 `metadata.tszAgent`，创建后核对；插件在原生 `generate` hook 设置 `maxTokens`，并在最终 HTTP 请求发出前覆盖实际 token 字段，避免提供商 body 配置覆盖额度。支持 `max_tokens`、`max_completion_tokens`、`max_output_tokens` 或 `generationConfig.maxOutputTokens`，字段缺失或多个协议字段冲突时直接拒绝发送。插件只对完整匹配的 Flint 会话及实际请求模型接受大于 3000 的额度，其余模型仍拒绝高额度。插件不改变目标 URL、工具声明或 TLS 客户端，没有转发服务器；每个受控会话最多发出一次供应商请求，原生内部重试被阻止。附加工具执行前拒绝作为保护，正常调用仍只走不执行工具的 `session.generate`。

Flint 的 32768 是包含思考与正文的共同额度，并不保证必然生成题目。此策略不尝试添加未经验证的关闭思考参数，继续使用 `variant=default`。原生插件协议升级为 `session-generate-budget-v4`，必须同步发布 v2 插件；旧插件在推理前被拒绝，旧探测回执失效且不自动重新探测。升级前排空已有任务，避免对旧任务混用预算或插件版本。

HTTP 成功但正文为空或只有空白时返回独立的 `model_response_empty`，不将 reasoning 或工具参数当作正文，不自动重试。worker 将该失败使旧可用探测回执失效；迟到错误不会撤销更新的成功回执。账本记为已收到响应，Token/费用未知保持 null，未知用量仍占用预留额度。该接口不返回结束原因，不能仅凭空正文断言必然是 token 截断；非空但非法 JSON 仍返回 `model_output_invalid`。付费上限须在服务商设置。配套界面、发布与回退说明在 tsz 仓库 `docs/features/opencode-models/README.md`。

离线原生验收可显式设置 `OPENCODE_TEST_BINARY=/absolute/path/to/opencode` 运行 `uv run pytest -q tests/test_opencode_runtime.py`，仅接受 v2.1.4。测试使用隔离的 HOME、配置、数据库及本地 HTTPS 假供应商，关闭模型目录联网刷新与自动升级；macOS 另限制进程只能连接 loopback。测试仅在该隔离进程中信任临时测试证书，不关闭 TLS 证书校验。验证 OpenCode 原生客户端直接建立 TLS、最终请求的上限等于批准额度（覆盖旧 body 配置）、仅 reasoning/截断且正文为空的回复被拒绝、会话身份与系统上下文正常、工具声明与普通 Build 会话完全一致；供应商返回已声明的文件或终端工具调用时，执行前探针始终为零、文件无变化、不产生工具循环的后续请求或待批准请求，且会话被删除。它不使用真实账户或模型，不证明免费模型实际可用。
