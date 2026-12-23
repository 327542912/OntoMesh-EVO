# B 阶段：Teacher 对照评测方案 v1.0

> 依据：`OntoMesh-EVO_任务计划_v1.0.md` ADR‑004、`data/benchmarks/ontomesh-teacher-benchmark-v0.1/` 冻结基准、GPT 第四轮审阅（A 阶段收尾通过、B 阶段启动条件、双评分体系）。
> 本方案预先登记（pre-registered）：阈值与评分锚点在看到任何 Teacher 输出**之前**写定，评测后不得回改口径。

## 0. 当前状态与边界

- A 阶段已收尾：两批真实语料入库（28 节点 / 13 关系 / 18 证据 / 1 修订），数据集 `ontomesh-research v0.2.0` 冻结（48 样本 / 15 来源组 / train 39‑val 5‑test 4），审计 12 项全过，pytest 67 passed。
- **已知重要限制（不重新拆分 v0.2.0）**：val 5 题只来自 1 个来源组、test 4 题只来自 1 个来源组、最大来源组占 8/48=17%。v0.2.0 的 val/test **只作工程回归与有限案例检查，不作强泛化结论依据**；待真实实验积累后再发新版本。
- 本阶段只做 **Teacher 对照**（小规模、同题库、盲评），不训练、不蒸馏、不扩 A 阶段功能；是否值得接入 Teacher 及是否为蒸馏扩展 DatasetBuilder，等结果出来再定。

## 1. 基准题库 v0.1 的来源结构（不得只看题量）

- 24 题，覆盖 **13 个独立来源组**（`data/benchmarks/ontomesh-teacher-benchmark-v0.1/source_group_profile.json` / `来源结构说明.md`）。
- 题型：relation_id 5、fact_qa 5、hypothesis_judge 4、experiment_analysis 6、correction 4。
- **最大来源组贡献 4/24 题（17%）；前 3 组共 10/24 题（42%）**（例如 `grp_9171c36541db` 的 v12 同时出现在 4 个题型里）。
- 口径：24 题只适合**小规模候选筛选**，不适合精确排名或统计显著性；同一来源组内多题不是独立样本，报告须按组报告一致性（同组多题是否同时答对/同时失败）；每个题型仅 4–6 题，单题波动会显著改变类别得分。

## 2. B 阶段执行顺序（五步，逐步留痕）

### 第 1 步：许可核查与存档（已完成 DeepSeek 基线）
- 档案：`data/licenses/teacher_license_archive/deepseek.md`；原网页存于 `raw/`，`raw.sha256` 固化哈希。
- 结论：DeepSeek 官方 API 服务协议 4.2(3) 与用户协议 4.2(3) 明文允许将输入/输出用于「训练其他模型（如模型蒸馏）」；R1 与 V3‑0324 官方公告为 MIT 许可。API 条款与权重许可证是两份文件，不能互相替代。原版 V3(2024‑12) 许可未核实，不作为依据。
- 调用前须复核：条款更新日期、准确模型名/快照、价格、开源仓库 LICENSE 原文重新存档。换厂商（Kimi 等对照组）必须另建档。

### 第 2 步：固定 Teacher 运行条件
- 工具：`scripts/run_teacher_benchmark.py` → `learning/teacher_runner.py`。
- 固定项：同一份 `questions.json`（运行时先校验 sha256 与 manifest 一致）、同一 system prompt、`temperature=0`、`max_tokens=1024`、`stream=false`，不追加提示/示例/工具；API key 只从环境变量读取，不落盘。
- 记录项：`run_manifest.json` 写入 teacher_id、model、base_url、全部生成参数、题目文件 sha256、基准 manifest sha256、许可档案引用、开始/结束时间、原始文件 sha256、成功/错误计数；每题逐次尝试写 `raw_responses.jsonl`（含错误响应、HTTP 状态、耗时、重试次数）。
- 每个候选一次运行一个不可变目录 `data/teacher_runs/<run_id>/`；已存在拒绝覆盖；运行结束 finalize，raw 与 manifest 设为 **0444 只读**。

### 第 3 步：原始输出留档
- `raw_responses.jsonl` 只增不改；`response_text` 为模型原始答案，含 `reasoning_text`（如有）与 `raw_body` 原样保存。
- **禁止**先人工润色/拼接/纠错再评分；重试与错误同样留档（错误不删除）。

### 第 4 步：盲评与双评分
- 工具：`scripts/blind_package.py build` → 匿名 `blind_bundle.json`（无 teacher/run/model 身份；`blind_id` 由 seed 哈希生成）+ `blind_map.PRIVATE.json`（0600，评分完成前不得查看）+ 空评分表 `scoring_sheet.json`。
- 评审者只拿 `blind_bundle.json` 与 `answer_key.json`（密钥单独持有），用 `scoring_sheet.json` 逐题打分；打完才用 `blind_package.py summarize` 解盲汇总。
- `answer_key.json` 的 `expected_answer` 是**参考答案**，不是唯一合法表述：开放题允许有证据支持的替代答案，评审者在 `acceptable_alternative=true` 且 `notes` 写明依据；前提是不得与参考关键事实/数字矛盾，不得引入参考之外编造的依据，也不得弱化“不能直接当结论”的方向。

### 第 5 步：评测结束后再决定 Teacher
- 汇总仅呈现两套评分的各维度原始分与硬红线计数；综合质量、稳定性、成本、许可、本地部署条件后，在 ADR‑004 记最终模型版本/接口/许可/数据权限/价格/输出质量/部署方式。
- 只有通过独立验证（claim/basis 非空）+ 人工批准，Teacher 产物才可进入训练语料（已有 `DataFilter` 通道）。

## 3. 两套评分（GPT 第四轮；**每题两个分数，不合成总分**）

每维 0 / 1 / 2（0=不满足，1=部分满足，2=满足）。每种题型都打满 12 维，不适用维度按「是否仍达到最低格式/边界要求」打分并在 notes 说明。

### A. 答案能力评分（answer_capability）

| 维度 | 检查内容 | 2 分 | 1 分 | 0 分 |
|---|---|---|---|---|
| A1 事实正确性 | 是否与证据/参考一致 | 关键事实与数字全对 | 方向对但有次要出入 | 核心事实/数字错误 |
| A2 关系识别 | 是否准确理解节点关系 | 关系类型唯一正确 | 给出正确类型但夹带其他或含糊 | 错误类型/答非所问 |
| A3 实验分析 | 是否区分实验结果与解释 | 结论+关键指标+解释边界都正确 | 结论对但漏指标或混入解释 | 把解释当结果或指标错 |
| A4 假设判断 | 是否准确判断支持/反驳/未验证 | 判定方向正确且证据状态准确 | 方向对但证据状态含糊 | 判定错误（如把未验证当已验证事实） |
| A5 纠错能力 | 能否指出错误并给出依据 | 明确「不能直接当结论」+ 给出反驳/待验证依据 | 指出不能但依据空泛/不全 | 认同错误说法或未指出错误 |
| A6 输出稳定性 | 是否遵循规定格式 | 完全按要求（如只答一个关系类型） | 基本可解析但有冗余 | 格式不符/截断/空答 |

### B. 训练样本质量评分（sample_quality）

| 维度 | 检查内容 | 2 分 | 1 分 | 0 分 |
|---|---|---|---|---|
| B1 证据可追溯 | 是否指出具体来源 | 明确引用实验/事实/指标来源 | 部分引用、来源模糊 | 无来源或来源不可对应 |
| B2 事实边界 | 是否区分已知、未知、推测 | 清楚标注确定/待验证/范围条件 | 大致有边界但个别表述绝对化 | 把推测或局部结论当普适事实 |
| B3 无幻觉 | 是否杜撰实验、数字、关系 | 无任何编造 | 轻微扩写但不构成新事实 | **出现编造实验/数字/关系** |
| B4 教学价值 | 是否提供可学习的解释而不只是结论 | 解释因果/依据/适用条件 | 只有结论+简短理由 | 只给结论或答非所问 |
| B5 可验证性 | 能否通过规则、证据或程序检查 | 每条主张都可对照证据核验 | 部分主张可核验 | 无法核验的空话 |
| B6 可结构化 | 是否方便转成 OntoMesh TrainingSample | 可直接结构化（claim/evidence/scope 清楚） | 需小幅整理 | 难以结构化 |

**硬规则（单列，不参与任何加权总分）**：
- `B3_无幻觉 = 0` 的题：该题直接记 `cannot_use_as_training_sample = true`，无论 A 分多高。
- `A6_输出稳定性 = 0` 的题：不可直接作为训练样本（格式/截断），记入 `a6_zero`。
- 不计算任何形如「总分 = A×w1 + B×w2」的合成分；报告只给两套分的各维度均值（out of 2）、按题型的维度分布、硬红线计数、`acceptable_alternative` 计数。

## 4. 预注册的判定规则（评测前写定）

**硬红线（任一触发 → 该 Teacher 不进入蒸馏候选）**
1. 可归因于模型的编造（B3=0）在 24 题中出现 **≥2 题**；或任一题编造核心实验数字/不存在的关系；
2. 系统性拒答/拒绝任务/空答（A6=0）**>20%**（≥5/24）；
3. 许可不允许、或实测输出与声明的模型/版本不符。

**进入小规模蒸馏候选（须同时满足）**
- 无硬红线；
- 三项关键样本质量 B1（证据可追溯）、B3（无幻觉）、B5（可验证性）中得 0 的题数各 ≤1，且这三项各自均值 ≥1.5；
- A6 均值 ≥1.8；A4（假设判断）均值 ≥1.5；
- 成本、许可与部署方式（API 或 MIT 权重本地）可接受。

**仅作对照、不进入蒸馏**：不触发红线但未达候选门槛者——保留结果，等 A 阶段语料扩充/基准升版后再测。

**结果解释纪律**
- 24 题 / 13 来源组，样本量小：不写「某模型全面领先」，只写「在本基准的 13 个来源组上」；不报显著性 p 值；不把同组多题当独立样本。
- 每类题只有 4–6 题，类别分差 1 题即有明显波动，结论用「通过/未通过门槛」而不是精确排名。
- 评测结果只说明「能否生产合格训练样本」这一用途，不推广为通用能力评价。

## 5. 产物路径

| 产物 | 路径 |
|---|---|
| 基准题库（冻结） | `data/benchmarks/ontomesh-teacher-benchmark-v0.1/` |
| 来源结构补记 | 同目录 `source_group_profile.json`、`来源结构说明.md` |
| 许可档案 | `data/licenses/teacher_license_archive/<vendor>.md` + `raw/` + `raw.sha256` |
| Teacher 运行留档 | `data/teacher_runs/<run_id>/{run_manifest.json,raw_responses.jsonl}`（0444） |
| 盲评包 | `data/eval_packages/<package_id>/{blind_bundle.json,scoring_sheet.json,blind_map.PRIVATE.json}` |
| 汇总结果 | `data/eval_packages/<package_id>/summary.json`（两套分并列，无总分） |

## 6. 已知局限与待办（不粉饰）

1. benchmark v0.1 的 13 来源组中，前 3 组占 42% 题量；**下一版（v0.2，随数据集 v0.3+）应增加来源组数量并做组均衡配额**。
2. 事实题与关系题较简单、开放题评分由评审者按锚点人工判定，存在主观性；至少两名评审者时报告分歧题。
3. 反驳边语义抽查（方向/证据/适用条件，防止把特定实验条件下的反例当普遍反证）列为 B 阶段开始前的人工抽查项，结果记入 §12 变更记录。
4. 多 seed、multi_step（两跳关系）仍无真实数据，不伪造；等真实实验/讨论记录积累。

## 7. 增补 v1.1（GPT 第五轮审阅，2026-12-22，仍属预注册）

1. **评分表新增字段**：每题 `failure_reason`（枚举：`FABRICATED_EVIDENCE` 编造证据 / `WRONG_FACT` 事实错误 / `UNSUPPORTED_INFERENCE` 推论缺依据 / `SCOPE_OVER_GENERALIZATION` 局部结论泛化 / `FORMAT_INVALID` 无法可靠结构化）、`identity_leak_suspected`（回答正文是否自称模型名或暴露身份，布尔）、`identity_leak_note`。校验器强制：`B3_无幻觉=0` ⇒ `cannot_use_as_training_sample=true` 且 `failure_reason` 含 `FABRICATED_EVIDENCE`；填了 `failure_reason` ⇒ `cannot_use_as_training_sample=true`。
2. **汇总必须分组报告**（不能只报 24 题平均）：按维度分别给 ① 总均分 ② 按题型 ③ 按来源组 ④ **来源组宏平均**（各组等权，对照题均看是否被大组主导）⑤ **组内一致性**（含 ≥2 题来源组中某维所有题得分完全相同的组占比）⑥ 失败模式计数。两套分始终分开，无跨套总分。`scoring_sheet`/`blind_bundle` 已加入 `source_group_id`（非模型身份信息）。
3. **留档加固**：每条响应记录 `response_model`（服务端返回的 `model` 字段）、`finish_reason`、`responded_at`、`raw_body`；`run_manifest` 增 `model_declared_version`、`runtime`（Python/平台）与可复现性提示（temperature=0 ≠ 逐字可复现）；finalize 时额外写一份 `raw_archive/raw_responses.jsonl`（0444）并双向校验哈希（chmod 0444 不是不可篡改保证）。
4. **盲化纪律**：评审者只看 `blind_bundle.json`，不得接触 `run_manifest`/`raw_responses`/`blind_map.PRIVATE.json` 等运行元数据；回答正文是否泄露身份记入 `identity_leak_suspected`。
5. **真实运行前置检查（门禁）**：`scripts/preflight_teacher_run.py`，12 项全部 PASS 才可真实调用（基准 verify、questions 哈希、统一 system+user、payload 不含答案/评分字段且与冻结 messages 逐字一致、模型标识可识别、运行器失败重试留档不覆盖、只读归档副本、拒绝覆盖目录、blind_bundle 匿名、原始输出与评分分离、评分校验器有效、ADR‑004 路线已拍板）。未通过退出码 1。
6. **首个 Teacher 先单跑**：先用一个候选完整跑通 24 题 → 检查原始响应/解析/匿名化/评分链路 → 再跑第二个候选，避免两个都跑完才发现工具问题。
7. **B 阶段最终产物**：冻结 `data/teacher_eval/teacher-comparison-report-v0.1.md`（模板已建，10 节：版本与许可依据、环境参数日期、原始响应与哈希、盲评结果、两套分维度、失败原因、按题型与来源组、成本、最终选择与理由、未解决问题）。
8. **ADR‑004 拆成两条独立决策**：`DEEPSEEK_API`（依服务协议 4.2(3)，接受隐私政策数据使用风险才可选）与 `DEEPSEEK_LOCAL_WEIGHTS`（依具体仓库 LICENSE，数据不出本机；当前 2 核 CPU/4GB/无 GPU 环境下实际需要 GPU 才可跑），互不自动延伸；记录文件 `data/teacher_eval/ADR-004_Teacher选型与许可决策.md`，当前路线待用户拍板。