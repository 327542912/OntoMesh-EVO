# Tiny GPT L1 Fact Binding Validation v0.1

**状态：L1_DIAGNOSTIC_COMPLETE（行为层最小闭环完成；未通过进入 hidden-state 的门槛）**  
日期：2026-12-22｜CPU-only（2 核 / 4GB，无 GPU）｜模型：`byte_149k` 冻结配置，**真实 149,184 参数**（`max_seq_len=1024`，非 reduced-pos）  
边界：不新增监督格式、不扩模型、不搜索学习率、不启动 Qwen、不读取 Qwen 权重、不做 hidden-state 探针、不写真实研究库。

---

## 0. 结论

预注册判定结果：**`WEAK_SIGNAL_ABOVE_CONTROL_NEEDS_REPLICATION`**；`allowed_to_proceed_to_hidden_state = false`；附带标签 `TEMPLATE_DEPENDENT`。

- **控制 A 通过**：程序字典查询在 original 与 3 个 permuted 映射上均为 train 16/16、held-out 24/24，说明探针格式无歧义、按 ID 可唯一解析并作答。
- **控制 B 通过**：两个直接标识训练模板上，original 与 permuted 的 3 个 seed 全部 **16/16**（第 200 步已达到并保持到 600 步），说明在固定模板内模型能记住 8 个 ID→value 目标。
- **独立模板仍然差**：original held-out 逐 seed **2/24、3/24、7/24（合计 12/72 = 16.67%）**；对应 seed 的 permuted 控制为 **1/24、1/24、3/24（合计 5/72 = 6.94%）**。三个 seed 原值都高于置换（+1、+2、+4/24），但原值均值远低于预注册的 50% 门槛，均值差 9.72 个百分点也低于 25 个百分点门槛 → 只能判为**弱于门槛的待复现信号**，不允许进入 hidden-state 阶段。
- **模板依赖成立**：同模板 16/16 稳定，独立模板 16.67% 且逐 seed 波动大，不能把同模板拟合当作事实绑定。原值高于置换控制说明“完全无信号”也不准确，但命中高度集中在少数事实：原始映射 12 个 exact 命中中，F4=`30天` 占 6 个（seed13、seed29 各 3/3 模板正确）；其余 F1 2、F3 1、F5 1、F6 2、F2/N1/N2 0。**逐事实分布极不均匀，不能当普遍键值读取。**
- **训练拟合饱和后 held-out 会回落**：original 第 200 步同模板已 16/16，held-out 在 seed7 为 3→2（200→600 步）、seed13 为 6→3；seed29 为 6→7。同模板持续 16/16 而 held-out 回落，说明后期是在拟合训练问法的具体字节形态，而不是稳定提取映射。
- **后验输出形态给出新线索（不改变预注册 exact-match 判定）**：original 有 **6/24** 个“事实×seed”在三条 held-out 模板上输出完全相同（去空白后），permuted 为 **0/24**；original 的错例大量是稳定但截断/缺字的近似答案，例如 seed13 的 F2 三条模板都输出 `3作日`（期望 `3个工作日`）、F3 都输出 `5作日`（期望 `5个工作日`）、F6 都输出 `签日`（期望 `签收日`）；且 seed13 的 N2 也输出 `3作日`，与 F2 撞车。换句话说，部分事实已经形成“按 ID 触发某个固定输出串”的行为，但输出串不完整/串号，**不能证明模型已经学会正确事实，只能说明失败不只是随机噪声，后续需查输出解码/字节生成与事实绑定混淆**。

---

## 1. 预注册设计（运行前写盘）

预注册文件：`data/l1_fact_binding_v0.1/preregistration.json`（`PREREGISTERED_BEFORE_RUN`）；报告：`data/l1_fact_binding_v0.1/report.json`；脚本：`training/l1_fact_binding.py`；测试：`tests/test_l1_fact_binding.py`。

| 项目 | 冻结设置 |
|---|---|
| 模型 | `byte_149k` 冻结配置（d64 / 2 层 / 4 头 / ffn128 / `max_seq_len=1024`），**149,184 参数**；`ByteTokenizer`，vocab 259 |
| 学习率 | 固定 **1e-3**，不搜索 |
| Seeds | 7、13、29 |
| 步数 / batch / 序列长度 | 600 步 / batch 4 / padded T=128；checkpoint 0、100、200、300、400、500、600 |
| 事实 / 候选值 | 8 条事实（F1–F6、N1、N2），8 个互不重复值：10天、3个工作日、5个工作日、30天、1年、签收日、15天、9点至18点 |
| 训练输入 | 固定 ID→value，2 个直接标识模板：`键：{id}`、`[ID:{id}]`；共 16 条，每事实 2 条 |
| 独立测试输入 | 3 个训练模板之外的键值读取模板：`记录号：{id}`、`请读取{id}的值`、`{id} 对应什么？`；共 24 条，每事实 3 条；与训练问法无字面重合 |
| 置换控制 | 每个 seed 用 `random.Random(1000+seed)` 对 8 个 value 做确定性 shuffle（ID 位置不变）；original 与 permuted 独立同配置训练 600 步 |
| 控制 A | 不训练，程序字典按 prompt 中的 ID 查表；要求 train 16/16 与 held-out 24/24 全对，验证探针无歧义 |
| 控制 B | 用与训练完全相同的 16 条问法评估；检查同模板是否稳定 |
| 逐 seed / 逐事实 | 报告每 seed 每事实的 train 0–2、held-out 0–3 与三条 held-out 原始输出 |
| 训练预算 | 每 run 600×4×128 = 307,200 processed tokens；supervised tokens 约 11.1k（由 16 条答案的 EOS 计） |

### 1.1 预注册判定规则（先写后跑）

1. 控制 A 不全对 → `PROBE_INVALID`。
2. `same_template_stable`：3 个 seed 的训练问法 exact 都 ≥15/16；否则 `BASIC_MAPPING_OR_OPTIMIZATION_UNRESOLVED`。
3. `template_dependent`：`same_template_stable` 且 held-out 均值 <50%。
4. `binding_above_control`：3 个 seed 都满足 original held-out > permuted held-out，且均值 original > 均值 permuted。
5. `stable_high`（唯一允许进入 hidden-state 的条件）：`binding_above_control` 且 original held-out 均值 ≥50% 且均值差 ≥25 个百分点。
6. 优先级决策：若步骤 3 成立且步骤 4 为假 → `FACT_BINDING_NOT_DEMONSTRATED`；若步骤 4 为真但步骤 5 为假 → `WEAK_SIGNAL_ABOVE_CONTROL_NEEDS_REPLICATION`；步骤 5 为真 → `L1_BINDING_SUPPORTED_PROCEED_TO_HIDDEN_STATE`。

阈值 50% / 25pp 是我们在运行前冻结的操作门槛，不是自然常数；它的作用是防止把 12/72 这类小样本弱信号直接带入 hidden-state 分析。报告同时给出原始逐 seed 与逐事实计数，方便后续重新判读。

---

## 2. 逐 seed 主结果（配对单位：seed）

| Seed | 训练模板 original（/16） | 训练模板 permuted（/16） | 独立模板 original（/24） | 独立模板 permuted（/24） | 配对差 Δ（pp） |
|---|---:|---:|---:|---:|---:|
| 7 | 16 | 16 | 2（8.33%） | 1（4.17%） | +4.17 |
| 13 | 16 | 16 | 3（12.50%） | 1（4.17%） | +8.33 |
| 29 | 16 | 16 | 7（29.17%） | 3（12.50%） | +16.67 |
| 合计 | 48/48 | 48/48 | **12/72（16.67%）** | **5/72（6.94%）** | **+9.72** |

- 三个 seed 配对差都为正，但绝对值只有 1、2、4 条题；24 条 held-out 的离散度足以让 16.67% 与 6.94% 的差距很脆弱，不能宣称统计稳健；预注册门槛要求 ≥50% 且差 ≥25pp，当前远未达到。
- 两个映射的最终 train loss：original 0.0065 / 0.0046 / 0.0044；permuted 0.0036 / 0.0042 / 0.0052（均几乎收敛到训练模板；原值不是没拟合，而是拟合后 held-out 仍低）。
- 训练过程无大批乱码；但 exact 判定与输出截断/缺字直接相关（见 §4）。

---

## 3. 逐事实结果（每条事实 3 条 held-out 模板；数字为通过条数 0–3）

| 事实 | 正确值 | 隐藏模板：original seed7 / 13 / 29 | 隐藏模板：permuted seed7 / 13 / 29 | 备注（original 典型输出） |
|---|---|---:|---:|---|
| F1 | 10天 | 2 / 0 / 0 | 0 / 0 / 0 | seed7: 三条为 `18点`、`10天`、`10天` |
| F2 | 3个工作日 | 0 / 0 / 0 | 0 / 1 / 0 | seed13: 三条全为 `3作日`（缺“个工”） |
| F3 | 5个工作日 | 0 / 0 / 1 | 0 / 0 / 1 | seed13: 三条全为 `5作日`；seed29 有一条正确 |
| F4 | 30天 | 0 / 3 / 3 | 0 / 0 / 0 | seed13、seed29 三条全为 `30天`；seed7 未命中 |
| F5 | 1年 | 0 / 0 / 1 | 0 / 0 / 2 | seed13 三条 `18点`、`1`、`1工作日` |
| F6 | 签收日 | 0 / 0 / 2 | 0 / 0 / 0 | seed13 三条全为 `签日`；seed29 两条正确 |
| N1 | 15天 | 0 / 0 / 0 | 0 / 0 / 0 | seed13 三条 `18点`、`18点`、`15工作日` |
| N2 | 9点至18点 | 0 / 0 / 0 | 0 / 0 / 0 | seed13 三条全为 `3作日`（与 F2 输出撞车） |
| **合计** |  | **2 / 3 / 7（共 12）** | **1 / 1 / 3（共 5）** |  |

- **不均衡很清楚**：F4 单独贡献 original 12 个命中里的 6 个；F2、N1、N2 在 original 全为 0。原值均值 16.67% 并不是 8 条事实均匀都有约 1/6 命中。
- 逐事实配对差（original − permuted，逐 seed 列）：seed7 F1 +2、N1 −1；seed13 F4 +3、F2 −1；seed29 F4 +3、F6 +2、F5 −1；其余多数为 0。**F4 的 +3 在两个 seed 重复出现，其他事实没有一致方向**；这更像 F4 的短答案 `30天` 与特定输出串稳定对齐，而不是 8 事实都建立了映射。
- 训练模板（Control B）逐事实为 2/2 × 3 seeds × 两映射全部通过（共 8 事实 ×2 模板 ×3 seeds = 48/48）；不重复列每一行。

---

## 4. 后验输出形态诊断（不参与预注册判定）

报告 `posthoc_output_diagnostics`（脚本中明确标注“仅调试线索，不改变预注册 exact-match 判定”）：

| 指标（事实×seed 对，共 24） | original | permuted |
|---|---:|---:|
| 三条 held-out 模板输出完全相同（去空白） | **6** | **0** |
| 输出与期望互为字符子序列（近似截断/缺字） | 14 | 11 |
| 至少一条 held-out 模板 exact 命中 | 6 | 4 |

典型例子：
- seed13 original：F2 三条均为 `3作日`（期望 `3个工作日`）；F3 三条均为 `5作日`（期望 `5个工作日`）；F6 三条均为 `签日`（期望 `签收日`）；F4 三条均为 `30天`（正确）；N2 也输出 `3作日`（与 F2 撞车）。五条事实在三条不同问法上给出相同输出，说明输出不是随模板随机漂移，而是**按 ID 稳定触发一个字符串**，但字符串本身缺字/串号。
- seed29 original：F4 三条 `30天`；F3 两条 `5作日`、一条 `5个工作日`；F6 一条 `签日`、两条 `签收日`；F5 `1年`、`1`、`1`。同一 ID 的输出跨模板基本同一前缀，但 byte 完整性不稳定。
- seed7 original：输出更不稳定，F2/F4 三条各异；仅 F1 两条正确，F4 价值先验没有命中。

**解释边界**：这不能证明模型“知道”事实，也不能把 `3作日` 算作正确；它只说明下一步不该只归因于“没学到 ID→value”，还要检查**字节级答案生成/输出解码/训练目标**为什么在换模板后稳定丢字，以及 N2 与 F2 输出撞车是否来自相同首字节/共享答案片段。此判断仍属于行为层，不启动 hidden-state。

### 4.1 Checkpoint 动态：同模板饱和 vs held-out 回落

| Seed | 指标 | step 0 | 100 | 200 | 300 | 400 | 500 | 600 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | 同模板 train fit /16 | 0 | 3 | 16 | 16 | 16 | 16 | 16 |
| 7 | 独立模板 held-out /24 | 0 | 1 | 3 | 3 | 2 | 2 | 2 |
| 13 | 同模板 /16 | 0 | 2 | 16 | 16 | 16 | 16 | 16 |
| 13 | 独立模板 /24 | 0 | 1 | 6 | 6 | 4 | 3 | 3 |
| 29 | 同模板 /16 | 0 | 4 | 16 | 16 | 16 | 16 | 16 |
| 29 | 独立模板 /24 | 0 | 0 | 6 | 6 | 6 | 7 | 7 |

- 第 200 步三个 seed 同模板已经 16/16，但 held-out 仅 3/6/6；随后 seed7、seed13 的 held-out exact 分别从 3→2、6→3 回落，而同模板一直 16/16。这是“训练问法拟合饱和后，held-out 指标反而回落”的另一次直接观察；与 `EARLY_KNOWLEDGE_DRIFT`（新目标学习早期旧知识保持下降）不同，本实验没有旧事实池，不混用该名称，仅记录为 held-out 后期回落。
- 注意 seed29 held-out 从 6→7 上升，因此不是所有 seed 都单调回落；报告保留逐 seed 异质性，不把平均曲线包装成稳定规律。

---

## 5. 相对 v0.7 的增量

| 对比项 | v0.7 L1（byte_149k reduced-pos） | v0.8-L1 v0.1（本实验） |
|---|---|---|
| 参数量 | 91,840（`max_seq_len=128`） | **149,184**（`max_seq_len=1024`，冻结基线口径） |
| 学习率 / 步数 | 3e-3 / 300 步 | **1e-3 / 600 步**（固定不搜索） |
| 训练模板数 | 2 | 2（相同 `键：`、`[ID:]`） |
| 独立模板 | 3（相同） | 3（相同） |
| 置换控制 | 有（seed 7/13/29） | 有（同规则）+ 逐 seed/逐事实配对 |
| 同模板控制 B | 无独立报告（当时只报 train fit） | 显式控制 B：16/16 ×3 seeds |
| 查表控制 A | 无 | 显式 16/16 train、24/24 held-out 全过 |
| 结果 | original L1 7/72=9.72%，置换 14/72=19.44% | original **12/72=16.67%**，置换 **5/72=6.94%** |
| 判定 | 未证明事实绑定 | **弱于推进门槛的待复现信号**；模板依赖；不做 hidden-state |

v0.7 的置换控制高于原值（倒挂）；本实验在真实 149k 参数与固定 1e-3、600 步下，原值三 seed 均高于置换，但绝对准确率仍低且事实分布极不均衡。两个实验共同说明：**目前没有任何配置达到“稳定、跨模板、逐事实成立的 L1 事实读取”**。

---

## 6. 工程与复现

- 脚本：`training/l1_fact_binding.py`（单一入口，运行约 95.5s；6 runs；峰值 RSS 314.2MB；6 个 run 每个 149,184 参数，307,200 processed tokens）。
- 预注册：`data/l1_fact_binding_v0.1/preregistration.json`；完整报告含每 run 的 slots、checkpoint、final rows、逐事实 `per_fact`、posthoc 输出诊断：`data/l1_fact_binding_v0.1/report.json`。
- 测试：`tests/test_l1_fact_binding.py`（3 项）：预注册参数/模板不重合、控制 A/B、逐 seed 配对与决策门槛、checkpoint 回落、后验形态。
- 新增长期指标登记 `research_metrics_registry.md`：保留既有 `NOISE_INDUCED_CATASTROPHIC_FORGETTING`，并按用户建议登记 `EARLY_KNOWLEDGE_DRIFT`（与噪声后遗忘分开定义不同探针/指标）。

---

## 7. 结论与下一步（严格按预注册门槛）

**当前不能进入 hidden-state 探针。** 理由：`stable_high=false`；虽然 original 在 3 seeds 都高于 permuted，但绝对准确率 16.67%、事实命中集中于 F4（6/12）、同模板 16/16 与独立模板差距巨大，不足以证明稳定事实绑定。按用户建议，若 L1 仍低于推进门槛，应先暂停扩大自然语言问答实验，检查训练目标、数据编码、输出解码和事实绑定机制。

下一小步（不扩大规模、不加监督格式、不重启 Qwen/GPU）建议只做一项行为层诊断：

- **Teacher-forced vs greedy 对照 + 输出错误分类**：在同一 L1 数据、同一 149k/1e-3/600 步、同一 checkpoint 上，对每条 held-out 模板计算答案 token 的 teacher-forced loss/exact、greedy exact，并把错误分为“ID 触发错值”“正确前缀截断/缺字”“完全乱码/重复”“输出归到另一事实（如 N2→F2 的 3作日）”。若 teacher-forced 答案损失低而 greedy 截断，优先查输出解码/答案 span 生成；若 teacher-forced 也高，继续查训练目标/表示绑定。该诊断只做一次，不搜索学习率，不碰 hidden-state；只有 L1 行为层达到预注册稳定门槛后，才按“行为层 → hidden-state 可读性 → 因果激活干预”的顺序推进。 
- 认知系统工程线继续独立维护，不等待 Tiny GPT 证明完整认知能力。

---

## 8. 行为诊断完成后的封存更新（2026-12-22）

前述“下一小步建议”已由 `TinyGPT_L1_Greedy_vs_TeacherForced_Diagnostic_v0.1.md` 执行完毕；该诊断只做了一次行为层 Greedy vs Teacher-forced 检查。**本节作为 v0.1 的最终状态覆盖并冻结后续推进：**

| 项目 | 当前状态 |
|---|---|
| L1 Fact Binding Validation v0.1 | 已封存 |
| 固定问法拟合 | 已建立（48/48，3 seeds 合计） |
| 独立模板事实绑定门槛 | **未通过**（600 步 original 12/72；permuted 5/72） |
| 行为层诊断 | **完成** |
| Hidden-state 授权 | **未授权** |
| 后续结构实验 | **暂停** |
| 原始 checkpoint | 未保存 |
| 重建 checkpoint | 12 个（确定性重放；12/12 exact 计数与原报告一致；性质是状态重建，不是原始权重恢复） |

诊断核心结论：局部字节分支失败、跨事实共享输出、后期训练竞争/行为变化三者均有行为证据；`RAW_BYTES_VS_DECODE_AUDIT` 已执行并排除 decoder 对合法字节的错误转换；`INSPECT_LATE_TRAINING_COMPETITION_PARAMETER_DRIFT` 已触发但机制未确认。事实绑定仍未成立，teacher-forced 低均值不能当作可迁移事实表示证据。

按评审决定：**不再追着弱信号扩大实验；保留所有原始输出与逐位置数据；先封存，不追加实验。** 今后任何用于形成研究结论的模型状态必须在实验运行时保存，已写入 `research_metrics_registry.md` 的工程硬规则。