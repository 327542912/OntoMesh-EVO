# OntoMesh EVO 研究指标登记（长期保留，口径不得合并）

本文件只登记已经出现过、且必须长期区分的研究现象/指标；新增条目只追加，不删除历史定义。  
最近更新：2026-12-22（L1 行为诊断评审后：正式登记 `RAW_BYTES_VS_DECODE_AUDIT` 与 `INSPECT_LATE_TRAINING_COMPETITION_PARAMETER_DRIFT` 状态，并写入 checkpoint 运行时保存硬规则）。

| 名称 | 定义 | 触发/测量方式 | 探针与指标 | 首次观测/证据 | 禁止混用 |
|---|---|---|---|---|---|
| `NOISE_INDUCED_CATASTROPHIC_FORGETTING` | 持续学习/回放结束后，再遭遇纯噪声或干扰训练，旧事实保持率灾难性下降 | 学习阶段之后施加 noise-only/干扰阶段，比较干扰前后旧事实保持 | 干扰后的旧事实探针保持率（v0.3 为 60 步纯噪声后；v0.4 为 A–E 预算臂） | v0.3：混合流后 60 步纯噪声，149k 最高 5/15=0.3333、694k 全 0；v0.4 继续作为正式基线 | 不能用最终 checkpoint 旧保持或混合流内旧保持替代；不得与 EARLY_KNOWLEDGE_DRIFT 合并 |
| `EARLY_KNOWLEDGE_DRIFT` | 在学习新目标/新事实的**早期阶段**，旧事实保持率出现明显下降，即使后期 checkpoint 恢复 | 学习过程中密集 checkpoint（如每 100–200 步）测旧事实保持；同时保留基座旧保持作对照 | v0.7 S 臂 1e-3：最终 800 步旧保持 5/5，但第 200 步三个 seed 仅 1/5、2/5、0/5，约 400 步才恢复 5/5；基线 3e-3、3e-4 同样在 200 步出现早期掉落 | v0.7 694k LR 稳定性诊断（`data/diagnostics_v0.7/optim-lr-report.json`） | 不是后续噪声干扰遗忘；不能只看最终 checkpoint 宣称“无遗忘”；应单独报告早期 checkpoint 旧保持曲线 |
| `LATE_HELDOUT_DECAY` | 训练问法/同模板 exact 已饱和并保持满拟合，但独立 held-out 模板 exact 在后期 checkpoint 回落 | 同模板与 held-out 模板并行在固定 checkpoint 评估；记录饱和后两者走势 | L1 Fact Binding v0.1 original：同模板 200 步已 16/16 并保持到 600 步，held-out seed7 3→2、seed13 6→3（seed29 6→7，保留异质性）；L1 行为诊断重建状态复现 original 200→600 held-out 15→12/72、permuted 10→5/72，exact 丢失原值 4 对/置换 7 对 | `data/l1_fact_binding_v0.1/report.json`（v0.1）；`data/l1_fact_binding_v0.1/generation_diagnostic_report.json`（行为诊断） | 与旧知识保持无关；不等同于优化 loss 崩坏或乱码；不是模板泛化成功的证据；不把“行为变化”直接等同于已证实参数漂移 |
| `RAW_BYTES_VS_DECODE_AUDIT` | 区分“合法原始字节被 decoder 错误解码”与“模型自身生成不完整/非法 UTF-8 字节序列” | 对 greedy 输出保存 raw bytes 与解码文本；检查非法 UTF-8、U+FFFD、EOS、max_new 上限与特殊 token | **状态：已执行**。全部 480 行输出 EOS、无 max_new 截断、无 256/257 特殊 token；68 个解码异常行 raw bytes 本身非法 UTF-8（如 `35e5b9`），不支持 decoder 对合法字节的错误转换；发现模型直接生成不合法 UTF-8 后 EOS | `data/l1_fact_binding_v0.1/generation_diagnostic_report.json`（v0.1 行为诊断） | 不得写成 tokenizer/decoder 实现 bug；字节级自回归模型中间字节本来可能不构成完整 UTF-8；raw bytes 异常不等于答案正确或事实绑定成立 |
| `INSPECT_LATE_TRAINING_COMPETITION_PARAMETER_DRIFT` | 训练问法已饱和但后期 held-out 行为变化；参数漂移/训练竞争只是待检验解释，不是已证实机制 | 固定 checkpoint 对比训练/独立模板 exact，并统计逐 fact×seed×模板的 exact 丢失/获得与 teacher-forced loss 变化 | **状态：已触发，机制未确认**。训练问法始终 48/48；original held-out 15/72→12/72、permuted 10/72→5/72；exact 丢失原值 4 对/置换 7 对，获得 1/2 对；teacher-forced mean loss 上升≥0.5 共 3 对；original seed29 反向 6→7 | `data/l1_fact_binding_v0.1/generation_diagnostic_report.json`（v0.1 行为诊断） | 严格来说目前只证明后期行为变化与局部预测竞争；不得直接下“参数漂移已证实”的定论；需与 `LATE_HELDOUT_DECAY` 分开记录但可关联解释 |

## 工程硬规则（2026-12-22 起）

1. **任何用于形成研究结论的模型状态，必须在实验运行时保存，不得依赖事后确定性重建。** 必须落盘：模型 `state_dict`、初始化状态、优化器状态、使用的随机状态（如 torch/python/numpy）、训练配置与数据指纹（文件 hash 或等价快照）、运行时的 checkpoint 列表。
2. 历史缺失 checkpoint 的重建必须永久标注区别：
   - 原始 checkpoint：未保存；
   - 重建 checkpoint：确定性重放得到；
   - 重建验证：与原报告行为计数一致；
   - 证据性质：状态重建，不是原始权重恢复。
   重建一致性只作行为复现证据，不能冒充原始权重恢复或原始权重审计。
3. L1 Fact Binding Validation v0.1 封存状态：事实绑定门槛**未通过**；行为层诊断**完成**；hidden-state **未授权**；后续结构实验**暂停**。保留所有原始输出与逐位置数据，不再追着弱信号扩大实验。

## 使用约定

- 报告结果时至少给出逐 seed 与 checkpoint 曲线；不得只报最终均值掩盖早期漂移/后期回落。
- `EARLY_KNOWLEDGE_DRIFT` 与 `NOISE_INDUCED_CATASTROPHIC_FORGETTING` 使用不同实验阶段、不同探针与不同指标列，不能合成一个“遗忘分数”。
- 新现象先在本文件登记定义与探针，再进入跨版本比较。