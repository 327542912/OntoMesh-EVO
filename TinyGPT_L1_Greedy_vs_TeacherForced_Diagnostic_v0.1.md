# Tiny GPT L1 Greedy vs Teacher-forced 行为诊断 v0.1

状态：**BEHAVIORAL_DIAGNOSTIC_COMPLETE**；只做行为层诊断，**不进入 hidden-state、不扩模型、不搜索超参数、不改训练配置**。  
参数规模：`149,184`（`d_model=64 / n_layers=2 / n_heads=4 / ffn_dim=128 / max_seq_len=1024`，`byte_149k` 真实参数量），`lr=1e-3`，seeds `7/13/29`，checkpoint `200/600`，`original/permuted` 对照，训练问法 2 个 + 独立模板 3 个。

## 0. 先披露 checkpoint 来源

原始 L1 Fact Binding Validation v0.1 的 `data/l1_fact_binding_v0.1/` 只留下了 `preregistration.json` 和 `report.json`，**没有保存 `.pt` 权重文件**。

本轮没有重新搜索超参数或改变训练配置，而是用 `training/l1_fact_binding.py` 的相同路径做确定性重放：

- 同一 `make_model(CONFIGS["149k"], seed)`、同一数据顺序、同一 `torch.manual_seed(seed+100)` 与 `random.Random(seed+100)`、同一 `AdamW(lr=1e-3, weight_decay=0.01)`、同一 600 步/batch=4/clip=1.0；
- 在 step 200 与 step 600 取 `state_dict`；
- **使用前逐一核对** 12 个重建 checkpoint 的 `train_passed` / `heldout_passed` 与 v0.1 `report.json` 的 checkpoint 记录完全一致；全部一致后才用于诊断；
- 重建的 12 个 `.pt` 已保存至 `data/l1_fact_binding_v0.1/checkpoints/`。

这一步是**状态重建**，不是新训练实验；原 v0.1 未落盘 `.pt` 是本轮必须明示的实验记录缺口。

永久保留的区别：

- **原始 checkpoint**：未保存。
- **重建 checkpoint**：确定性重放得到（12 个 state_dict，保存于 `data/l1_fact_binding_v0.1/checkpoints/`）。
- **重建验证**：与原报告 12/12 行为计数一致。
- **证据性质**：状态重建，不是原始权重恢复；只作行为复现一致性证据，不能冒充原始权重审计。

今后实验工程硬规则（已写入 `research_metrics_registry.md`）：任何用于形成研究结论的模型状态必须在实验运行时保存，不得依赖事后确定性重建；必须同时保存模型 state_dict、初始化状态、优化器状态、随机状态、训练配置与数据指纹。

## 1. 输入与判定定义

### 1.1 输入

- 模型状态：`original/permuted × seeds 7/13/29 × steps 200/600` = 12 个状态；
- 每个状态运行 40 条输入：训练问法 16 条（8 事实 × 2 模板）+ 独立测试模板 24 条（8 事实 × 3 模板）；
- 共 480 条逐“事实 × seed × 模板 × checkpoint”记录，保存在完整报告 `rows` 中。

### 1.2 Teacher-forced 定义

- 目标序列：`expected_answer 的原始 UTF-8 bytes + EOS_ID(258)`；
- **明确排除 prompt loss**：只取答案起始目标到 EOS 的目标位置；
- 逐位置输出每个答案 token/byte 的 CE loss、预测 token、目标概率、top-1 是否正确；
- 同时保存：
  - `mean_answer_loss_all_tokens`：答案字节 + EOS 的平均 CE；
  - `mean_answer_loss_bytes_only`：仅答案字节、不含 EOS 的平均 CE；
  - `eos_loss`：仅 EOS 位置的 CE；
  - 逐位置 `per_position`：不是一个全序列均值。
- 预注册判定（运行前写入 `generation_diagnostic_preregistration.json`）：
  - `TF_LOW`: `mean_answer_loss_all_tokens <= 0.50` 且 `answer_top1_accuracy >= 0.90`；
  - `TF_HIGH`: `mean_answer_loss_all_tokens >= 1.50` 或 `answer_top1_accuracy <= 0.50`；
  - 其余 `TF_MIDDLE`。
- 低 teacher-forced loss 只表示给定正确前缀后答案 token 容易被预测，**不自动证明存在可迁移事实表示**。

### 1.3 Greedy 与错误分类

- Greedy 与 v0.1 的 `generate_text` 同路径：逐 token argmax、最多 64 token、遇 EOS 停；`raw_bytes` 只收集 `0..255` byte token，再用 `errors="replace"` 解码，以便把原始字节异常与解码文本异常分开；
- 逐条记录：期望答案原始 bytes、greedy 原始 bytes/hex/解码文本、首个不匹配字节、EOS 是否输出、是否达到 max_new、是否出现 256/257 特殊 token、异常重复、与其他事实答案串的碰撞；
- 六类多标签（可同时命中）：`WRONG_VALUE`、`TRUNCATED_ANSWER`、`BYTE_OR_DECODE_ERROR`、`REPETITION`、`CROSS_FACT_COLLISION`、`OTHER`；
- 额外后验标记 `SUBSEQUENCE_PARTIAL`：规范化输出是规范化期望答案的真子序列（用于捕获 `3作日` vs `3个工作日` 这类**缺中间字节、但不是严格前缀**的情况），不改变六类 primary 标签；
- `CROSS_FACT_COLLISION` 分别记录：
  1. `matching_expected_value_facts`：输出等于另一事实的**完整期望答案值**；
  2. `same_greedy_other_facts_same_template`：输出与同模板下另一事实的 greedy 输出完全相同；
  3. `same_greedy_other_facts_any_template`：与另一事实任意模板的 greedy 输出相同。

## 2. 结果

### 2.1 重建校验与 exact 计数

12 个重建 checkpoint 全部与 v0.1 report 记录一致；训练模板每个 seed 的 checkpoint 均为 `16/16`。

| seed | original step200 | original step600 | permuted step200 | permuted step600 |
|---|---:|---:|---:|---:|
| 7 | 3/24 | 2/24 | 4/24 | 1/24 |
| 13 | 6/24 | 3/24 | 4/24 | 1/24 |
| 29 | 6/24 | 7/24 | 2/24 | 3/24 |
| **合计** | **15/72** | **12/72** | **10/72** | **5/72** |

和 v0.1 一致：original 在 600 步的 held-out 仍只有 `12/72 = 16.67%`，permuted `5/72 = 6.94%`；训练拟合远高于独立模板。

### 2.2 Teacher-forced 总体结果

| tag / checkpoint | 训练 exact | held-out exact | held-out errors | 训练 mean loss | held-out mean loss | held-out top1 acc | 错误桶 TF_LOW/MIDDLE/HIGH |
|---|---:|---:|---:|---:|---:|---:|---|
| original / 200 | 48/48 | 15/72 | 57 | 0.0634 | 0.5472 | 0.8409 | 12 / 42 / 3 |
| original / 600 | 48/48 | 12/72 | 60 | 0.0046 | 0.5452 | 0.8420 | 12 / 46 / 2 |
| permuted / 200 | 48/48 | 10/72 | 62 | 0.0721 | 0.6186 | 0.8121 | 7 / 52 / 3 |
| permuted / 600 | 48/48 | 5/72 | 67 | 0.0046 | 0.6247 | 0.8086 | 8 / 56 / 3 |

关键点：**不能只看均值**。把 4 个 held-out split 的错误行合并（246 行）：

- `mean_answer_loss_all_tokens` 中位数 `0.613`，但 `max_position_loss` 中位数 `2.974`；
- `234/246` 错误行的最大位置 CE `>= 1.0`；
- `162/246` 错误行的最大 CE 位置**恰好等于首个不匹配字节**；`178/246` 在其前后 1 个字节内，`181/246` 在 2 个字节内；
- 也就是说，很多错误并非“整个答案序列都学不会”，而是**一个或少数几个字节位置的 next-byte 决策失败**。均值被其余极低 CE 的字节稀释后会误导。

### 2.3 典型样本：故障点在哪里

#### A. 单个字节分支导致缺字/串形（original seed13 step600）

- `F2 = 3个工作日`，3 个 held-out 模板全部输出 `3作日`（raw hex `33e4bd9ce697a5`）；
- 期望 bytes 为 `33 e4 b8 aa e5 b7 a5 e4 bd 9c e6 97 a5`；
- 首个不匹配在字节 2：期望 `b8`，greedy 在该处转向 `bd`，把 `作` 的 `e4 bd 9c` 拼出来，跳过中间 `个工`，再续上 `日`；
- teacher-forced 逐位置：除位置 2 的 CE `0.929` 外，其余字节 CE 多在 `0.003–0.048`，EOS loss `0.040`；mean 被稀释为 `0.089`；
- 即：**强制前缀正确时，后面几乎整条字节链都能以极高概率续对；greedy 在一个共享 UTF-8 前导字节 `e4` 后的第二个字节上选错分支**。这不是解码器 bug，而是生成时的局部 next-byte 分支问题。

`F3 = 5个工作日` 同类：输出 `5作日`，位置 2 `b8` 的 CE `1.558`，其余极低；`F6 = 签收日` 输出 `签日`，位置 4 `94` 的 CE `3.701`，其余极低。这些都是 `SUBSEQUENCE_PARTIAL`，按“严格前缀”定义**不命中** `TRUNCATED_ANSWER`。

#### B. 跨事实共用输出串，不是局部缺字（original seed13 step600 N2）

- `N2 = 9点至18点` 的 3 个 held-out 模板都输出 `3作日`（与 F2 相同，`same_greedy_other_facts_same_template=['F2']`）；
- 对 N2 自身期望答案做 teacher-forced：位置 0 字节 `9` 的 CE `2.498`（greedy 位置 0 预测 `3`），位置 4 `至` 的 CE `6.129`，EOS loss `5.046`；
- 这不是“只差一个尾部字节”，而是**用另一事实的错误输出串覆盖了 N2 的答案选择**，属于事实/答案竞争与跨事实碰撞，不是单纯生成截断。

#### C. 原始字节不完整 UTF-8

例如 original seed7 step200 F3 heldout1 输出 raw hex `35e5b9`（`5` + 0xE5 0xB9，缺第 3 个字节），解码为 `5`；EOS 在输出这 3 个字节后立即出现。该行同时是原始字节无效 UTF-8，且不是完整答案。

### 2.4 六类多标签分类结果

表内为 held-out 错误行计数；多标签允许同一行计入多类，因此各类之和可大于错误行数。

| tag / step | 错误行 | WRONG_VALUE | TRUNCATED_ANSWER | BYTE_OR_DECODE_ERROR | REPETITION | CROSS_FACT_COLLISION | OTHER | SUBSEQUENCE_PARTIAL（额外） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original / 200 | 57 | 17 | 8 | 12 | 0 | 34 | 7 | 13 |
| original / 600 | 60 | 12 | 7 | 9 | 0 | 37 | 10 | 19 |
| permuted / 200 | 62 | 10 | 1 | 21 | 0 | 49 | 5 | 7 |
| permuted / 600 | 67 | 12 | 1 | 26 | 0 | 53 | 6 | 8 |

- 严格字节前缀 `TRUNCATED_ANSWER` 在 600 步 original 只有 7 行（permuted 1 行）；若把 `SUBSEQUENCE_PARTIAL` 也视为不完整生成，original 600 有 `23/60 = 38.33%` 错误行，permuted 600 `9/67 = 13.43%`；
- `CROSS_FACT_COLLISION` 是最大的错误标签，但必须拆开看，避免把“同模板内多个事实吐出相同碎片串”误称为“完整答案串号”：

| tag / step（错误行） | 任一碰撞 | 命中另一事实完整期望值 | 同模板另一事实 greedy 同串 | 任意模板另一事实 greedy 同串 |
|---|---:|---:|---:|---:|
| original / 200 | 34 | 9 | 32 | 34 |
| original / 600 | 37 | 4 | 37 | 37 |
| permuted / 200 | 49 | 5 | 48 | 49 |
| permuted / 600 | 53 | 6 | 46 | 52 |

这说明：
- 确实存在**完整错值串号**（如 original seed29 step200 F2 输出 F4 的正确值 `30天`，同时命中 `WRONG_VALUE` 与 `CROSS_FACT_COLLISION`）；
- 更大一部分碰撞来自多个事实**共用同一 greedy 输出串**（如大量事实都输出 `18点` 或 `签日`/`3作日` 等碎片），属于共享输出吸引子/条件区分失败，不等于完整学到了另一事实的答案。

### 2.5 原始 bytes、EOS 与解码检查

- 全部 480 行 greedy 都输出了 EOS；没有一行达到 `max_new_tokens=64`；
- 没有任何一行生成 `PAD=256` 或 `BOS=257` 特殊 token；
- 所有 `BYTE_OR_DECODE_ERROR` 行（合计 68 行）都是**原始 bytes 本身不是合法 UTF-8**，解码文本中的 `` 是 `errors="replace"` 对原始坏字节的忠实表现；
- 因此**不支持“tokenizer/decoder 实现造成文本异常”这一分支**；问题发生在模型自己结束于不完整多字节序列或坏字节分支之后立即输出 EOS。

### 2.6 同一事实 3 个独立模板完全同串的稳定错误输出

所有 tag/seed/step 中共有 7 个“事实×状态”在 3 个独立模板上规范化输出完全相同且不是正确答案：

| tag / step / seed | fact | 稳定输出 | 是否为另一事实完整期望值 |
|---|---|---|---|
| original / 200 / seed13 | F6 | `签日` | 否 |
| original / 200 / seed13 | N2 | `3作日` | 否（但与 F2 同串） |
| original / 200 / seed29 | F2 | `30天` | 是（F4 的值） |
| original / 600 / seed13 | F2 | `3作日` | 否（但与 N2 同串） |
| original / 600 / seed13 | F3 | `5作日` | 否 |
| original / 600 / seed13 | F6 | `签日` | 否 |
| original / 600 / seed13 | N2 | `3作日` | 否（但与 F2 同串） |

这证明模型存在**按 ID/模板稳定触发的固定输出片段**，但这些片段缺字节、串形或跨事实共用，不能算作事实绑定成功。

### 2.7 200 → 600 的变化

- original held-out exact `15/72 → 12/72`，permuted `10/72 → 5/72`；
- 按 `fact×seed×模板` 配对（每 tag 72 对）：
  - original：exact 丢失 4 对、获得 1 对、两端都正确 11 对、两端都错 56 对；teacher-forced mean loss 上升 `>=0.5` 的有 1 对；
  - permuted：exact 丢失 7 对、获得 2 对、两端都正确 3 对、两端都错 60 对；teacher-forced mean loss 上升 `>=0.5` 的有 2 对；
- 训练集仍为 48/48 且 mean loss 从 `0.063/0.072` 降到 `0.0046`；held-out 同时出现“失去部分正确项”和少量改善（如 original seed29 `6→7`），保留 seed 异质性；
- 不能把 200→600 简化成单一机制的单调遗忘，但确实支持继续检查**训练后期目标竞争/参数漂移**；先登记为行为观察，不升级为已证实机制。

## 3. 对预先给定诊断分支的逐项回答

| 诊断表分支 | 本轮观测 | 判断 |
|---|---|---|
| teacher-forced loss 低 + greedy 大量截断 → 查答案生成/EOS/解码/输出 span | 严格预注册阈值下，错误行中 TF_LOW 占比仅 11.3%–21.1%，partial/truncated 占比 12.9%–38.3%，所以预定组合条件未触发；但逐位置 CE 显示 162/246 错误行的最大 CE 恰在首个不匹配字节，F2/F3/F6 是单字节分支后尾链几乎全对；全部 EOS、无特殊 token、无 max_new 截断 | **部分支持，且是最重要的行为证据**：不是解码器实现问题，但答案生成在局部 next-byte 分支/输出 span 上失败；不能只看均值 |
| teacher-forced loss 高 + greedy 稳定错值 → 查训练目标与 ID→value 绑定 | 错误行中 TF_HIGH 仅 2–3 行/各 split（3.3%–5.3%）；仅有一例稳定输出另一事实完整期望值（seed29 200 F2 `30天`） | **不支持作为主分支**；不能把失败简单归因于“整个目标序列 forced loss 高” |
| teacher-forced loss 低 + 稳定输出另一事实值 → 查事实竞争/标签串号/条件区分 | original 600 碰撞 37/60，permuted 600 53/67；但多数是同模板共享 greedy 碎片串，完整命中另一事实期望值只占 4/60 与 6/67；N2 `3作日` 与 F2 同串且对自身期望首字节/EOS loss 高 | **支持存在事实竞争/共享输出吸引子**；但不能把所有碰撞都说成完整标签串号，需区分完整错值与共享碎片串 |
| 原始 bytes 正常但解码文本异常 → 查 tokenizer/decoder 实现 | 所有 68 个解码异常样本的原始 bytes 都不是合法 UTF-8；无特殊 token；解码用 `errors="replace"` 与 raw bytes 一致；所有样本 EOS 正常出现 | **不支持 decoder 实现错误**；原始字节生成阶段就已是不完整/错误多字节序列 |
| 200 步正常、600 步明显退化 → 查训练过程目标竞争和后期参数漂移 | held-out exact original `15→12`、permuted `10→5`；配对 exact 丢失 4 + 7 对；后期 loss 上升≥0.5 共 3 对；训练集始终 48/48 且训练 loss 近零；seed29 original 反而 `6→7` | **支持列为持续检查方向**；存在异质性，不能声称单一机制已证实 |

预注册规则实际触发的 flags 只有：
`RAW_BYTES_VS_DECODE_AUDIT` 与 `INSPECT_LATE_TRAINING_COMPETITION_PARAMETER_DRIFT`。
其余 flag 未触发是因为预注册阈值过严/组合条件未满足；逐位置统计作为额外行为证据记录，不把它伪装成预注册结论。

## 4. 结论边界

1. **能区分的部分**：
   - 可以排除“decoder 把正常 bytes 解坏”这一实现故障：raw bytes 本身就已异常；
   - 对 F2/F3/F6 这类样本，teacher-forced 逐位置显示正确前缀后尾链预测概率很高，失败集中在首个不匹配字节的局部 next-byte 分支，属于答案生成/字节分支行为，而不是整条事实答案都未学；
   - 对 N2 以及大量跨事实共享输出，失败表现为事实条件区分/输出竞争，而不是单纯缺字。
2. **仍不能证明的部分**：
   - 仍不能证明模型学到了稳定、可迁移的 ID→value 表示；
   - teacher-forced 低均值可能只是“除一个分支字节外其余字节容易预测”，不能当作可泛化事实表示证据；
   - 不能确定局部字节分支的根因是输出头校准、字节级表示、训练目标竞争还是参数漂移；这些机制问题本轮不进入 hidden-state，也不靠行为层硬猜。
3. **本轮按要求暂停**：
   - 不扩大模型；
   - 不搜索学习率；
   - 不新增监督格式；
   - 不进入 hidden-state；
   - 不修改 v0.1 冻结测试集与训练配置；
   - 不写真实研究库 `data/ontomesh_evo.db`。

## 5. 产物与复现

- 预注册：`data/l1_fact_binding_v0.1/generation_diagnostic_preregistration.json`
- 完整逐行报告（480 行，含所有 expected/greedy bytes、首个不匹配字节、EOS、重复、碰撞、teacher-forced 逐位置 CE）：`data/l1_fact_binding_v0.1/generation_diagnostic_report.json`（约 2.36 MB）
- 重建并校验的 checkpoint：`data/l1_fact_binding_v0.1/checkpoints/*.pt`（12 个）
- 诊断脚本：`training/l1_generation_diagnostic.py`
- 测试：`tests/test_l1_generation_diagnostic.py`（5 项）
- 运行命令：
  `python3 -m training.l1_generation_diagnostic`
- 本轮计算耗时约 45 秒，峰值 RSS 约 317 MB；CPU-only，无 GPU、无网络依赖。

## 6. 评审后正式封存状态（2026-12-22）

评审结论：本轮是“成功缩小失败解释空间的诊断”，不是证明模型成功的实验；当前最合理决定是封存结果、保留所有原始输出与逐位置数据，不再追着弱信号扩大实验。按评审建议仅更新研究记录，不追加实验。

| 项目 | 冻结状态 |
|---|---|
| L1 Fact Binding Validation v0.1 | 已封存 |
| 事实绑定门槛 | **未通过** |
| 行为层诊断 | **完成** |
| Hidden-state 授权 | **未授权** |
| 后续结构实验 | **暂停** |
| 原始 checkpoint | 未保存 |
| 重建 checkpoint | 12 个（确定性重放） |
| 重建一致性验证 | 12/12 与原报告 exact 计数一致；性质为状态重建，不是原始权重恢复 |
| 验证状态 | 193 tests passed；M5 prep 8/8 PASS；真实研究库 SHA256 `e4a1759b…b2dad` 未变化 |

长期登记状态（已写入 `research_metrics_registry.md`）：

- `RAW_BYTES_VS_DECODE_AUDIT`：**已执行**；未发现 decoder 对合法字节的错误转换；发现模型直接生成不合法 UTF-8 的输出。
- `INSPECT_LATE_TRAINING_COMPETITION_PARAMETER_DRIFT`：**已触发，机制未确认**；目前只证明后期行为变化与局部预测竞争，不把“参数漂移已证实”作为定论。
- 工程硬规则：以后任何用于形成研究结论的模型状态必须在实验运行时保存（模型 state_dict、初始化状态、优化器状态、随机状态、训练配置与数据指纹），不得依赖事后确定性重建。

研究路线边界：Tiny GPT 的参数学习失败不阻塞 OntoMesh EVO 的认知记忆工程；外部记忆、证据追溯、冲突识别与版本修订有独立工程价值，可独立继续维护。