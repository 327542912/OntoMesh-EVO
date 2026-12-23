# student-model-selection-v0.1（M4.1-B2 底座选型决策）

- 状态：**FROZEN（2026-12-22，经离线预检 9/9 PASS）**；仅冻结候选与选型依据，**不授权下载权重、训练、推理或晋级**。审计日期 2026-12-22。
- 冻结前提：`ontomesh-research v0.3.0`（81 样本/15 来源组，export sha256 `adbd957d…e73b90`）不再扩充，pytest 120 passed，Teacher 仍 `BLOCKED_GPU`。
- 证据快照：`data/student_eval/licenses/`（LICENSE/README/config/tokenizer_config/generation_config 原文 + sha256；未下载任何权重）；机器可读结论见 `student-model-selection-v0.1.json`。
- 核查方式：HuggingFace 官方 API `api/models/<repo>?blobs=true` 获取具体 commit、license tag、safetensors 实测参数与文件字节数；raw 文件按该 commit 抓取（不是只看模型家族宣传）。

## 1. 候选清单与许可证证据

| 候选 | 具体 revision | 仓库 LICENSE / 基座 LICENSE | 实测参数（BF16） | 权重体积（单 safetensors） | 架构 / tokenizer | 结论 |
|---|---|---|---|---|---|---|
| **Qwen/Qwen3-0.6B** | `c1899de289a04d12100db370d81485cdf75e47ca` | `apache-2.0`；官方发布无独立 base_model，LICENSE 原文 sha256 `832dd9e0…` | **751,632,384** | **1.50 GB**（1,503,300,328 B） | Qwen3ForCausalLM / Qwen2Tokenizer，chat_template 有，支持 `enable_thinking=False` | **主选** |
| Qwen/Qwen2.5-0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` | `apache-2.0`；base `Qwen/Qwen2.5-0.5B` 亦 `apache-2.0`（LICENSE 同 sha256 `832dd9e0…`，已存 base 原文） | 494,032,768 | 0.99 GB（988,097,824 B） | Qwen2ForCausalLM / Qwen2Tokenizer | 备选（最小资源） |
| Qwen/Qwen2.5-1.5B-Instruct | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `apache-2.0`；base `Qwen/Qwen2.5-1.5B` 亦 `apache-2.0` | 1,543,714,304 | 3.09 GB（3,087,467,144 B） | Qwen2ForCausalLM / Qwen2Tokenizer | 排除（起步资源约 2×） |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` | `mit`（DeepSeek LICENSE sha256 `1c8f573e…`）；base `Qwen/Qwen2.5-Math-1.5B` 为 `apache-2.0` | 1,777,088,000 | 3.55 GB（3,554,214,621 B） | Qwen2ForCausalLM / LlamaTokenizerFast | 排除（数学推理蒸馏+高资源+tokenizer 面不同） |

关键配置：Qwen3-0.6B 28 层、hidden 1024、16 heads/8 KV、vocab 151936、max_position 40960（卡片上下文 32,768）；Qwen2.5-0.5B 24 层、hidden 896；1.5B 系 28 层、hidden 1536。权重文件为零下载，仅读取 HF 元数据与文本文件。

## 2. 选择结论

- **主选 `Qwen/Qwen3-0.6B` @ `c1899de…47ca`**：Apache-2.0 原文已核；752M/1.50GB 属可现实落地的中文预训练小底座；官方支持 100+ 语言并带思考模式硬开关，后续可固定 `enable_thinking=False` 做干净的结构化知识 SFT/评测。它是“正式预训练底座”，不是从零 30M 玩具模型。
- **备选 `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae5576…a775`**：494M/0.99GB，仅在显存/磁盘进一步受限或需更低成本冒烟时启用。
- **排除 Qwen2.5-1.5B-Instruct**：不是许可证问题，而是 1.54B/3.09GB 对 B2 起步训练约 2 倍资源；待 pipeline 与评估站住后再扩规模。
- **排除 DeepSeek-R1-Distill-Qwen-1.5B**：MIT+Apache 许可链可接受，但它是数学推理蒸馏权重、1.78B/3.55GB、长 CoT 倾向，与本项目 81 条事实/纠错/结构化知识样本不匹配，且 tokenizer_class 为 `LlamaTokenizerFast`。

## 3. 中文能力评估方案（仅方案，未执行）

1. 用冻结 v0.3.0 `test 9`（**仅 1 来源组**）做零样本与小样本机械指标：按题型/来源组宏平均、非空率、拒答率；**不得称为跨组泛化证据**。
2. 另建独立来源组的中文探针集（≥30 题，人工编写并冻结，覆盖概念解释、事实纠错、中文指令遵循），与训练集来源组严格隔离。
3. 稳定性：2048/4096 token 输入下截断率、重复率、语言混杂率；Qwen3 `enable_thinking=False/True` 对照并记录输出 token 数与延迟。
4. 两套评分分开报告、不合成单一总分；exact_match 仅作回归门槛，不能替代人工盲评。

## 4. 正式训练数据方案（先冻结，不动数据）

- 数据源：`data/ontomesh-research_v0.3.0.json`（sha256 `adbd957d26f0e1296c8c14ced49e98852ec5c603e3d39920b1e1b8d970e73b90`）。
- 划分纪律：**train 64 仅用于训练；val 8 仅用于 checkpoint 选择/早停；test 9 仅最终一次评估**。不混入、不跨划分调参。
- 方法：Phase 1 优先 **LoRA（r=16–32，target q/k/v/o/gate/up/down，bf16）**；prompt token 不计 loss，仅 assistant answer token 计 loss；Qwen3 固定非思考模式；max_length 先 1024，截断样本必须登记。
- 64 条训练样本只够验证管线与过拟合/遗忘现象，**不足以宣称获得泛化知识**；全参数 SFT 须待 ≥24GB GPU 且数据/独立来源组扩容后另立决策。
- 每次训练登记：base repo+revision+license sha256、数据 export sha256、manifest hash、seed、LoRA/全参配置、checkpoint sha256、评估报告；不允许伪造/合成无证据样本。

## 5. GPU 解阻条件（估算，未实测）

- Student LoRA：单卡 NVIDIA GPU **≥12GB VRAM（16GB 更稳）**、≥16GB RAM、≥12GB 磁盘；需先跑 `gpu_env_check.py` 并用实测峰值显存校准。
- Student 全参数 SFT：单卡 **≥24GB VRAM**、≥32GB RAM、≥20GB 磁盘。
- Teacher 本地对照：仍按 ADR-004 / B 阶段准备，≥24GB VRAM 运行 MIT 本地权重；**当前 BLOCKED_GPU 不变**。
- 当前 2C/4GB/无 GPU：不下载权重、不配置 `DEEPSEEK_API_KEY`、不调用云 API、不启动 Teacher 推理、不把 smoke 结果当蒸馏成功。

## 6. 待用户确认的决策

1. 是否接受主选 `Qwen3-0.6B`（Apache-2.0）与备选 `Qwen2.5-0.5B-Instruct`。
2. 是否同意下一步先编写离线预检脚本（校验 repo/revision/license sha256 与 weight 元数据，不下载权重），等 GPU 到位后按 `gpu_env_check → 中文探针 → v0.3.0 基线评估 → LoRA 训练` 顺序执行。


## 7. 冻结前最终核验（`scripts/student_preflight.py`，2026-12-22）

结果：**9/9 PASS**，报告见 `data/student_eval/student-preflight-v0.1.json`；选型状态由 `DRAFT_FOR_REVIEW` 更新为 **FROZEN**。

| 检查 | 结果 |
|---|---|
| 主/备选 LICENSE、README、config、tokenizer_config 原文 sha256 | PASS（固定 commit `c1899de…` / `7ae5576…`） |
| Transformers 版本 | PASS：当前 `5.24.1` ≥ Qwen3 要求的 `4.51.0` |
| Tokenizer 不得硬编码实现类 | PASS：脚本使用 `AutoTokenizer.from_pretrained(local_snapshot, local_files_only=True, trust_remote_code=False)`；实测解析为 `Qwen2Tokenizer`（记录为观测结果，不写成假设） |
| chat template / 特殊 token / 编解码 | PASS：主备选均能渲染中文消息；eos=`<|im_end|>` id=151645，pad=`<|endoftext|>` id=151643；中文+英文编码解码一致 |
| 未下载权重 | PASS：`data/student_eval/` 下 `.safetensors/.bin/.pt/.pth/.gguf` 为 0；仅保存 tokenizer/config/LICENSE 文本 |
| 显存数字仅作预算估算 | PASS：全部资源数字已标 `estimate_only=true`，受序列长度/batch size/优化器/精度影响，不是保证值 |
| 未微调基线评估 | PASS（门禁已标注）：状态 `NOT_RUN_BLOCKED_GPU`；必须先保存未微调 Qwen3-0.6B 的冻结评估，之后才能讨论 LoRA 增益 |
| 训练授权边界 | PASS：`does_not_grant = [下载权重, 启动 Teacher/Student 推理, 启动训练, 模型晋级, 调用云 API]`；训练需独立授权 + GPU 门禁 + 基线评估 |

说明：用户接受的是**候选与固定 commit/许可证据的选择**；commit/哈希仍属于项目归档证据，尚不能称为用户已独立核验。
