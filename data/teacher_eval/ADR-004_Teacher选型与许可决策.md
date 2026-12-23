# ADR-004：Teacher 选型与许可决策（B 阶段）

> 状态：**`BLOCKED_GPU` —— 路线已拍板 `DEEPSEEK_LOCAL_WEIGHTS`（暂定）；B 阶段本地部署准备已完成（候选许可核查、LocalTeacherAdapter、GPU 门禁、96 项测试、部署准备报告、硬件需求矩阵），尚未下载权重、尚未启动任何推理。** `DEEPSEEK_API` 已否决，不配置 API key。待获得 GPU 环境、重核仓库 LICENSE、过门禁与 preflight 后，再跑第一个 Teacher 24 题（GPT 第五轮明确要求：不能把某个模型版本的 MIT 许可延伸到其他版本，也不能把 API 服务协议延伸到本地权重）。
> 依据：`data/licenses/teacher_license_archive/deepseek.md`（官方原文归档 + sha256）、`B阶段_Teacher对照评测方案_v1.0.md`。

## 1. 两条独立路线

| 决策 ID | 路线 | 许可依据（原文证据） | 数据保密边界 | 现实条件 | 状态 |
|---|---|---|---|---|---|
| `DEEPSEEK_API` | 官方 API 正常调用 | 《DeepSeek 开放平台服务协议》（更新 2026-04-22 / 生效 2026-04-29）4.2(3)：输入/输出可用于「训练其他模型（如模型蒸馏）」 | ⚠️ 开放平台隐私政策（生效 2026-11-11）称平台可在加密/去标识化后将输入与输出用于改进自身模型——**许可允许蒸馏 ≠ 数据保密**；未公开实验记录会经手第三方 | 需要 `DEEPSEEK_API_KEY`（当前环境未配置）；按量计费，成本调用时记账 | **已否决（用户 2026-12-22：不接受第三方数据使用风险）**——不配置 API key、不启用 |
| `DEEPSEEK_LOCAL_WEIGHTS` | 本地/自有 GPU 部署开放权重 | 具体仓库 LICENSE：官方公告 R1（2025-01-20）、V3-0324（2025-03-25）为 MIT；**其他版本（含原版 V3 2024-12）未核实，必须单独存档该仓库 LICENSE 后再用** | 数据不出本机（仅受本机/租用机器的运维边界约束） | 当前 `vm` 为 2 核 CPU / 4GB 内存 / 无 GPU，**无法本地跑可用的 DeepSeek 级权重**；需自有 GPU 或租用 GPU（额外硬件预算） | **已选定（暂定，2026-12-22）**——待 GPU 环境后执行；当前暂不启动真实推理 |

## 2. 用户决策（2026-12-22 已记录）

- 当前选定路线：DEEPSEEK_LOCAL_WEIGHTS（暂定）
- 决策日期：2026-12-22
- 决策人：用户
- 对「未公开实验数据经 DeepSeek 官方 API 处理，接受其隐私政策所述数据使用风险」的答复：☐ 接受（走 API） / ☒ **不接受（走 MIT 权重本地 / 租 GPU）** / ☐ 暂不启动
- 执行状态：**暂不启动真实 Teacher 推理**；当前 2 核 CPU / 4GB 内存 / 无 GPU 不具备运行条件；**不配置 `DEEPSEEK_API_KEY`**。
- 版本约束：只考虑已经核实为 MIT 的具体版本（例如 DeepSeek-R1 或 DeepSeek-V3-0324）；**下载前重新核对对应仓库的 LICENSE 原文并归档**；其他版本/原版 V3 未核实不得使用。
- 保留资产：冻结 benchmark v0.1、runner、盲评工具、前置门禁与 69 项测试结果全部保留冻结，不做改动。
- 下一步（GPU 到位后）：重新核对并归档所选权重仓库 LICENSE → 记录权重文件名/commit/量化方式 → `preflight_teacher_run.py --route local` 全部 PASS → 跑第一个候选 Teacher 的 24 题 → 盲评与双评分 → 冻结 `teacher-comparison-report-v0.1.md`。
- 用户理由（摘要）：OntoMesh EVO 的核心目标是建立独立、可控的认知与学习系统；未公开实验记录是项目长期积累的研究资产，不让其进入第三方平台的数据处理流程；**宁愿晚一点开始，也不愿为尽快得到一组评测分数牺牲研究数据的控制权。**

## 3. 评测结束后的最终选型记录（评测完再填，不预先填写）

| 字段 | 填写内容 |
|---|---|
| 最终 Teacher 型号 |  |
| 模型版本 / 快照（声明 + 服务端返回 `model` 字段） |  |
| 接口 / 部署方式（API endpoint 或权重文件 + 推理框架 + 量化） |  |
| 许可原文证据路径 + sha256 |  |
| 数据权限 / 保密决定 |  |
| 价格 / 成本（API 用量与金额，或 GPU 租用/电费） |  |
| 输出质量摘要（来自 `teacher-comparison-report-v0.1.md`） |  |
| 决定与理由 |  |
| 是否进入小规模蒸馏实验 |  |
| 尚未解决的问题 |  |

## 4. 纪律

1. `DEEPSEEK_API` 与 `DEEPSEEK_LOCAL_WEIGHTS` 是**两个独立决策**：一个通过不代表另一个自动通过；
2. 换模型版本必须重核该版本的许可原文并更新本 ADR；
3. 只有通过独立验证（claim/basis 非空）+ 人工批准的 Teacher 产物才能进入训练语料；
4. 任何真实运行前必须通过 `scripts/preflight_teacher_run.py` 全部检查项。

## 5. B 阶段本地部署准备（2026-12-22，状态：BLOCKED_GPU）

- **所选定的是部署路线，不是最终 Teacher。** 最终 Teacher 仍需 24 题对照评测后填 §3。
- **候选清单（5 个，全部已核 MIT + LICENSE 原文 SHA256 `1c8f573e…5e1c7`）**：`data/teacher_eval/candidate_models_v0.1.json`；原文归档 `data/licenses/teacher_license_archive/candidates/`（含 sha256sum.txt）。
  - 24 题筛选候选（R1-Distill，独立候选，结果不能当完整 R1 分数）：DeepSeek-R1-Distill-Qwen-7B（15.2GB，bf16 需≥24GB 显存）/ 14B（29.5GB，≥40GB）/ 32B（65.5GB，≥80GB 单卡或 tp2）。
  - 完整版（24 题筛选不适用）：DeepSeek-R1 671B、DeepSeek-V3-0324 ~685B，FP8 权重 688.6GB，需 ≥8 卡且合计显存 ≥800GB（8×H200 141GB 级）。
- **代码**：`learning/teacher_adapter.py`（`TeacherAdapter` / `LocalTeacherAdapter`，拒绝公网地址、不读任何 API key、异常/超时留档、identity 记录 model_path/revision/backend）；`learning/teacher_runner.py` 支持 `adapter=`（manifest 记 adapter identity，api_key_source=none）；`learning/gpu_gate.py` + `scripts/gpu_env_check.py`（探测 GPU/显存/内存/磁盘/torch CUDA/框架并按候选 `min_deploy` 给 PASS/REJECT 与原因）；`scripts/run_local_teacher_benchmark.py`（先过门禁，拒绝则 exit 2 且不建目录；缺省 dry-run，需 `--revision` + `--confirm-real-run`）。
- **当前主机门禁实测**：0 GPU、3.94GB 内存、torch 2.15.0+cpu、无 vllm/sglang/llama_cpp → 5 候选全 REJECT（exit 1）。状态 `BLOCKED_GPU`。
- **测试**：69 基线 + 27 新增 = **96 passed**；冻结 benchmark 哈希未变；`preflight_teacher_run.py --route local` 带模型标识参数 12/12 PASS（未推理）。
- **报告**：`data/teacher_eval/B阶段_本地部署准备报告_v0.1.md`、`data/teacher_eval/硬件需求矩阵_v0.1.md`。
- **恢复条件（解阻清单）**：
  1. 获得 GPU 环境（24 题筛选最低可行：单卡 24GB 跑 7B@bf16；见硬件需求矩阵）；
  2. 下载前重核该仓库 revision 的 LICENSE 原文并归档（SHA256 写入候选目录）；
  3. 记录权重文件/commit/量化方式（第三方量化件另记来源与哈希）；
  4. `gpu_env_check.py --model … --precision … --backend …` PASS；
  5. `preflight_teacher_run.py --route local --model … --model-version … --base-url …` 12/12 PASS；
  6. 跑第一个候选 24 题 → blind_package 盲评双评分 → 冻结 `teacher-comparison-report-v0.1.md` → 回填 §3 并更新本 ADR 状态。
- **待用户确认**：GPU 获取方式（自有 / 租用 / 暂不准备）、预算档位（未确定 / 低成本仅 24 题 / 中等 / 灵活）；数据隐私已由用户拍板为「不出自控机器」（若租用云 GPU，需确认云厂商数据留存与访问边界）。
- **已知风险**：官方 R1 推荐 temperature 0.5–0.7、避免 system prompt、强制 `<think>` 起始，与冻结基准（含 system、temperature=0）存在差异，本阶段不改基准，评测报告注明。
