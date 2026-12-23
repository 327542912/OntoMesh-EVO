# B 阶段 · 本地部署准备报告 v0.1（DEEPSEEK_LOCAL_WEIGHTS，状态：BLOCKED_GPU）

- 日期：2026-12-22
- 路线：ADR-004 暂定 `DEEPSEEK_LOCAL_WEIGHTS`（用户已否决 `DEEPSEEK_API`；不配置 `DEEPSEEK_API_KEY`）
- 阶段状态：**BLOCKED_GPU（准备完成，等待 GPU 环境）**。本阶段**没有**下载任何权重、**没有**启动任何推理服务、**没有**发起真实 Teacher 调用。
- 选定的是**部署路线**，不是最终 Teacher。最终 Teacher 仍需评测后填 ADR-004 §3。

## 1. 本阶段五项交付（对照 GPT 第六轮任务）

| # | 任务 | 产出 | 状态 |
|---|---|---|---|
| 1 | 5 个候选模型许可/部署核查 | `data/licenses/teacher_license_archive/candidates/`（5 份 LICENSE 原文 + README/config + sha256sum.txt）→ 结构化目录 `data/teacher_eval/candidate_models_v0.1.json` | ✅ |
| 2 | `LocalTeacherAdapter` | `learning/teacher_adapter.py`（`TeacherAdapter` 抽象 + `LocalTeacherAdapter`）；`learning/teacher_runner.py` 新增 `adapter=` 参数 | ✅ |
| 3 | GPU 环境门禁 | `learning/gpu_gate.py`（探测 + 检查 + 硬门禁）；`scripts/gpu_env_check.py`；真实入口 `scripts/run_local_teacher_benchmark.py` 先过门禁 | ✅ |
| 4 | 验收测试 | 原 69 项全过 + 新增 27 项 = **96 passed**（`tests/test_teacher_adapter.py`、`tests/test_gpu_gate.py`） | ✅ |
| 5 | 部署准备报告 + 硬件需求矩阵 | 本文件 + `data/teacher_eval/硬件需求矩阵_v0.1.md` | ✅ |

不改动冻结 benchmark：`questions.json sha256 = ca997f26…1e1bd07`，`manifest.json sha256 = 916b79cd…876c8b`，冻结目录 verify 通过（见 §5）。

## 2. 候选模型核查结果（未下载权重，全部来自 HuggingFace 官方 API + raw 文件）

5 个仓库 `cardData.license` 均为 `mit`；5 份 LICENSE 原文 SHA256 完全相同：`1c8f573e830ca9b3ebfeb7ace1823146e22b66f99ee223840e7637c9e745e1c7`（同一份 MIT 文本，但各自独立存档、独立适用，不可从 R1 延伸到其他版本）。

| 候选（repo） | revision (短) | 基础模型 / 基础许可 | 参数 / 权重格式 | 权重实测 | 上下文 | 24 题筛选适用 |
|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | 916b56a4 | Qwen2.5-Math-7B（Apache-2.0） | 7B dense / safetensors bf16 2 shards | 15.2 GB | 131072 | ✅ 首选入门 |
| DeepSeek-R1-Distill-Qwen-14B | 1df85071 | Qwen2.5-14B（Apache-2.0） | 14B dense / bf16 4 shards | 29.5 GB | 131072 | ✅ 备选 |
| DeepSeek-R1-Distill-Qwen-32B | 711ad2ea | Qwen2.5-32B（Apache-2.0） | 32B dense / bf16 8 shards | 65.5 GB | 131072 | ✅ 备选（需 80GB 级单卡或张量并行） |
| DeepSeek-R1（完整版） | 56d4cbbb | DeepSeek-V3-Base | 671B 总参 / 37B 激活 MoE，61 层，256 路由专家(8 激活) / FP8 e4m3 block 128×128，163 shards | 688.6 GB | 128000 | ❌ 需 8×H200 141GB 级（≥800GB 显存） |
| DeepSeek-V3-0324 | e9b33add | DeepSeek-V3（0324 更新） | MoE ~685B 级，61 层，256 路由专家(8 激活) / FP8，163 shards | 688.6 GB | 163840 | ❌ 同上 |

要点：
- **R1 / V3-0324 完整版是 688.6GB 的 FP8 权重、671B/685B 级 MoE**，至少 8 卡 80GB 以上（且 8×80GB 实测合计约 637GB 仍装不下，必须 8×H200 141GB≈1.1TB 或更多卡）；不适合 24 题筛选。
- **三个 R1-Distill 是独立候选模型**（基于 Qwen2.5 系列，MIT 仓库 + Apache-2.0 底座），它们的评测分数**不能当作完整 R1 的分数**。
- 已知风险（不改基准）：官方 R1 推荐 temperature 0.5–0.7、避免 system prompt、强制 `<think>` 开头；冻结基准含 system 消息且 temperature=0。本阶段不改 benchmark，仅把差异记入风险，评测报告中注明。
- 所有显存/内存/磁盘数字除 `weights_gb` 外均为工程估算，不是官方硬性要求；实际以门禁实测为准。
- 第三方 4-bit/8-bit 量化件（AWQ/GPTQ/GGUF）属衍生权重，需另记来源与哈希；本审计**未核**任何第三方量化件；目录中的 `4bit_est` 只是按 bf16 权重的 1/4 做的容量估算。

## 3. 代码交付说明

### 3.1 `learning/teacher_adapter.py`
- `TeacherAdapter` 抽象：`identity()`、`call(messages, *, temperature, max_tokens, top_p, seed, timeout)`、`close()`。
- `LocalTeacherAdapter(model_path, revision="", backend="vllm", base_url="http://127.0.0.1:8000/v1", served_model_name=None, quantization="bf16", allow_private_network=False)`：
  - 支持后端：`vllm` / `sglang` / `llamacpp_server` / `openai_compatible_local`（统一走 OpenAI 兼容 `POST {base_url}/chat/completions`，不 import torch、不加载权重、不下载任何文件）。
  - **安全边界**：拒绝非本机/非私网地址（`https://api.deepseek.com/v1`、公网 IP 一律 `ValueError`；私网另一台机器需显式 `allow_private_network=True`）。
  - **不依赖 API Key**：不读取任何环境变量；本地服务如检查 Authorization，仅发送固定占位 `Bearer local-no-key`（测试用 `DEEPSEEK_API_KEY=sk-should-never-be-used` 验证绝不会被带出）。
  - `identity()` 返回 `adapter_id/backend/model_path/revision/served_model_name/quantization/base_url/api_key_required/allow_private_network`。
  - `call()` 返回与 `call_chat_completion` 同构的 `{http_status, raw_body, parsed, latency_ms, error}`；超时 / 连接拒绝 / HTTP 4xx/5xx 都**不抛异常**，写入 `error` 由 runner 逐条留档并可重试。
  - `revision` 为空时 identity 明确标 `"未记录（下载/部署时必须填写 revision/commit）"`；真实入口脚本强制 `--revision`。

### 3.2 `learning/teacher_runner.py` 改造
- `run_benchmark(..., adapter=None)`：传 adapter 时忽略 api_key，用 `adapter.call(it["messages"], …)`，`model` 缺省取 `served_model_name`，`model_version` 缺省取 `adapter.revision`；未传 adapter 时保留原 HTTP 直连并要求 `base_url/model/api_key`。
- `run_manifest.json` 新增 `adapter`（完整 identity）；`api_key_source` 为 `none（LocalTeacherAdapter 不读取任何 API key 环境变量）`；`run_id` 目录已存在仍拒绝覆盖；`raw_responses.jsonl` 仍逐条 append-only 并记录 `response_model` / `finish_reason`；finalize 仍写 `raw_sha256` + 0444 只读归档副本。
- dry-run 返回增加 `network_called: false`、`weights_downloaded: false`、`adapter`，不创建运行目录、不写文件。

### 3.3 GPU 环境门禁 `learning/gpu_gate.py` + `scripts/gpu_env_check.py`
- 探测：`nvidia-smi`（型号/显存 MiB/数量/compute_cap）、系统内存、目标路径磁盘剩余、Python、torch 版本与 `torch.cuda.is_available()`、vllm / sglang / llama_cpp / transformers 版本。
- 检查（对照 `candidate_models_v0.1.json` 的 `min_deploy`）：GPU 数量、合计显存（+1GB 容差，80GB 卡实测 79.6GiB）、系统内存、磁盘、指定 backend 是否安装、torch 是否 CUDA 可用；逐条给出中文原因。
- `require_model_ready()` 不满足即抛 `GpuEnvironmentError(reasons)`；`scripts/run_local_teacher_benchmark.py` 先过门禁 → 失败退出码 2、打印原因、**不创建运行目录、不联网**；通过后缺省 dry-run，只有显式 `--confirm-real-run` 才真正调用，且必须提供 `--revision`。

### 3.4 当前主机门禁实测（`python3 scripts/gpu_env_check.py`，exit 1）
- GPU 数量 0；`nvidia-smi 不存在`；系统内存 3.94 GB；torch `2.15.0+cpu`、`cuda=False`；vllm/sglang/llama_cpp 未安装；磁盘剩余 10171.7 GB。
- 5 个候选全部 `REJECT`。例：7B@bf16 估算需 ≥1 卡 / 合计显存 ≥24 GB / 内存 ≥16 GB / 磁盘 ≥30 GB，实测原因：`未检测到 NVIDIA GPU`、`显存不足：0.0 GB < 24 GB`、`系统内存不足：3.94 GB < 16 GB`。

## 4. 验收测试（96 passed = 69 基线 + 27 新增）

`tests/test_teacher_adapter.py`（15 项）：
- 抽象继承；拒绝公网 URL；私网需显式放行；`model_path` 必填；`identity()` 记录 model_path/revision/backend 且不含任何 api key；
- 成功调用元数据（response model / finish_reason / latency / raw_body）；HTTP 500 留档不抛；超时留档（<0.7s 返回）；连接拒绝留档；不读取 `DEEPSEEK_API_KEY`（服务端实际收到 `Bearer local-no-key`）；
- runner dry-run 无副作用（不建目录不写文件，manifest 含 adapter identity、`api_key_source` 以 `none` 开头）；runner + adapter 端到端 24 题全 ok，manifest 记录 revision/backend/model_path/teacher_id，raw 记录 `response_model` 与 `finish_reason`，questions sha256 未变；失败调用 24 条 error 全留档；已存在目录仍拒绝；无 adapter 时缺字段报错。

`tests/test_gpu_gate.py`（12 项）：
- 本机实测 5 候选全拒绝且含 GPU/内存原因；7B 拒绝含显存/内存/无 GPU 三条原因；`require_model_ready` 抛 `GpuEnvironmentError`；
- 模拟 8×H100 80GB 过 7B@bf16；单卡 24GB 过 7B@bf16、不过 14B@bf16、过 14B@4bit 估算；32B@bf16 需 80GB 单卡；完整 R1@fp8 需 ≥8 卡且 ≥800GB 显存（8×80GB 也拒绝，8×H200 141GB 通过），V3-0324 同理；
- RAM/磁盘不足原因；CPU 版 torch / 缺 vllm / 缺 torch 原因；未知模型与不支持精度；CLI `--json` 退出码 1 且 5 条 REJECT；`run_local_teacher_benchmark.py` 在本机被门禁拒绝（exit 2、不建目录）。

## 5. 未改动冻结资产的验证
- `scripts/preflight_teacher_run.py --route local --model DeepSeek-R1-Distill-Qwen-7B --model-version "rev:待GPU到位后填" --base-url http://127.0.0.1:8000/v1` → **12/12 通过**（纯制品级检查，未推理）。
- `questions.json sha256 = ca997f26b72476a9c8c1ec0eb0f8fb6515c81e6fc2dc7c072418aebe17e1bd07`；`manifest.json sha256 = 916b79cdebaba3b68add7a2e326d1f9d3cf50d39ee1619ad1adbd66e87876c8b`，与冻结时一致。
- 未下载任何完整权重（`/tmp/hf_audit` 仅含 LICENSE/README/config 等小文件并已归档至 `data/licenses/teacher_license_archive/candidates/`）。

## 6. 当前阻塞与恢复条件
- **状态：BLOCKED_GPU**。阻塞原因：本机无 NVIDIA GPU、内存 3.94GB、仅 CPU 版 torch、无推理框架。
- **恢复条件**（全部满足才解阻）：
  1. 获得可用 GPU 环境（自有或租用，见 `硬件需求矩阵_v0.1.md`）；
  2. 在 GPU 机器上下载所选权重前**重新核对并归档该仓库 revision 的 LICENSE 原文**（SHA256 写入候选目录/ADR-004）；
  3. 记录权重文件列表/commit/量化方式（如用第三方量化件，另记来源与哈希）；
  4. `scripts/preflight_teacher_run.py --route local --model … --model-version … --base-url …` 12/12 PASS；
  5. `scripts/gpu_env_check.py --model … --precision … --backend …` PASS；
  6. 跑第一个候选 Teacher 的 24 题（建议 7B@bf16 单卡 24GB 起步，或 14B@bf16 40–48GB）→ blind_package 盲评双评分 → 冻结 `teacher-comparison-report-v0.1.md` → 回填 ADR-004 §3 最终选型。

## 7. 需要用户确认的三件事（GPT 第六轮提问）
1. **GPU 获取方式**：自有 / 租用 / 暂不准备（先保持 `LocalTeacherAdapter` 就绪，待在 CPU 上继续其他工作）。当前环境无 GPU，未选择。
2. **预算**：还没确定 / 低成本（仅跑 24 题：单卡 24GB 租用小时级即可）/ 中等（40–80GB 级）/ 灵活。当前未确定；未核实任何平台实时价格。
3. **数据隐私**：用户已拍板「数据不出自控机器」（因此否决官方 API），对应选项「必须留在自控机器」；若未来租用 GPU 云主机，云主机即推理自控环境，但仍需确认云厂商是否留存/访问磁盘数据，以及是否接受。