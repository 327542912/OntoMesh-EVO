# OntoMesh-EVO

**一个面向本地单用户、以证据与审计为核心的可信个人助手框架。**

OntoMesh-EVO 不把“模型永远正确”当作前提。它把证据准入、冲突检测、事务提交、会话持久化、模型预检与人工批准做成独立于模型的系统契约，用来阻止长任务中的单步错误沿链条扩散。

> 当前状态：本仓库是**工程框架 + 开源底座适配层**，尚未产出可用的自研 EVO 原生认知模型。默认生产底座为 Qwen3.5-4B Q4_K_M（llama.cpp，本地 CPU 推理），Qwen3-0.6B base 保留为回滚基线。`experimental` 方向的训练代码仅为研究探索，不保证收敛或效果。

## 核心能力

- **只读研究知识库**：schema v7，节点/关系/证据/事件/版本与冲突关系，运行时以只读模式打开。
- **独立产品库**：schema v2，会话、轮次、个人任务、审计事件与知识库物理隔离。
- **回答决策门**：`ANSWERABLE / CONFLICT / NOT_FOUND / INSUFFICIENT_EVIDENCE / NOT_ADMITTED`，冲突与证据不足时由确定性策略拒答，不调用模型臆测。
- **固定基线模型准入**：权重路径 + SHA256 绑定、候选预检、`user:` 主体显式批准；实验 adapter / `NOT_PROMOTED` 模型不可接入生产。
- **本地服务安全壳**：仅绑定 `127.0.0.1`、Bearer Token 校验、请求字段白名单、禁止客户端覆盖模型/owner。
- **备份与恢复**：产品库/研究库快照、SHA256 manifest、核验与安全恢复。
- **可回滚**：默认模型与回滚基线分离；换模型不改知识库与会话。

## 当前模型

| 角色 | 模型 | 后端 | 说明 |
|---|---|---|---|
| 默认生产基线 | `qwen3_5_4b_q4km` | llama.cpp / GGUF Q4_K_M | 本地单用户；2 核 CPU 首轮问答约 50 秒 |
| 回滚基线 | `qwen3_0.6b_base` | HuggingFace / bf16 | 原基线，能力较弱但可回滚 |

模型权重**不随仓库分发**。请从 `unsloth/Qwen3.5-4B-GGUF` 下载 `Qwen3.5-4B-Q4_K_M.gguf` 到 `models/qwen3.5-4b-gguf/`，并核对 SHA256：

```
00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4
```

## 快速开始

```bash
# 1. 基础测试（580 项）
python3 -m pytest -q

# 2. 准备本地 4B 权重并安装 llama.cpp 推理后端
#    下载 Qwen3.5-4B-Q4_K_M.gguf 到 models/qwen3.5-4b-gguf/
pip install llama-cpp-python==0.3.38

# 3. 启动本地单用户服务（仅 127.0.0.1）
export ONTOMESH_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
python3 scripts/m8_serve.py --port 8765

# 4. 健康检查与问答
curl -s http://127.0.0.1:8765/health
curl -s -X POST http://127.0.0.1:8765/v1/chat \
  -H "Authorization: Bearer $ONTOMESH_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"热启动继续训练（+8000 步）可继续降低验证损失"}'

# 5. 临时回滚 0.6B
python3 scripts/m8_serve.py --port 8765 --model-id qwen3_0.6b_base
```

> 本仓库不包含可直接启动的演示数据库；首次使用可按 `docs/development_history.md` 中的脚本初始化研究库与产品库，或使用自己的数据。

## 仓库结构

```
assistant/       运行时、检索上下文、回答与拒答策略
audit/           审计事件、哈希链与恢复检查
cognitive/       节点/关系/结构管理、会话存储、只读读取端口
core/            配置与类型
deployment/      模型准入、网关、运行时桥、本地 HTTP 服务、备份恢复
memory/          SQLite 研究库与独立产品库仓储
model/           ModelAdapter：Echo / HuggingFace / LlamaCpp / OntoMesh 占位
training/        Qwen 探针、LoRA、SFT 与实验评估代码
scripts/         初始化、预检、训练、备份、服务与试运行入口
tests/           契约测试（当前 580 passed）
docs/            完整开发记录、M5/M6/M8 阶段报告
```

## 明确边界

- **不是在线自训练系统**：对话不会修改研究知识库，也不会在线更新模型权重；模型升级必须走离线训练、评测、盲评门禁、人工批准与登记。
- **不是通用强助手**：4B 本地模型适合受控知识问答与简单改写；复杂长任务、开放域推理仍有明显局限。
- **尚无图形界面**：当前提供本地 HTTP API；Web UI 尚未实现。
- **尚未完成**：M5-C 外部盲评门禁、M7 正式架构实验处于暂停/未闭合状态；step32 仍为 `NOT_PROMOTED`。

## 许可

本项目代码采用 [MIT License](LICENSE)。模型权重与第三方依赖遵循其各自许可证；本仓库不包含模型权重。
