# 使用自己的检索归档开展回答对齐

[README](../README.md) 的离线核对只读取汇总表。这里说明 3B 训练代码的输入约定和运行条件。原始归档、权重、API 凭据、逐题样本与教师回复均未发布。

## 运行环境

记录中的训练环境为 Linux、Python 3.10、Torch 2.6.0、CUDA 12.4、Transformers 4.51.3、PEFT 0.15.2 和 TRL 0.18.2。原配置使用 4 张各 20 GiB 的 GPU。调度代码依赖 Linux 的 `fcntl` 与 `/proc`，子进程默认使用仓库内的 `.venv/bin/python`。

在新的工作目录初始化一次。请保留已有的本地配置，避免覆盖。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r configs/requirements.txt
cp -n configs/paths.example.json configs/paths.json
cp -n configs/run.example.json configs/run.json
mkdir -p data runs logs models cache tmp
```

[requirements.txt](../configs/requirements.txt) 列出训练所需核心包，[environment.lock.txt](../configs/environment.lock.txt) 记录历史环境版本。`configs/paths.json` 的 `model` 指向已完成 GRPO 的本地 Hugging Face 模型及其原始分词器，`archive` 指向下面的归档根目录。

## 从上游准备输入

约定本地目录名为 `train` 和 `budget2`，分别对应 [上游项目](https://github.com/Fdu-Zeus/cost-aware-search-r1) 的训练日志目录及第 1,005 步、预算 2 的独立评估目录。保留生成这些记录时使用的源码。

```text
archive/
├── datasets/nq_search/{train,test_500,test_full}.parquet
├── logs/train/agent_audit/
│   ├── action_events.jsonl
│   └── retrieval_events.jsonl
├── results/route_a1_deterministic/a1/budget2/
│   ├── manifest.json
│   ├── trajectories.jsonl
│   └── retrieval_events.jsonl
└── code/
    ├── vendor/Search-R1-route-a1/search_r1/llm_agent/generation.py
    └── scripts/record_eval_retrieval.py
```

训练事件通过步骤、轨迹、题号与查询匹配。保留可核对的实际可见观察，排除空观察及无法匹配的记录。历史回归集还要按原分词器和观察长度上限重建可见文本，并逐条确认能在原回复中找到。完整检索文档不能直接代替被截断的输入。

```bash
python scripts/extract.py
python scripts/recover_history.py
python scripts/preflight.py
```

这三步在本地建立 SQLite 索引、检查样本组和提示词长度，不调用教师。开发集 500 组用于 SFT 选模，另外 1,000 组留出。本轮不把历史测试问题组用于对齐训练和开发集选模。

## 训练与评估

[run.example.json](../configs/run.example.json) 中教师请求默认关闭，预算为零。`scripts/supervisor.py` 会在首次训练前检查教师配置。只有在对数据处理和相关费用具备授权时才配置该流程。

1. 在本地 `configs/run.json` 中设置兼容 Chat Completions 的 HTTPS 基础地址和教师模型名。请求会发送题目、参考答案、可见证据，并在偏好审核阶段发送候选答案。基础地址中不能包含凭据。
2. 凭据由 `TEACHER_API_KEY` 环境变量提供。填写预算（元）及输入、输出的每 token 最高估算单价（整数，单位为百万分之一元），再显式开启 `official_requests_enabled`。用量估算依赖配置单价和接口响应，费用控制仍应在服务商侧设置。
3. 在独立工作目录运行 `python scripts/supervisor.py`。流程会调用教师服务、占用 GPU，并写入本地日志与检查点。切换数据、模型或训练配置时应使用新的工作目录，避免沿用此前的冻结标记。

| 阶段 | 输出与约束 |
| --- | --- |
| R1 | 教师审核后保留 8,000 条示范，训练 LoRA SFT。按开发集 EM 选择检查点，平分时参考 F1。 |
| R2 | 从冻结 R1 采样，每题默认 4 个候选。构建 4,000 组训练偏好对和 200 组开发偏好对，DPO 的初始策略与参考适配器逐项一致。 |
| C1 | 从同一 R1 出发，仅使用上述训练对的优选回答继续监督训练。 |
| 评估 | 统一解码，检查问题与证据哈希、适配器和生成设置。输出 `results/comparison.json`，与仓库里的 [历史汇总](../reports/comparison.json) 隔离。 |

`data/`、`runs/`、`models/`、`logs/`、`results/` 以及本地配置均由 [.gitignore](../.gitignore) 排除。运行期间生成的代码快照也可能包含本地路径和服务配置，请勿直接发布。
