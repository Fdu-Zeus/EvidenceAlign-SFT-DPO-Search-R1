# 上游与依赖

检索阶段基于 [Search-R1](https://github.com/PeterGriffinJin/Search-R1) 和 [verl](https://github.com/volcengine/verl)。方法背景见 [Search-R1 论文](https://arxiv.org/abs/2503.09516)。本项目使用 [检索阶段的本地实验代码](https://github.com/Fdu-Zeus/cost-aware-search-r1) 输出的轨迹格式，恢复固定证据，构造对齐数据并比较不同回答策略。

- [Transformers](https://github.com/huggingface/transformers) 提供因果语言模型与 Trainer。
- [PEFT](https://github.com/huggingface/peft) 提供 LoRA 适配器。
- [TRL](https://github.com/huggingface/trl) 提供 DPOTrainer 与 sigmoid DPO 损失。
- [PyTorch](https://github.com/pytorch/pytorch) 和 [Accelerate](https://github.com/huggingface/accelerate) 提供训练与分布式执行支持。

第三方依赖按各自许可使用。仓库提供代码、配置模板和统计汇总，未分发 Qwen 模型、训练检查点、NQ 原始数据、检索语料、逐题预测或教师服务凭据。使用外部模型、数据和服务时请遵循提供方的条款。
