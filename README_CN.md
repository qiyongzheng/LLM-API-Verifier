# LLM-API-Verifier

**[English Documentation](README.md)**

**LLM-API-Verifier** 是一个模块化、插件式的 LLM 指纹识别框架 —— 用于验证 API 背后模型的真实身份。

> 🚧 **本框架目前正处于积极开发阶段。我们非常欢迎并期待来自社区的贡献！**

## 背景：第三方代理的信任危机

访问 GPT-5.4、Claude 4.6 和 Gemini 3.1 等前沿大语言模型常常受到高昂定价和地域限制的阻碍。这导致了各类 LLM 代理和 API 网关的出现 —— 这些第三方服务声称可以通过间接访问提供官方模型的接口，通常价格更低且没有地理障碍。

然而，有研究 [[1]](https://arxiv.org/abs/2603.01919v2) [[2]](https://arxiv.org/abs/2508.19843) [[3]](https://arxiv.org/abs/2504.04715) 揭示了这些第三方 API 存在欺骗行为。大量的代理 API 无法通过模型指纹验证，它们会在后台暗中将昂贵的高级模型替换为廉价的替代品。这种偷梁换柱的行为直接导致了模型在各类任务上的性能崩塌。

这些欺骗行为不仅严重破坏了科学研究的可复现性，更对开发者和个人用户的下游应用造成了直接危害。本项目正是为了解决这种不透明问题而创建的，它为研究人员、开发者以及 API 消费者提供了一套自动化工具，以验证 API 背后模型的真实性。

## 快速开始

本项目是一个纯框架，你可以通过编写或使用现有的适配器（Adapter）来加载不同的检测算法。以下展示如何搭配 [LLMmap](https://github.com/pasquini-dario/LLMmap)（一个学术性的模型指纹识别项目）进行检测。

### 1. 准备环境

```bash
# 下载本框架代码
git clone https://github.com/qiyongzheng/LLM-API-Verifier.git
cd LLM-API-Verifier

# 安装框架依赖
pip install -r requirements.txt
```

### 2. 获取外部检测算法 (以 LLMmap 为例)

为了让内置的 `llmmap` 适配器工作，我们需要下载原版的 LLMmap 代码。你可以把它放在框架根目录下，或者和本框架同级的目录中。

```bash
# 将 LLMmap 克隆到框架目录内
git clone https://github.com/pasquini-dario/LLMmap.git

# 安装该算法所需的特定依赖（如 PyTorch 等）
cd LLMmap
pip install -r requirements.txt
cd ..
```

*(注意：如果你只打算编写自己的方法，则不需要克隆 LLMmap。)*

*(注意：默认的 LLMmap 模型目前支持的目标模型数量有限，具体支持列表请见[关于内置的 LLMmap Adapter](#关于内置的-llmmap-adapter) 章节。)*

### 3. 运行指纹验证

通过指定 `--method` 参数加载适配器进行检测：

```bash
python cli.py \
    --api-base-url "https://api.openai.com/v1" \
    --api-key "sk-xxx" \
    --model-name "openai/gpt-5.4" \
    --method "adapters/llmmap.py"
```

## 核心特性

- **灵活接入任何检测方法** —— 我们的框架可以使用任何检测方法，只需要创建对应的 Adapter 即可将它们接入。任何适配器只需暴露一个 `create_method()` 工厂函数，即可被框架动态加载。
- **统一 API 层** —— 由 [litellm](https://github.com/BerriAI/litellm) 驱动，一个接口无缝对接 100+ LLM 提供商（OpenAI、Anthropic、Google、Azure、本地端点等）。
- **异步 + 缓存** —— 框架接管所有的 API 并发控制（信号量机制）和基于 SQLite 的单样本响应缓存。即使多个检测方法请求了相同的 Prompt，也能自动复用缓存，极大提升查询速度并降低 API 调用成本。
- **可插拔的融合策略** —— 支持同时加载多个适配器，并将它们输出的概率分布进行融合，从而综合利用多种互补的检测算法，得出更权威的单一结果。

## 架构概览

```
cli.py
  │
  ├─ load_adapter("adapters/llmmap.py")
  │     └─ 内部导入外部的 LLMmap 项目代码，返回 BaseMethod 实例
  │
  └─ FingerprintOrchestrator（编排器）
        ├─ 阶段 1: get_probes()       ← 从适配器收集探测查询(Probes)
        ├─ 阶段 2: batch_query()      ← 通过 UnifiedLLMClient 统一发送
        ├─ 阶段 3: evaluate()         ← 适配器对接收到的 API 响应打分
        └─ 阶段 4: fuse()             ← 加权平均融合多方法概率为最终分布
```

### 目录结构

```text
LLM-API-Verifier/
  cli.py                                # CLI 入口
  adapters/
    llmmap.py                           # LLMmap 适配器（参考实现）
  llm_api_verifier/
    client/
      llm_client.py                     # 异步 litellm 封装 + 并发控制
      cache.py                          # SQLite 响应缓存（aiosqlite）
      models.py                         # ProbeConfig 和 APIResponse 数据类
    core/
      orchestrator.py                   # FingerprintOrchestrator — 四阶段流水线
      fusion.py                         # WeightedAverageFusion
    methods/
      base.py                           # BaseMethod 抽象基类
    utils/
      loader.py                         # 动态适配器加载
      math.py                           # softmax、normalize、distances_to_probabilities
```

## CLI 参数说明

### 必需参数

| 参数 | 说明 |
|---|---|
| `--model-name` / `-m` | 目标模型标识符，使用 litellm 格式（例如 `openai/gpt-5.4`、`anthropic/claude-4-6-sonnet`） |
| `--method` | 适配器（`adapter.py`）的路径（可多次指定以融合多个方法） |

### 可选参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--api-key` / `-k` | `$OPENAI_API_KEY` | API 密钥 |
| `--api-base-url` / `-b` | `$OPENAI_BASE_URL` | 自定义 API 地址 |
| `--method-arg` | — | 传给适配器的 `key=value` 键值对（可多次指定） |
| `--cache-path` | `./cache/fingerprint_cache.db` | SQLite 缓存库路径 |

### 使用示例

```bash
# 传递特定于某个适配器的参数（例如为 LLMmap 指定 GPU 推理，或调整模型回复最大长度）
python cli.py \
    --api-base-url "..." --api-key "..." --model-name "..." \
    --method "adapters/llmmap.py" \
    --method-arg device=cuda \
    --method-arg max_tokens=8192

# 同时运行多个检测方法
python cli.py \
    --api-base-url "..." --api-key "..." --model-name "..." \
    --method "adapters/llmmap.py" \
    --method "adapters/some_other_method.py"
```

## 编程式调用 (Python API)

你完全可以脱离 CLI，在自己的 Python 脚本中直接调用本框架的核心组件。

```python
import asyncio
from llm_api_verifier import (
    UnifiedLLMClient,
    FingerprintOrchestrator,
    WeightedAverageFusion,
    load_adapter
)

async def verify_api():
    # 1. 初始化客户端，指向待检测 API
    client = UnifiedLLMClient(
        model="openai/gpt-5.4",
        api_key="sk-...",
        base_url="https://api.openai.com/v1",
        cache_path="./cache/my_cache.db"
    )

    # 2. 配置编排器与融合策略
    orchestrator = FingerprintOrchestrator(
        client=client,
        fusion=WeightedAverageFusion()
    )

    # 3. 加载并注册适配器
    llmmap_adapter = load_adapter(
        "adapters/llmmap.py", 
        device="cuda", 
        max_tokens=4096
    )
    orchestrator.register_method(llmmap_adapter)

    # 4. 执行流水线
    result = await orchestrator.run()
    
    # 5. 检查结果
    print(f"预测身份: {result.predicted_model()}")
    print(f"完整概率分布: {result.final}")
    
    await client.close()

if __name__ == "__main__":
    asyncio.run(verify_api())
```

## 如何编写 Adapter（接入新算法）

如果你有一套自己研发的模型识别算法（黑盒探测），只需编写一个适配器脚本即可接入本框架的异步并发和缓存体系。

```python
from llm_api_verifier.methods.base import BaseMethod
from llm_api_verifier.client.models import APIResponse, ProbeConfig

class MyMethod(BaseMethod):
    def __init__(self, **kwargs):
        super().__init__(name="my_method")
        # 存储配置。如果你依赖笨重的 PyTorch 模型，不要在这里加载！

    async def get_probes(self) -> list[ProbeConfig]:
        # 定义要向目标 API 发送的探测查询
        return [
            ProbeConfig(prompt="Who are you?", max_tokens=512),
            ProbeConfig(prompt="What is 2+2?", temperature=0.0),
        ]

    async def evaluate(self, responses: list[APIResponse]) -> dict[str, float]:
        # 在这里执行你的算法推理（此时可以延迟加载模型权重）
        # 处理 responses → 返回 {模型名: 概率}
        # 模型名集合由你的方法自行决定，框架只负责统一融合
        return {"model-a": 0.85, "model-b": 0.10, "model-c": 0.05}

def create_method(**kwargs) -> BaseMethod:
    """工厂函数 - CLI 会动态加载本文件并调用该函数实例化"""
    return MyMethod(**kwargs)
```

### 编写规范

1. **延迟加载重型资源。** 如果你需要导入 `torch` 甚至执行 `model.load_state_dict()`，请把它放在 `evaluate()` 的局部判断逻辑里，确保只有当该方法真正执行时，内存才会被占用。
2. **接受 `**kwargs`。** 框架通过 `--method-arg` 将运行时参数以字典形式灌给 `create_method`。你可以提取你需要的参数（如阈值、路径、设备），并通过 `**kwargs` 忽略掉你不认识的全局参数。
3. **返回完整的概率分布。** 返回的字典值加起来应当约等于 `1.0`。
4. **自行管理依赖。** 本框架只依赖轻量的核心包（详见 `requirements.txt`）。你的适配器所需的 `torch` 或 `sentence-transformers` 等重型依赖，由你自己的项目环境管理。

## 关于内置的 LLMmap Adapter

本仓库内置了 `adapters/llmmap.py` 作为参考实现，将学术项目 [LLMmap](https://github.com/pasquini-dario/LLMmap) 封装为框架适配器。

> **支持的模型说明：** 原版 LLMmap 论文在 120 个目标大模型上进行了评估。其开箱即用的默认预训练模型目前支持识别 52 种常见模型，包括：
> - **OpenAI:** `gpt-3.5-turbo`, `gpt-4-turbo-2024-04-09`, `gpt-4o-2024-05-13`
> - **Anthropic:** `claude-3-haiku`, `claude-3-5-sonnet`, `claude-3-opus`
> - **Meta:** `Llama-2`, `Llama-3/3.1/3.2` (包含 8B、70B 等尺寸)
> - **Qwen (千问):** `Qwen2/2.5` 多个版本
> - **Google:** `gemma-1.1/2` 系列
> - **Microsoft:** `Phi-3/3.5` 系列
> - **其他:** `Mistral/Mixtral`, `Cohere Aya`, `internlm2_5` 等。
>
> *(对于未涵盖的最新模型，您可以使用 LLMmap 官方提供的脚本自行跑数据添加模板支持)。*

它的工作原理是：将 LLMmap 的 8 组探测问题转换为框架的 `ProbeConfig`，交由框架并发执行，回收答案后，调用 LLMmap 原生的 Embedding 编码和欧氏距离计算，最终通过带有温度缩放的 Softmax 将距离转化为平滑的概率分布。

**LLMmap 可用的特定 `--method-arg` 参数：**

| 键 | 默认值 | 说明 |
|---|---|---|
| `device` | `cpu` | 推理设备（`cpu` 或 `cuda`） |
| `max_tokens` | `4096` | 覆盖单次探测的最大 Token 上限 |
| `softmax_temperature` | `0.5` | 用于欧氏距离到概率转化的平滑温度系数 |

## 项目状态与贡献指南

🚧 **项目状态：开发中 (Under Active Development)** 🚧

本框架目前正处于积极开发阶段。我们非常欢迎并期待来自社区的贡献！特别期待以下方面的参与：
- **新的检测方法 (Methods)**：如果您有识别大模型真实身份的新算法或学术思路，欢迎提供实现。
- **新的适配器 (Adapters)**：将已有的模型指纹验证相关论文或开源项目，封装为本框架的可插拔适配器。
- 修复 Bug、完善文档以及优化框架核心调度能力。

欢迎随时提交 Issue 或 Pull Request 参与共建！

## 许可证

MIT