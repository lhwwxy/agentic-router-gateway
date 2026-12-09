# agentic-router-gateway（Python / LiteLLM 适配）

LiteLLM 的学习型路由 hook + 纯核心库。行为规范见 [spec/ROUTING_SPEC.md](../spec/ROUTING_SPEC.md)。

## 安装

```bash
pip install "agentic-router-gateway[litellm]"
# 或从源码进行本地开发安装
pip install -e ".[litellm]"   # 本地开发安装
```

PyPI 分发名是 `agentic-router-gateway`，Python 导入包名仍为 `agentic_router`。

## SDK 用法

```python
import litellm
from agentic_router.litellm_hook import AgenticRouterHook

hook = AgenticRouterHook(
    mode="shadow",   # "shadow" 只记录不改写；"active" 真实换模型
    tier_models={    # 三档 → LiteLLM model_name（deployment 里的名字）
        "fast": "gpt-4o-mini",
        "mid": "gpt-4o",
        "strong": "o3",
    },
)
litellm.callbacks = [hook]
```

运行时切换模式 / 查看统计：

```python
hook.activate()          # 影子观察够了，接管
hook.shadow()            # 回到只记录
hook.stats()             # {"mode", "decisions", "ucbArms", "linSamples", "knnPool", "exp3Weights", ...}
```

## Proxy（config.yaml）用法

```yaml
model_list:
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/OPENAI_API_KEY
  - model_name: gpt-4o
    litellm_params:
      model: openai/gpt-4o
      api_key: os.environ/OPENAI_API_KEY
  - model_name: o3
    litellm_params:
      model: openai/o3
      api_key: os.environ/OPENAI_API_KEY

litellm_settings:
  callbacks: custom_callbacks.agentic_router_handler   # 指向返回 AgenticRouterHook 实例的工厂
```

`custom_callbacks.py`：

```python
from agentic_router.litellm_hook import AgenticRouterHook

handler = AgenticRouterHook(
    mode="shadow",
    tier_models={"fast": "gpt-4o-mini", "mid": "gpt-4o", "strong": "o3"},
)
```

> 个别 LiteLLM 版本需要在 `litellm_settings` 里开 `modify_params: true` 才允许 hook 原地改写请求模型。

## 数据与运维

- Python 飞轮状态与审计日志：`${AGENTIC_ROUTER_HOME:-~/.agentic-router}/router.sqlite3`。状态和决策/奖励日志使用 SQLite 事务保存；可用 SQLite 工具读取 `state`、`logs` 表。
- 首次启动会把旧 `state.json`、`decisions.jsonl`、`rewards.jsonl` 及其 `.1` 轮转文件导入数据库，原文件保留为备份。迁移只执行一次；之后数据库是权威数据源，直接编辑旧文件不会改变运行状态。若旧 JSON/JSONL 无法解析，启动会报错而不是静默丢弃数据。
- 从旧版本升级时，首次启动新版本前应停止所有旧 worker，避免它们在一次性迁移期间继续写 JSON/JSONL。
- 删除目录即重置学习状态
- `usd_to_cny_rate` / `AGENTIC_ROUTER_USD_TO_CNY_RATE`：显式配置 USD→CNY 汇率后才使用 LiteLLM 的 `response_cost`；未配置时不按 1:1 换算，而回退到 usage 的通用估算（单位为 CNY）。无可用 usage 时成本按 0 记录。
- 旧构造参数 `cost_multiplier` 仍作为 `usd_to_cny_rate` 的兼容别名，但会触发 `DeprecationWarning`；同次设置这两个参数会报错。

## 纯核心（不经 LiteLLM）

```python
from agentic_router import Router

r = Router(home="~/.agentic-router", mode="shadow",
           model_tiers={"providers": [{"provider": "p1"}],
                        "tiers": {"fast": ["p1/lite"], "mid": ["p1/base"], "strong": ["p1/pro"]}})
d = r.decide("帮我总结这篇文章的要点", "p1")
r.settle(d["id"], success=True, dt_ms=5200, cost_yuan=0.003)
r.correct(d["id"], 0)   # 宿主侧拿到 👍/👎 时修正奖励
```

`Router.settle()` 会为每个决策记录结果观测；仅决策快照中的 `train: true` 会更新飞轮。若 active 决策没有实际应用（例如权限检查拒绝改写），先调用 `r.mark_no_train(d["id"])`，再照常调用 `settle()`。

## 测试

```bash
python3 -m unittest discover -s tests
```

golden 数值与 `js/test/core.test.js` 同源，改公式三处同步。
