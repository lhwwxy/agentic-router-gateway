# -*- coding: utf-8 -*-
"""核心回归用例：golden 数值与 js/test/core.test.js 一一对拍。

修改任何公式时，必须同步更新 js 与 go 的同名用例。
运行：python3 -m unittest discover -s tests  （在 python/ 目录下）
"""

import math
import json
import multiprocessing
import shutil
import tempfile
import unittest
from pathlib import Path

from agentic_router.classify import classify, features_of
from agentic_router.meta import DEFAULT_WEIGHTS
from agentic_router.router import Router, fresh_state
from agentic_router.store import Store
from agentic_router.strategies import (
    apply_reward, correct_reward, recommend_rule, resolve_tier, reward_of,
    tier_of,
)


def _parallel_router_worker(home, decisions):
    router = Router(home=home, mode="active", model_tiers={
        "providers": [{"provider": "p1"}],
        "tiers": {"fast": ["p1/lite"], "mid": ["p1/base"], "strong": ["p1/pro"]},
    }, exploration=0)
    for _ in range(decisions):
        decision = router.decide("帮我总结这篇文章的要点", "p1")
        router.settle(decision["id"], success=True, dt_ms=5000)


class TestClassify(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(classify("你好"), {"type": "other", "complexity": 0})
        c1 = classify("帮我总结这篇文章的要点")
        self.assertEqual(c1["type"], "summarize")
        self.assertEqual(c1["complexity"], 0.05)
        c2 = classify("def solve(x):\n  return x + 1\n```python")
        self.assertEqual(c2["type"], "code")
        self.assertEqual(c2["complexity"], 0.55)
        c3 = classify("请帮我重构这个模块并做性能优化")
        self.assertEqual(c3["type"], "agentic")
        self.assertEqual(c3["complexity"], 0.55)

    def test_features(self):
        text = "def solve(x):\n  return x + 1\n```python"
        f = features_of(classify(text), text)
        self.assertEqual(f, [1.0, 0.55, 38 / 4000, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])


class TestTiers(unittest.TestCase):
    def test_tier_of(self):
        self.assertEqual(tier_of("deepseek-v4-flash"), "fast")
        self.assertEqual(tier_of("gpt-mini"), "fast")
        self.assertEqual(tier_of("gpt-4o"), "mid")
        self.assertEqual(tier_of("claude-pro"), "strong")
        self.assertEqual(tier_of(None), "unknown")

    def test_recommend_rule(self):
        self.assertEqual(recommend_rule({"complexity": 0.8})["tier"], "strong")
        self.assertEqual(recommend_rule({"complexity": 0.2})["tier"], "fast")
        self.assertEqual(recommend_rule({"complexity": 0.5})["tier"], "mid")

    def test_resolve_tier(self):
        tiers = {
            "providers": [{"provider": "a"}, {"provider": "b"}],
            "tiers": {"fast": ["a/flash"], "mid": ["b/mid"], "strong": ["a/pro"]},
        }
        self.assertEqual(resolve_tier("fast", "a", tiers),
                         {"target": "flash", "provider": "a", "used": "fast", "note": ""})
        self.assertEqual(resolve_tier("mid", "a", tiers),
                         {"target": "mid", "provider": "b", "used": "mid", "note": "cross-provider"})
        self.assertEqual(resolve_tier("mid", "a", tiers, {"crossProvider": False}),
                         {"target": "pro", "provider": "a", "used": "strong", "note": "mid->strong fallback"})
        self.assertEqual(resolve_tier("mid", "a", None)["note"], "tiers-not-ready")


class TestReward(unittest.TestCase):
    def test_golden(self):
        self.assertEqual(reward_of({}, "clean-close", 5000)[0], 1)
        self.assertEqual(reward_of({}, "failed", 5000)[0], 0)
        # 工具失败2(0.4) + 重试1(0.2) + 成本0.02(0.4) + 延迟45s(0.1) → 负 → 钳 0
        r, _ = reward_of({"toolErrors": 2, "retries": 1, "costYuan": 0.02}, "clean-close", 45000)
        self.assertEqual(r, 0)
        # 1 - 0.2(一次工具失败) - 0.04(成本) = 0.76
        r, _ = reward_of({"toolErrors": 1, "costYuan": 0.002}, "clean-close", 5000)
        self.assertEqual(r, 0.76)


class TestFlywheel(unittest.TestCase):
    def test_apply_reward(self):
        state = fresh_state()
        rec = {
            "clsType": "code", "ucbTier": "fast", "linTier": "fast",
            "f": [1.0, 0.5, 0.1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "reward": 1, "chosen": "rule", "pChosen": 1,
            "pool": ["ucb", "linucb", "knn", "rule"],
        }
        apply_reward(state, rec)
        self.assertEqual(state["ucb"]["total"], 1)
        self.assertEqual(state["ucb"]["arms"]["code:fast"], {"n": 1, "mean": 1})
        self.assertEqual(state["lin"]["tierW"]["fast"], [1.0, 0.5, 0.1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(state["lin"]["tierN"]["fast"], 1)
        self.assertEqual(state["lin"]["total"], 1)
        self.assertEqual(len(state["knn"]["pool"]), 1)
        self.assertEqual(state["knn"]["pool"][0],
                         {"f": [1.0, 0.5, 0.1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], "tier": "fast", "r": 1})
        w1 = 2.5 * math.exp(0.075)
        self.assertAlmostEqual(state["exp3"]["weights"]["rule"], w1, places=12)

        apply_reward(state, dict(rec, pChosen=0.5))
        self.assertEqual(state["ucb"]["arms"]["code:fast"], {"n": 2, "mean": 1})
        # 二次线性更新：lr=0.5, dot=2.26, err=-1.26
        self.assertAlmostEqual(state["lin"]["tierW"]["fast"][0], 0.37, places=12)
        self.assertAlmostEqual(state["lin"]["tierW"]["fast"][1], 0.185, places=12)
        self.assertAlmostEqual(state["lin"]["tierW"]["fast"][2], 0.037, places=12)
        w2 = w1 * math.exp(0.15)
        self.assertAlmostEqual(state["exp3"]["weights"]["rule"], w2, places=12)

    def test_correct_reward(self):
        state = fresh_state()
        rec = {
            "clsType": "code", "ucbTier": "fast", "linTier": "fast",
            "f": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "reward": 1, "chosen": "rule", "pChosen": 1,
            "pool": ["ucb", "linucb", "knn", "rule"],
        }
        apply_reward(state, rec)
        correct_reward(state, rec, 0)  # 👎：1 → 0
        self.assertEqual(state["ucb"]["arms"]["code:fast"]["mean"], 0)
        self.assertEqual(state["ucb"]["arms"]["code:fast"]["n"], 1)
        # lin 回退：w -= lr·delta·f = f - 1·1·f = 0
        self.assertEqual(state["lin"]["tierW"]["fast"], [0.0] * 9)
        # k-NN 追加修正经验
        self.assertEqual(len(state["knn"]["pool"]), 2)
        self.assertEqual(state["knn"]["pool"][1]["r"], 0)


class TestRouter(unittest.TestCase):
    def test_decide_settle_roundtrip(self):
        home = tempfile.mkdtemp(prefix="agentic-router-")
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        router = Router(home=home, mode="active", model_tiers={
            "providers": [{"provider": "p1"}],
            "tiers": {"fast": ["p1/lite"], "mid": ["p1/base"], "strong": ["p1/pro"]},
        })
        d = router.decide("帮我总结这篇文章的要点", "p1")
        self.assertEqual(d["id"], 1)
        self.assertEqual(d["type"], "summarize")
        self.assertFalse(d["settled"])
        self.assertIn(d["tier"], ["fast", "mid", "strong"])
        self.assertIn(d["model"], ["lite", "base", "pro"])
        self.assertTrue(d["train"])

        r = router.settle(1, success=True, dt_ms=5000)
        self.assertEqual(r["reward"], 1)
        self.assertTrue(r["trained"])
        self.assertEqual(router.state["ucb"]["total"], 1)
        self.assertIsNone(router.settle(1, success=True))  # 已结算不可重复

        # 状态持久化：重建 Router 恢复飞轮
        router2 = Router(home=home, mode="active")
        self.assertEqual(router2.state["ucb"]["total"], 1)
        self.assertGreaterEqual(len(router2.state["decisions"]), 1)

    def test_active_decision_without_candidate_observes_but_does_not_train(self):
        home = tempfile.mkdtemp(prefix="agentic-router-no-candidate-")
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        router = Router(home=home, mode="active", model_tiers={
            "providers": [], "tiers": {"fast": [], "mid": [], "strong": []},
        })

        decision = router.decide("帮我总结这篇文章的要点", "p1")
        self.assertIsNone(decision["model"])
        self.assertFalse(decision["train"])
        result = router.settle(decision["id"], success=True, dt_ms=5000)

        self.assertFalse(result["trained"])
        self.assertEqual(router.state["ucb"]["total"], 0)
        self.assertTrue(router.state["decisions"][-1]["settled"])
        self.assertEqual(len(router.store.load_jsonl("rewards.jsonl")), 1)

    def test_mark_no_train_settles_observation_without_training(self):
        home = tempfile.mkdtemp(prefix="agentic-router-blocked-")
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        router = Router(home=home, mode="active", model_tiers={
            "providers": [{"provider": "p1"}],
            "tiers": {"fast": ["p1/lite"], "mid": ["p1/base"], "strong": ["p1/pro"]},
        })
        decision = router.decide("帮我总结这篇文章的要点", "p1")
        self.assertTrue(decision["train"])
        self.assertTrue(router.mark_no_train(decision["id"]))
        result = router.settle(decision["id"], success=False)

        self.assertFalse(result["trained"])
        self.assertEqual(router.state["ucb"]["total"], 0)
        self.assertEqual(router.store.load_jsonl("rewards.jsonl")[0]["reward"], 0)

    def test_legacy_state_and_logs_migrate_once(self):
        home = tempfile.mkdtemp(prefix="agentic-router-legacy-")
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        path = Path(home)
        legacy_state = fresh_state()
        legacy_state["seq"] = 4
        (path / "state.json").write_text(json.dumps(legacy_state), encoding="utf-8")
        (path / "decisions.jsonl.1").write_text('{"id":1}\n', encoding="utf-8")
        (path / "decisions.jsonl").write_text('{"id":2}\n', encoding="utf-8")
        (path / "rewards.jsonl").write_text('{"decisionId":2}\n', encoding="utf-8")

        store = Store(home)
        self.assertEqual(store.load_state()["seq"], 4)
        self.assertEqual(store.load_jsonl("decisions.jsonl.1"), [{"id": 1}])
        self.assertEqual(store.load_jsonl("decisions.jsonl"), [{"id": 2}])
        self.assertEqual(store.load_jsonl("rewards.jsonl"), [{"decisionId": 2}])

        (path / "state.json").write_text("{}", encoding="utf-8")
        self.assertEqual(Store(home).load_state()["seq"], 4)

    def test_invalid_legacy_log_aborts_migration_without_deleting_source(self):
        home = tempfile.mkdtemp(prefix="agentic-router-invalid-legacy-")
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        legacy_log = Path(home) / "decisions.jsonl"
        legacy_log.write_text('{"id":1}\nnot-json\n', encoding="utf-8")

        with self.assertRaisesRegex(RuntimeError, r"decisions\.jsonl:2"):
            Store(home)
        self.assertTrue(legacy_log.exists())
        self.assertEqual(legacy_log.read_text(encoding="utf-8"), '{"id":1}\nnot-json\n')

    def test_concurrent_processes_do_not_lose_state_or_logs(self):
        home = tempfile.mkdtemp(prefix="agentic-router-multiprocess-")
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        worker_count = 4
        decisions_per_worker = 5
        ctx = multiprocessing.get_context("spawn")
        workers = [
            ctx.Process(target=_parallel_router_worker, args=(home, decisions_per_worker))
            for _ in range(worker_count)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(30)
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
                self.fail("parallel router process did not finish")
            self.assertEqual(worker.exitcode, 0)

        store = Store(home)
        expected = worker_count * decisions_per_worker
        state = store.load_state()
        self.assertEqual(state["seq"], expected)
        self.assertEqual(state["ucb"]["total"], expected)
        self.assertEqual(len(store.load_jsonl("decisions.jsonl")), expected)
        self.assertEqual(len(store.load_jsonl("rewards.jsonl")), expected)


class TestLiteLLMHook(unittest.TestCase):
    """无 litellm 依赖也能验证 hook 的决策/结算编排。"""

    def _hook(self, mode="active", **options):
        from agentic_router.litellm_hook import AgenticRouterHook
        home = tempfile.mkdtemp(prefix="agentic-router-")
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        return AgenticRouterHook(mode=mode, tier_models={
            "fast": "flash-model", "mid": "base-model", "strong": "pro-model",
        }, home=home, **options)

    def test_extract_text(self):
        from agentic_router.litellm_hook import _last_user_text
        msgs = [
            {"role": "system", "content": "you are a helpful assistant"},
            {"role": "user", "content": "帮我总结这篇文章的要点"},
            {"role": "assistant", "content": "好的"},
            {"role": "user", "content": [{"type": "text", "text": "再简短一点"}]},
        ]
        self.assertEqual(_last_user_text(msgs), "再简短一点")
        self.assertEqual(_last_user_text([]), "")

    def test_pre_call_rewrites_model_in_active_mode(self):
        import asyncio
        hook = self._hook()
        data = {"model": "base-model", "messages": [
            {"role": "user", "content": "帮我总结这篇文章的要点"}],
            "litellm_call_id": "call-1"}

        async def run():
            return await hook.async_pre_call_hook(None, None, data, "acompletion")
        asyncio.run(run())

        # 决策已挂起；active 模式下模型被改写到三档之一
        self.assertIn(data["model"], ["flash-model", "base-model", "pro-model"])
        self.assertEqual(hook.stats()["pending"], 1)
        self.assertEqual(hook.stats()["mode"], "active")

    def test_shadow_decision_is_not_rewritten_after_live_mode_turns_active(self):
        import asyncio
        hook = self._hook(mode="shadow")
        original_decide = hook.router.decide

        def decide_then_activate(*args, **kwargs):
            decision = original_decide(*args, **kwargs)
            hook.router.set_mode("active")
            return decision

        hook.router.decide = decide_then_activate
        data = {"model": "original-model", "messages": [
            {"role": "user", "content": "帮我总结这篇文章的要点"}],
            "litellm_call_id": "call-shadow-snapshot"}

        async def run():
            await hook.async_pre_call_hook(None, None, data, "acompletion")
            await hook.async_post_call_success_hook(
                kwargs={"litellm_call_id": "call-shadow-snapshot"})
        asyncio.run(run())

        decision = hook.router.state["decisions"][-1]
        self.assertEqual(decision["mode"], "shadow")
        self.assertFalse(decision["train"])
        self.assertEqual(data["model"], "original-model")
        self.assertTrue(decision["settled"])
        self.assertFalse(decision["trained"])
        self.assertEqual(hook.router.state["ucb"]["total"], 0)

    def test_active_decision_is_rewritten_after_live_mode_turns_shadow(self):
        import asyncio
        hook = self._hook(mode="active")
        original_decide = hook.router.decide

        def decide_then_shadow(*args, **kwargs):
            decision = original_decide(*args, **kwargs)
            hook.router.set_mode("shadow")
            return decision

        hook.router.decide = decide_then_shadow
        data = {"model": "original-model", "messages": [
            {"role": "user", "content": "帮我总结这篇文章的要点"}],
            "litellm_call_id": "call-active-snapshot"}

        async def run():
            await hook.async_pre_call_hook(None, None, data, "acompletion")
            await hook.async_post_call_success_hook(
                kwargs={"litellm_call_id": "call-active-snapshot"})
        asyncio.run(run())

        decision = hook.router.state["decisions"][-1]
        self.assertEqual(decision["mode"], "active")
        self.assertTrue(decision["train"])
        self.assertNotEqual(data["model"], "original-model")
        self.assertTrue(decision["settled"])
        self.assertTrue(decision["trained"])
        self.assertEqual(hook.router.state["ucb"]["total"], 1)

    def test_blocked_active_request_is_settled_without_training(self):
        import asyncio
        from types import SimpleNamespace

        hook = self._hook()
        data = {"model": "base-model", "messages": [
            {"role": "user", "content": "帮我总结这篇文章的要点"}],
            "litellm_call_id": "call-blocked"}

        async def run():
            await hook.async_pre_call_hook(
                SimpleNamespace(models=["not-the-target"]), None, data, "acompletion")
            await hook.async_post_call_success_hook(
                kwargs={"litellm_call_id": "call-blocked"},
                response_obj=SimpleNamespace(usage=SimpleNamespace(
                    prompt_tokens=10, completion_tokens=5)))
        asyncio.run(run())

        decision = hook.router.state["decisions"][-1]
        self.assertFalse(decision["train"])
        self.assertTrue(decision["settled"])
        self.assertFalse(decision["trained"])
        self.assertEqual(hook.router.state["ucb"]["total"], 0)
        self.assertEqual(len(hook.router.store.load_jsonl("rewards.jsonl")), 1)

    def test_shadow_request_is_settled_as_observation(self):
        import asyncio
        hook = self._hook(mode="shadow")
        data = {"model": "base-model", "messages": [
            {"role": "user", "content": "帮我总结这篇文章的要点"}],
            "litellm_call_id": "call-shadow"}

        async def run():
            await hook.async_pre_call_hook(None, None, data, "acompletion")
            await hook.async_post_call_failure_hook(
                request_obj={"litellm_call_id": "call-shadow"})
        asyncio.run(run())

        decision = hook.router.state["decisions"][-1]
        self.assertFalse(decision["train"])
        self.assertTrue(decision["settled"])
        self.assertFalse(decision["trained"])
        self.assertEqual(hook.router.state["ucb"]["total"], 0)

    def test_shadow_success_accepts_none_kwargs_and_uses_extra_call_id(self):
        import asyncio
        from types import SimpleNamespace

        hook = self._hook(mode="shadow")
        data = {"model": "base-model", "messages": [
            {"role": "user", "content": "帮我总结这篇文章的要点"}],
            "litellm_call_id": "call-shadow-none-kwargs"}

        async def run():
            await hook.async_pre_call_hook(None, None, data, "acompletion")
            await hook.async_post_call_success_hook(
                kwargs=None,
                litellm_call_id="call-shadow-none-kwargs",
                response_obj=SimpleNamespace(usage=SimpleNamespace(
                    prompt_tokens=10, completion_tokens=5)))
        asyncio.run(run())

        decision = hook.router.state["decisions"][-1]
        self.assertTrue(decision["settled"])
        self.assertFalse(decision["trained"])
        self.assertEqual(len(hook.router.store.load_jsonl("rewards.jsonl")), 1)

    def test_active_request_without_target_is_settled_as_observation(self):
        import asyncio
        from agentic_router.litellm_hook import AgenticRouterHook

        home = tempfile.mkdtemp(prefix="agentic-router-no-target-hook-")
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        hook = AgenticRouterHook(mode="active", tier_models={}, home=home)
        data = {"model": "original-model", "messages": [
            {"role": "user", "content": "帮我总结这篇文章的要点"}],
            "litellm_call_id": "call-no-target"}

        async def run():
            await hook.async_pre_call_hook(None, None, data, "acompletion")
            await hook.async_post_call_success_hook(
                kwargs={"litellm_call_id": "call-no-target"})
        asyncio.run(run())

        decision = hook.router.state["decisions"][-1]
        self.assertIsNone(decision["model"])
        self.assertFalse(decision["train"])
        self.assertTrue(decision["settled"])
        self.assertFalse(decision["trained"])
        self.assertEqual(len(hook.router.store.load_jsonl("rewards.jsonl")), 1)

    def test_response_cost_requires_explicit_usd_to_cny_rate(self):
        from types import SimpleNamespace
        from agentic_router.litellm_hook import _extract_usage_cost

        kwargs = {
            "response_cost": 0.001,
            "usage": SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        }
        converted = _extract_usage_cost(kwargs, None, usd_to_cny_rate=7.2)
        fallback = _extract_usage_cost(kwargs, None)
        self.assertAlmostEqual(converted[0], 0.0072)
        self.assertEqual(converted[1], "litellm-response-cost-usd-to-cny")
        self.assertAlmostEqual(fallback[0], 0.0006)
        self.assertEqual(fallback[1], "usage-generic-mid")
        dict_response = _extract_usage_cost(
            {}, {"usage": {"prompt_tokens": 100, "completion_tokens": 50}})
        dict_kwargs = _extract_usage_cost(
            {"usage": {"prompt_tokens": 100, "completion_tokens": 50}}, None)
        self.assertAlmostEqual(dict_response[0], 0.0006)
        self.assertAlmostEqual(dict_kwargs[0], 0.0006)
        self.assertEqual(dict_response[1], "usage-generic-mid")
        self.assertEqual(
            _extract_usage_cost({"response_cost": 0.001}, None)[1],
            "response-cost-ignored-no-usd-to-cny-rate",
        )

    def test_hook_applies_configured_usd_to_cny_rate(self):
        import asyncio
        hook = self._hook(usd_to_cny_rate=7.2)
        data = {"model": "base-model", "messages": [
            {"role": "user", "content": "帮我总结这篇文章的要点"}],
            "litellm_call_id": "call-cost"}

        async def run():
            await hook.async_pre_call_hook(None, None, data, "acompletion")
            await hook.async_post_call_success_hook(
                kwargs={"litellm_call_id": "call-cost", "response_cost": 0.001})
        asyncio.run(run())

        breakdown = hook.router.store.load_jsonl("rewards.jsonl")[0]["breakdown"]
        self.assertAlmostEqual(breakdown["costYuan"], 0.0072)

    def test_deprecated_cost_multiplier_alias(self):
        with self.assertWarnsRegex(DeprecationWarning, "use usd_to_cny_rate"):
            hook = self._hook(cost_multiplier=7.2)
        self.assertEqual(hook.usd_to_cny_rate, 7.2)

    def test_cost_rate_arguments_cannot_both_be_set(self):
        with self.assertRaisesRegex(ValueError, "cannot both be set"):
            self._hook(cost_multiplier=7.2, usd_to_cny_rate=7.2)

if __name__ == "__main__":
    unittest.main()
