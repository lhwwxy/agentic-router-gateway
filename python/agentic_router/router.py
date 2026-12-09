"""参考实现的 Python 移植：决策 → 落盘 → 奖励结算编排（框架无关）。

行为与 js/src/router.js 一致（golden 对拍见 tests/test_core.py）。
LiteLLM / 其他网关适配层把"请求进入 / 响应结束 / 失败"翻译成 decide/settle 调用。
"""

import random
import time

from .classify import classify, features_of, FEATURE_TYPES
from .meta import DEFAULT_WEIGHTS, meta_pick
from .strategies import (
    apply_reward, correct_reward, recommend_knn, recommend_lin, recommend_rule,
    recommend_ucb, resolve_tier, reward_of,
)
from .store import Store

LIN_GRADUATION = 50    # LinUCB 毕业样本线
KNN_GRADUATION = 30    # k-NN 毕业经验线
DECISION_WINDOW = 200  # 内存中保留的最近决策数（用于 settle 匹配）
EXPLORATION_EPS = 0.08  # 档位级 ε 探索率（0 关闭）


def empty_tiers():
    return {"providers": [], "tiers": {"fast": [], "mid": [], "strong": []}}


def fresh_state():
    return {
        "mode": "shadow",  # shadow: 只记录不干预；active: 真实改写模型
        "seq": 0,
        "decisions": [],
        "ucb": {"total": 0, "arms": {}},
        "lin": {
            "total": 0,
            "tierN": {"fast": 0, "mid": 0, "strong": 0},
            "tierW": {"fast": [0.0] * 9, "mid": [0.0] * 9, "strong": [0.0] * 9},
        },
        "knn": {"pool": []},
        "exp3": {"total": 0, "linGraduated": False, "knnGraduated": False,
                 "weights": dict(DEFAULT_WEIGHTS)},
    }


def rebuild_features(decision):
    f = [1.0, decision["complexity"], min(decision.get("len") or 0, 4000) / 4000]
    for ty in FEATURE_TYPES:
        f.append(1.0 if decision["type"] == ty else 0.0)
    return f


class Router:
    def __init__(self, store=None, home=None, mode=None, model_tiers=None,
                 cross_provider=True, prices=None, rng=None, exploration=None):
        self.store = store or Store(home)
        self.cross_provider = cross_provider
        self.exploration = EXPLORATION_EPS if exploration is None else exploration
        self.model_tiers = model_tiers or empty_tiers()
        self.prices = prices
        self._rng = rng
        self.state = self.store.load_state() or fresh_state()
        if mode in ("active", "shadow"):
            self.set_mode(mode)

    @property
    def mode(self):
        return self.state["mode"]

    def set_mode(self, mode):
        if mode not in ("active", "shadow"):
            raise ValueError('mode must be "active" or "shadow"')

        def update(state):
            state["mode"] = mode
            return None, []

        self._update_state(update)

    def decide(self, text, provider=None, available_tiers=None):
        """输入本轮用户文本，返回路由决策 dict（含目标模型）。"""
        cls = classify(text)
        f = features_of(cls, text)
        tiers = list(available_tiers) if available_tiers else ["fast", "mid", "strong"]

        def update(state):
            recs = {
                "rule": recommend_rule(cls),
                "ucb": recommend_ucb(cls, state["ucb"], tiers),
                "lin": recommend_lin(cls, f, state["lin"], tiers),
                "knn": recommend_knn(cls, f, state["knn"], tiers),
            }

            state["exp3"]["linGraduated"] = state["lin"]["total"] >= LIN_GRADUATION
            state["exp3"]["knnGraduated"] = len(state["knn"]["pool"]) >= KNN_GRADUATION
            meta = meta_pick(recs, state["exp3"], self._rng)
            chosen_rec = meta["byName"].get(meta["chosen"]) or recs["rule"]
            tier = chosen_rec["tier"] or recs["rule"]["tier"]
            explored = False
            if self.exploration > 0 and len(tiers) > 1 and random.random() < self.exploration:
                tier = tiers[random.randrange(len(tiers))]
                explored = True
            resolved = resolve_tier(tier, provider, self.model_tiers,
                                    {"crossProvider": self.cross_provider})

            state["seq"] += 1
            decision = {
                "id": state["seq"],
                "ts": int(time.time() * 1000),
                "type": cls["type"],
                "complexity": cls["complexity"],
                "len": len(text or ""),
                "mode": state["mode"],
                "chosen": meta["chosen"],
                "pChosen": meta["ps"].get(meta["chosen"], 0),
                "pool": meta["pool"],
                "tier": tier,
                "used": resolved["used"],
                "provider": resolved["provider"],
                "model": resolved["target"],
                "note": resolved["note"] + (" [explore]" if explored else ""),
                "reason": (chosen_rec or {}).get("reason", ""),
                "settled": False,
                "train": state["mode"] == "active" and bool(resolved["target"]),
            }
            state["decisions"].append(decision)
            if len(state["decisions"]) > DECISION_WINDOW:
                state["decisions"].pop(0)
            return decision, [("decisions.jsonl", decision)]

        return self._update_state(update)

    def settle(self, decision_id, success=True, dt_ms=None, cost_yuan=0.0,
               tool_errors=0, retries=0):
        """结算奖励；train=false 时持久化观测但不更新飞轮。"""
        def update(state):
            d = next((x for x in state["decisions"]
                      if x["id"] == decision_id and not x["settled"]), None)
            if not d:
                return None, []
            d["settled"] = True
            tag = "clean-close" if success is not False else "failed"
            reward, breakdown = reward_of(
                {"toolErrors": tool_errors, "retries": retries, "costYuan": cost_yuan},
                tag, dt_ms)
            trained = bool(d.get("train", False))
            if trained:
                rec = {
                    "clsType": d["type"],
                    "ucbTier": d["used"],
                    "linTier": d["used"],
                    "f": rebuild_features(d),
                    "reward": reward,
                    "chosen": d["chosen"],
                    "pChosen": d["pChosen"],
                    "pool": d["pool"],
                }
                apply_reward(state, rec)
                d["linLr"] = rec["linLr"]
            d["reward"] = reward
            d["trained"] = trained
            log = {
                "decisionId": d["id"], "ts": int(time.time() * 1000),
                "reward": reward, "breakdown": breakdown, "mode": d["mode"],
                "trained": trained,
            }
            return {
                "reward": reward, "breakdown": breakdown,
                "tier": d["used"], "trained": trained,
            }, [("rewards.jsonl", log)]

        return self._update_state(update)

    def mark_no_train(self, decision_id):
        """Prevent an unsettled decision from training when its rewrite was not applied."""
        def update(state):
            d = next((x for x in state["decisions"]
                      if x["id"] == decision_id and not x["settled"]), None)
            if not d:
                return False, []
            d["train"] = False
            return True, []

        return self._update_state(update)

    def correct(self, decision_id, new_reward):
        """人类反馈修正（👍/👎）。"""
        def update(state):
            d = next((x for x in state["decisions"]
                      if x["id"] == decision_id and x["settled"]), None)
            if not d or not d.get("trained", d.get("train", d.get("mode") == "active")):
                return None, []
            rec = {
                "clsType": d["type"],
                "ucbTier": d["used"],
                "linTier": d["used"],
                "f": rebuild_features(d),
                "reward": d.get("reward", 0),
                "chosen": d["chosen"],
                "pChosen": d["pChosen"],
                "pool": d["pool"],
                "linLr": d.get("linLr"),
            }
            result = correct_reward(state, rec, new_reward)
            d["reward"] = new_reward
            return result, []

        return self._update_state(update)

    def _update_state(self, update):
        self.state, result = self.store.update_state(update, initial_state=self.state)
        return result
