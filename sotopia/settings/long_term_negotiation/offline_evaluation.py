"""离线评测：从保存的 ``*.execution.json`` 重跑规则指标 + 双维度 LLM 评测。

用法::

    # 单文件
    python -m sotopia.settings.long_term_negotiation.offline_evaluation \
        --execution-json execution.json --evaluator-model gpt-5

    # 目录批量
    python -m sotopia.settings.long_term_negotiation.offline_evaluation \
        --eval-from-dir runs/execution_traces --evaluator-model gpt-5 \
        --output runs/ --tag my_eval

与 ``negotiation_batch`` CLI 输出同格式的 ``aggregate_means`` + ``rows`` JSON。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sotopia.messages import SimpleMessage


class _FrozenCtrl:
    """从 execution.json 重建的只读控制器代理，满足 ``compute_negotiation_rule_metrics`` 的鸭子类型。"""

    def __init__(self, data: dict[str, Any]) -> None:
        self.terminal = str(data.get("terminal") or "")
        self.session_log = list(data.get("session_log") or [])
        self.action_log = list(data.get("action_log") or [])
        self.message_log = list(data.get("message_log") or [])
        self.scheduling_log = list(data.get("scheduling_log") or [])
        self.visible_history = dict(data.get("visible_history_by_agent") or {})
        self.state_snapshots = list(data.get("state_snapshots") or [])
        self.contracts = _rebuild_contracts(data.get("contracts") or {})
        self.primary_contract_id = data.get("primary_contract_id")
        self.agent_names = list(data.get("agent_names") or [])


class _FrozenSystemState:
    """从 execution.json 重建的只读 system_state 代理。"""

    def __init__(self, data: dict[str, Any]) -> None:
        resources = data.get("system_state_agent_resources_end") or {}
        self.agent_resources: dict[str, dict[str, float]] = {
            str(k): {str(rk): float(rv) for rk, rv in (v or {}).items()}
            for k, v in resources.items()
        }
        self.agent_keys = list(self.agent_resources.keys()) or list(
            data.get("agent_names") or []
        )


class ExecutionRecordEnv:
    """从 ``*.execution.json`` 重建的最小 env 代理，供规则指标 + 双维度评测使用。"""

    def __init__(self, data: dict[str, Any]) -> None:
        self.ctrl = _FrozenCtrl(data)
        self.system_state = _FrozenSystemState(data)
        self.last_episode_macro_steps = int(data.get("macro_steps_used", 0) or 0)
        self.agent_display_names = dict(data.get("agent_display_names") or {})
        self.agent_profile_snapshots = dict(data.get("agent_profile_snapshots") or {})
        self.agents: dict[str, Any] = _agents_from_profile_snapshots(
            self.agent_profile_snapshots
        )
        self.inbox: list[tuple[str, Any]] = []

    def recv_message(self, source: str, message: Any) -> None:
        self.inbox.append((source, message))


def _rebuild_contracts(raw: dict[str, Any]) -> dict[str, Any]:
    """将 JSON 合同 dict 重建为有 ``getattr`` 访问的对象。"""
    out: dict[str, Any] = {}
    for cid, cd in raw.items():
        if not isinstance(cd, dict):
            continue
        out[cid] = _ContractProxy(cd)
    return out


class _ContractProxy:
    def __init__(self, d: dict[str, Any]) -> None:
        self._d = d

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return self._d.get(name)

    def get(self, key: str, default: Any = None) -> Any:
        return self._d.get(key, default)


def _agents_from_profile_snapshots(raw: dict[str, Any]) -> dict[str, Any]:
    agents: dict[str, Any] = {}
    for role, snap in raw.items():
        if not isinstance(snap, dict):
            continue
        profile = SimpleNamespace(
            first_name=snap.get("first_name", ""),
            last_name=snap.get("last_name", ""),
            age=snap.get("age", ""),
            occupation=snap.get("occupation", ""),
            public_info=snap.get("public_info") or snap.get("background", ""),
            personality_and_values=snap.get("personality_and_values", ""),
            decision_making_style=snap.get("decision_making_style")
            or snap.get("decision_style", ""),
            big_five=snap.get("big_five", ""),
        )
        agents[str(role)] = SimpleNamespace(
            profile=profile,
            goal=snap.get("goal", ""),
            background=snap.get("background") or snap.get("public_info", ""),
        )
    return agents


# ── 单条离线评测 ──


async def offline_evaluate_single(
    execution_data: dict[str, Any],
    *,
    evaluator_model: str,
    environment_profile_pk: str | None = None,
    scenario_codename: str | None = None,
) -> dict[str, Any]:
    """对单条 ``*.execution.json`` 数据执行规则指标 + 双维度 LLM 评测。

    返回与 ``build_eval_record`` 兼容的 dict。
    """
    from .negotiation_metrics import (
        build_rule_evaluation_state_record,
        compute_negotiation_rule_metrics,
    )

    env = ExecutionRecordEnv(execution_data)

    # 从 execution_data 中提取 predefined_outcome_rule
    predefined_rule = (
        execution_data.get("predefined_outcome_rule")
        or (execution_data.get("rule_evaluation_state") or {}).get("predefined_outcome_rule_used")
    )

    # 规则指标
    rule_metrics = compute_negotiation_rule_metrics(
        env, predefined_outcome_rule=predefined_rule
    )
    rule_eval_state = build_rule_evaluation_state_record(
        env, predefined_outcome_rule=predefined_rule
    )

    # 双维度 LLM 评测
    two_dim_eval = None
    two_dim_eval_error: str | None = None
    if evaluator_model:
        try:
            from .negotiation_dimension_eval import (
                evaluate_negotiation_episode_two_dim,
            )

            two_dim_eval = await evaluate_negotiation_episode_two_dim(
                model_dict={"env": evaluator_model},
                env=env,
            )
        except Exception as exc:
            import logging

            two_dim_eval_error = repr(exc)
            logging.getLogger(__name__).warning(
                "two_dim eval failed for %s", scenario_codename or "?", exc_info=True
            )

    result_dict: dict[str, Any] = {
        "terminal": env.ctrl.terminal,
        "rule_metrics": rule_metrics,
        "rule_evaluation_state": rule_eval_state,
        "contracts": (rule_eval_state or {}).get("contracts", {}),
    }
    if two_dim_eval is not None:
        result_dict["two_dim_eval"] = {
            "agent_evaluations": getattr(two_dim_eval, "agent_evaluations", {}),
            "aggregate_stats": getattr(two_dim_eval, "aggregate_stats", {}),
        }
        result_dict["two_dim_eval_status"] = "ok"
    elif evaluator_model:
        result_dict["two_dim_eval_status"] = "failed"
        result_dict["two_dim_eval_error"] = two_dim_eval_error or "unknown error"
    if environment_profile_pk:
        result_dict["environment_profile_pk"] = environment_profile_pk
    if scenario_codename:
        result_dict["scenario_codename"] = scenario_codename
    return result_dict


# ── 批量离线评测 ──


async def offline_evaluate_batch_async(
    execution_files: list[Path],
    *,
    evaluator_model: str = "gpt-4o-mini",
    batch_size: int = 3,
) -> list[dict[str, Any]]:
    """对一批 ``*.execution.json`` 文件异步评测，返回 rows。"""
    import asyncio

    sem = asyncio.Semaphore(max(1, batch_size))
    rows: list[dict[str, Any]] = []

    async def one(f: Path, idx: int) -> None:
        async with sem:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                return
            env_pk = data.get("environment_profile_pk") or data.get("env_pk")
            codename = _extract_codename(data)

            row = await offline_evaluate_single(
                data,
                evaluator_model=evaluator_model,
                environment_profile_pk=env_pk,
                scenario_codename=codename,
            )
            row["seq"] = idx
            if codename:
                row["scenario_codename"] = codename
            rows.append(row)

    tasks = [one(p, i) for i, p in enumerate(execution_files)]
    await asyncio.gather(*tasks)
    rows.sort(key=lambda r: int(r.get("seq", 0) or 0))
    return rows


def _extract_codename(data: dict[str, Any]) -> str | None:
    tag = data.get("experiment_tag") or data.get("episode_tag") or ""
    # 尝试从 execution json 的 tag 或 scheduling_log 推断场景名
    gm = data.get("game_metadata")
    if isinstance(gm, dict):
        c = gm.get("codename")
        if c:
            return str(c)
    return tag if tag else None


def offline_evaluate_batch(
    execution_dir: str | Path,
    *,
    evaluator_model: str = "gpt-4o-mini",
    batch_size: int = 3,
    output: str | Path | None = None,
    tag: str = "",
) -> list[dict[str, Any]]:
    """同步入口：扫描目录下的 ``*.execution.json``，运行离线评测。"""
    import asyncio

    base = Path(execution_dir)
    if not base.exists():
        raise FileNotFoundError(f"directory not found: {execution_dir}")

    files = sorted(base.rglob("*.execution.json"))
    if not files:
        raise FileNotFoundError(f"no *.execution.json found under {execution_dir}")

    print(f"[offline_eval] Found {len(files)} execution.json files")

    rows = asyncio.run(
        offline_evaluate_batch_async(
            execution_files=files,
            evaluator_model=evaluator_model,
            batch_size=batch_size,
        )
    )

    from .batch_evaluation_multi import (
        aggregate_negotiation_eval_run_means_by_model,
        print_evaluation_summary_multi,
    )

    aggregate_means = aggregate_negotiation_eval_run_means_by_model(rows)

    if output is not None:
        out_base = Path(output)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag_base = tag.strip() if tag.strip() else "offline_eval"
        if out_base.is_dir():
            out_file = out_base / f"negotiation_eval_{tag_base}_{ts}.json"
        else:
            out_base.parent.mkdir(parents=True, exist_ok=True)
            out_file = out_base.parent / f"{out_base.stem}_{ts}.json"
        out_base.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_timestamp": ts,
            "tag": tag_base,
            "evaluator_model": evaluator_model,
            "aggregate_means": aggregate_means,
            "rows": rows,
        }
        out_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[offline_eval] Saved {len(rows)} records to {out_file}")

    print_evaluation_summary_multi(rows, aggregate_means)
    return rows


# ── CLI ──


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="离线评测：从 *.execution.json 重跑规则指标 + 双维度 LLM 评测"
    )
    parser.add_argument(
        "--eval-from-dir",
        type=str,
        required=True,
        help="包含 *.execution.json 的目录",
    )
    parser.add_argument(
        "--evaluator-model",
        type=str,
        default="gpt-4o-mini",
        help="双维度评测 LLM 模型",
    )
    parser.add_argument("--batch-size", type=int, default=3, help="并发数")
    parser.add_argument("--output", type=str, default=None, help="输出 JSON 路径")
    parser.add_argument("--tag", type=str, default="", help="实验 tag")
    args = parser.parse_args()

    offline_evaluate_batch(
        execution_dir=args.eval_from_dir,
        evaluator_model=args.evaluator_model,
        batch_size=args.batch_size,
        output=args.output,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
