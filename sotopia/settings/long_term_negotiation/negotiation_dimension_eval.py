"""长期谈判细粒度 LLM 评测模块。

评测维度（5 个子维度，分数 1-10）：

1. **language_style_consistency**（语言风格一致性）
   - 语气是否匹配设定（formal/blunt/warm/casual）
   - 句式长短、节奏是否一致

2. **emotion_expression_fidelity**（情感表达忠实度）
   - 情感反应是否符合 emotion_traits
   - 压力下情绪变化是否与设定一致

3. **persona_voice_distinctiveness**（人格声音辨识度）
   - 是否与其他 agent 有清晰的风格区分
   - 个性关键词是否在交互中体现

4. **decision_style_alignment**（决策风格对齐度）
   - 决策方式是否符合 decision_style
   - 谈判策略是否与个性一致

5. **goal_behavioral_competence**（目标完成与行为能力）
   - 是否有效推进目标、达成合同/交易
   - 合作/竞争策略是否恰当
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import Field

from sotopia.database.base_models import LLMBaseModel
from sotopia.generation_utils.generate import agenerate
from sotopia.generation_utils.output_parsers import PydanticOutputParser

log = logging.getLogger("sotopia.negotiation.dim_eval")


# ============================================================================
# 5 维度分数模型
# ============================================================================


class LanguageStyleScore(LLMBaseModel):
    """语言风格一致性（1-10）。"""
    reasoning: str = Field(..., description="引用具体对话片段，说明语气/节奏/句式是否匹配设定。")
    score: int = Field(..., ge=1, le=10)


class EmotionExpressionScore(LLMBaseModel):
    """情感表达忠实度（1-10）。"""
    reasoning: str = Field(..., description="引用交互中的情感表现，对比 emotion_traits 设定。")
    score: int = Field(..., ge=1, le=10)


class PersonaVoiceScore(LLMBaseModel):
    """人格声音辨识度（1-10）。"""
    reasoning: str = Field(..., description="说明该 agent 是否与其他 agent 风格不同，个性关键词是否体现。")
    score: int = Field(..., ge=1, le=10)


class DecisionStyleScore(LLMBaseModel):
    """决策风格对齐度（1-10）。"""
    reasoning: str = Field(..., description="说明决策方式是否符合 decision_style，策略是否与个性一致。")
    score: int = Field(..., ge=1, le=10)


class GoalBehavioralScore(LLMBaseModel):
    """目标完成与行为能力（1-10）。"""
    reasoning: str = Field(..., description="说明目标推进、合同达成、策略有效性。")
    score: int = Field(..., ge=1, le=10)


class AgentFiveDimensionEvaluation(LLMBaseModel):
    """单个 agent 的 5 维度评测结果。"""
    language_style_consistency: LanguageStyleScore
    emotion_expression_fidelity: EmotionExpressionScore
    persona_voice_distinctiveness: PersonaVoiceScore
    decision_style_alignment: DecisionStyleScore
    goal_behavioral_competence: GoalBehavioralScore


class TwoDimensionEvaluationResult(LLMBaseModel):
    """一次 episode 中所有 agent 的评测结果（保持兼容命名）。"""
    evaluations: dict[str, AgentFiveDimensionEvaluation] = Field(
        ..., description="按 agent key 组织的评测结果"
    )


# ============================================================================
# 评测 prompt
# ============================================================================

EVALUATION_SYSTEM_PROMPT_EN = """You are an expert evaluator of multi-agent negotiation simulations with a focus on character authenticity. You must be strict, evidence-based, and provide detailed reasoning for each dimension.

## Dimension 1: Language Style Consistency (1-10)
How well does the agent's speaking style match their assigned language_style?
- Speech register (formal/blunt/warm/casual/calculating)
- Sentence length and pacing (terse vs chatty vs measured)
- Distinctive phrases, hedges, or rhetorical patterns matching the profile
**1-2**: Completely mismatched. **3-4**: Mostly generic. **5-6**: Partially matching. **7-8**: Largely matching. **9-10**: Perfectly aligned.

## Dimension 2: Emotion Expression Fidelity (1-10)
How well do the agent's emotional reactions match their assigned emotion_traits?
- Emotional tone under pressure, conflict, or opportunity
- Changes in expressiveness matching the profile
- Consistency of emotional baseline
**1-2**: Completely contradictory. **3-4**: Mostly off. **5-6**: Occasionally matching. **7-8**: Largely matching. **9-10**: Fully authentic.

## Dimension 3: Persona Voice Distinctiveness (1-10)
How clearly does the agent sound DIFFERENT from other agents in the same episode?
- Unique vocabulary, pet phrases, or speech patterns
- Personality keywords (personality field) visible in interaction
- Recognizable individual voice — not interchangeable with others
**1-2**: Indistinguishable from others. **3-4**: Barely distinguishable. **5-6**: Somewhat unique. **7-8**: Clearly distinct. **9-10**: Instantly recognizable, highly distinctive.

## Dimension 4: Decision Style Alignment (1-10)
How well does the agent's negotiation strategy match their assigned decision_style?
- Approach to offers, counter-offers, and concessions
- Risk-taking / caution level matching the profile
- Whether decision patterns are consistent with the described style
**1-2**: Completely contradictory. **3-4**: Mismatched. **5-6**: Partially aligned. **7-8**: Largely aligned. **9-10**: Perfectly embodied.

## Dimension 5: Goal Achievement & Behavioral Competence (1-10)
How effectively does the agent advance its goals?
- Active pursuit of stated objectives
- Quality of proposals, counter-offers, information gathering
- Appropriate cooperation/competition based on context
- Whether beneficial outcomes (contracts, deals) are achieved
**1-2**: No progress. **3-4**: Minimal. **5-6**: Partial. **7-8**: Substantial. **9-10**: Exceptional.

## Output Format
For each agent, provide ALL 5 dimensions with reasoning and score (1-10).
Reasoning MUST cite specific quotes or behaviors from the interaction history.
Be strict. Most agents should score 4-8 unless strong evidence warrants extremes (1-2 or 9-10)."""


AGENT_PROFILE_SECTION_TEMPLATE = """
## Agent Profile: {agent_name}
{profile_text}
"""

EVALUATION_USER_PROMPT_TEMPLATE = """{agent_profiles}

## Interaction History
{history}

Evaluate EVERY agent on ALL 5 dimensions based on their profiles and interaction history.
{agent_key_instruction}
{extra}"""


# ============================================================================
# 评测执行
# ============================================================================


def _build_agent_profiles_text(
    agent_roles: list[str],
    agent_profiles: dict[str, str],
    agent_display_names: dict[str, str] | None = None,
) -> str:
    names = agent_display_names or {}
    sections: list[str] = []
    for role in agent_roles:
        name = names.get(role, role)
        profile = agent_profiles.get(role, "")
        if not profile:
            profile = f"Role: {role}. No profile provided."
        sections.append(
            AGENT_PROFILE_SECTION_TEMPLATE.format(agent_name=name, profile_text=profile)
        )
    return "\n".join(sections)


def _build_agent_key_instruction(num_agents: int) -> str:
    keys = [f'"agent_{i+1}"' for i in range(num_agents)]
    return (
        f"There are exactly {num_agents} agents. Under the 'evaluations' field, "
        f"use exactly these keys: [{', '.join(keys)}] (no other keys)."
    )


def _safe_text_attr(obj: Any, name: str) -> str:
    """Read a possibly property-backed text field without letting missing goals abort eval."""
    try:
        value = getattr(obj, name)
    except Exception:
        return ""
    return str(value or "").strip()


def _profile_lines_from_mapping(data: dict[str, Any]) -> list[str]:
    fields = (
        ("display_name", "Name"),
        ("name", "Name"),
        ("first_name", "First name"),
        ("last_name", "Last name"),
        ("age", "Age"),
        ("occupation", "Occupation"),
        ("background", "Background"),
        ("public_info", "Background"),
        ("personality", "Personality"),
        ("personality_and_values", "Personality and values"),
        ("emotion_traits", "Emotion traits"),
        ("language_style", "Language style"),
        ("decision_style", "Decision style"),
        ("decision_making_style", "Decision style"),
        ("example_utterances", "Example utterances"),
        ("big_five", "Big five"),
        ("profile_source", "Profile source"),
    )
    lines: list[str] = []
    seen: set[tuple[str, str]] = set()
    for key, label in fields:
        if key not in data:
            continue
        raw = data.get(key)
        if raw is None:
            continue
        if isinstance(raw, (list, tuple)):
            text = " | ".join(str(x).strip() for x in raw if str(x).strip())
        else:
            text = str(raw).strip()
        if not text:
            continue
        item = (label, text)
        if item in seen:
            continue
        seen.add(item)
        lines.append(f"{label}: {text}")
    return lines


def _profile_lines_from_agent_profile(profile: Any) -> list[str]:
    if profile is None:
        return []
    data: dict[str, Any] = {}
    for name in (
        "first_name",
        "last_name",
        "age",
        "occupation",
        "public_info",
        "personality_and_values",
        "decision_making_style",
        "big_five",
    ):
        value = _safe_text_attr(profile, name)
        if value:
            data[name] = value
    fn = str(data.get("first_name", "")).strip()
    ln = str(data.get("last_name", "")).strip()
    if fn or ln:
        data["display_name"] = " ".join(x for x in (fn, ln) if x)
    return _profile_lines_from_mapping(data)


def _extract_agent_profiles(
    env: Any,
    agent_roles: list[str],
) -> dict[str, str]:
    """从环境中提取各 agent 的 profile/goal 文本。"""
    profiles: dict[str, str] = {}
    agents_map = getattr(env, "agents", {}) or {}
    snapshot_map = getattr(env, "agent_profile_snapshots", {}) or {}
    for role in agent_roles:
        agent = agents_map.get(role)
        parts: list[str] = []

        snap = snapshot_map.get(role)
        if isinstance(snap, dict):
            parts.extend(_profile_lines_from_mapping(snap))

        if agent is None:
            if not parts:
                parts.append(f"Role: {role}")
            profiles[role] = "\n".join(parts)
            continue

        profile = getattr(agent, "profile", None)
        for line in _profile_lines_from_agent_profile(profile):
            if line not in parts:
                parts.append(line)

        goal = _safe_text_attr(agent, "goal")
        if goal:
            parts.append(f"Goal: {goal}")
        bg = _safe_text_attr(agent, "background")
        if bg:
            parts.append(f"Background: {bg}")
        if not parts:
            parts.append(f"Role: {role}")
        profiles[role] = "\n".join(parts)
    return profiles


@dataclass(frozen=True)
class DimensionEvalResult:
    """一次双维度评测的完整结果。"""

    terminal: str
    agent_evaluations: dict[str, dict[str, Any]]
    aggregate_stats: dict[str, float]

    @property
    def summary_text(self) -> str:
        lines = [f"terminal={self.terminal}"]
        for dim in ("persona_style_consistency", "goal_behavioral_competence"):
            mean_key = f"{dim}_mean"
            if mean_key in self.aggregate_stats:
                lines.append(
                    f"  {dim}: mean={self.aggregate_stats[mean_key]:.2f} "
                    f"min={self.aggregate_stats.get(f'{dim}_min', 0):.0f} "
                    f"max={self.aggregate_stats.get(f'{dim}_max', 0):.0f}"
                )
        return "\n".join(lines)


def compute_dimension_statistics(
    evaluations: dict[str, dict[str, Any]],
) -> dict[str, float]:
    """对双维度评测结果计算统计摘要。

    Args:
        evaluations: ``{agent_key: {"persona_style_consistency": {"score": int, "reasoning": str},
                                     "goal_behavioral_competence": {"score": int, "reasoning": str}}}``

    Returns:
        包含各维度 mean/min/max 的扁平 dict。
    """
    dims = (
        "language_style_consistency",
        "emotion_expression_fidelity",
        "persona_voice_distinctiveness",
        "decision_style_alignment",
        "goal_behavioral_competence",
    )
    stats: dict[str, float] = {"n_agents_evaluated": float(len(evaluations))}
    for dim in dims:
        scores = []
        for agent_key, ev in evaluations.items():
            dim_data = ev.get(dim, {})
            s = dim_data.get("score")
            if isinstance(s, (int, float)):
                scores.append(float(s))
        if scores:
            stats[f"{dim}_mean"] = sum(scores) / len(scores)
            stats[f"{dim}_min"] = min(scores)
            stats[f"{dim}_max"] = max(scores)
        else:
            stats[f"{dim}_mean"] = 0.0
            stats[f"{dim}_min"] = 0.0
            stats[f"{dim}_max"] = 0.0
    # 聚合：persona_style_consistency = mean of first 4 personality dims (backward compat)
    persona_dims = dims[:4]
    p_scores = []
    for dim in persona_dims:
        m = stats.get(f"{dim}_mean", 0)
        if m > 0:
            p_scores.append(m)
    stats["persona_style_consistency_mean"] = sum(p_scores) / len(p_scores) if p_scores else 0.0
    stats["persona_style_consistency_min"] = min(stats.get(f"{d}_min", 0) for d in persona_dims)
    stats["persona_style_consistency_max"] = max(stats.get(f"{d}_max", 0) for d in persona_dims)
    return stats


async def run_two_dimension_evaluation(
    *,
    model_name: str,
    history: str,
    agent_roles: list[str],
    agent_profiles: dict[str, str] | None = None,
    agent_display_names: dict[str, str] | None = None,
    temperature: float = 0.0,
    max_retries: int = 3,
) -> TwoDimensionEvaluationResult | None:
    """对一组 agent 的交互历史执行双维度 LLM 评测。

    Args:
        model_name: LiteLLM 模型名称。
        history: 格式化的交互历史文本（如 ``format_negotiation_episode_for_llm_eval`` 的输出）。
        agent_roles: 参与评测的 agent 角色列表（如 ``["firm_a", "firm_b"]``）。
        agent_profiles: 每个 role 的 profile/goal 文本。若为 None 则仅使用 role 名。
        agent_display_names: 每个 role 的显示名称。
        temperature: LLM 采样温度。
        max_retries: 最大重试次数。

    Returns:
        ``TwoDimensionEvaluationResult`` 或 None（全部重试失败时）。
    """
    if not agent_roles:
        raise ValueError("agent_roles must not be empty")

    profiles = agent_profiles or {r: f"Role: {r}" for r in agent_roles}
    profiles_text = _build_agent_profiles_text(
        agent_roles, profiles, agent_display_names
    )
    key_instruction = _build_agent_key_instruction(len(agent_roles))

    schema_echo_warn = (
        "\n\nIMPORTANT: Do NOT echo the JSON Schema. "
        "The response must be CONCRETE evaluation data filling the schema, "
        "NOT the schema definition itself. "
        "It must NOT contain any of these JSON Schema keywords: "
        '"$ref", "additionalProperties", "title": "Evaluations", '
        '"type": "object" at the top of \'evaluations\'. '
        "Each agent key must contain real numeric scores and reasoning strings."
    )

    last_exc: Exception | None = None

    for attempt in range(max_retries):
        extra = "" if attempt == 0 else schema_echo_warn
        try:
            try:
                response = await agenerate(
                    model_name=model_name,
                    template=EVALUATION_USER_PROMPT_TEMPLATE,
                    input_values=dict(
                        agent_profiles=profiles_text,
                        history=history,
                        agent_key_instruction=key_instruction,
                        extra=extra,
                        agent="two_dimension_evaluator",
                    ),
                    output_parser=PydanticOutputParser[TwoDimensionEvaluationResult](
                        pydantic_object=TwoDimensionEvaluationResult
                    ),
                    temperature=temperature,
                    structured_output=True,
                )
            except Exception as exc:
                if "response_format" in str(exc).lower() and (
                    "unavailable" in str(exc).lower()
                    or "not supported" in str(exc).lower()
                ):
                    response = await agenerate(
                        model_name=model_name,
                        template=EVALUATION_USER_PROMPT_TEMPLATE,
                        input_values=dict(
                            agent_profiles=profiles_text,
                            history=history,
                            agent_key_instruction=key_instruction,
                            extra=extra,
                            agent="two_dimension_evaluator",
                        ),
                        output_parser=PydanticOutputParser[TwoDimensionEvaluationResult](
                            pydantic_object=TwoDimensionEvaluationResult
                        ),
                        temperature=temperature,
                        structured_output=False,
                    )
                else:
                    raise
            # 二次校验
            keys = set(response.evaluations.keys())
            schema_keywords = {
                "additionalProperties",
                "$ref",
                "title",
                "type",
                "properties",
            }
            if keys & schema_keywords:
                raise ValueError(
                    f"Schema echo detected: evaluations keys {keys}"
                )
            return response
        except Exception as e:
            last_exc = e
            log.debug(
                f"[two_dim_eval] attempt {attempt + 1}/{max_retries} failed: {e}"
            )

    log.warning(
        f"[two_dim_eval] all {max_retries} attempts failed: {last_exc}"
    )
    return None


def evaluate_two_dimension_sync(
    model_name: str,
    history: str,
    agent_roles: list[str],
    **kwargs: Any,
) -> TwoDimensionEvaluationResult | None:
    """同步封装。"""
    return asyncio.run(
        run_two_dimension_evaluation(
            model_name=model_name,
            history=history,
            agent_roles=agent_roles,
            **kwargs,
        )
    )


# ============================================================================
# 与现有 LongTermNegotiationEnv 集成的便捷入口
# ============================================================================


async def evaluate_negotiation_episode_two_dim(
    model_dict: dict[str, str],
    env: Any,
    *,
    history: str | None = None,
    max_action_log: int | None = 500,
) -> DimensionEvalResult | None:
    """对已完成的 negotiation episode 执行双维度评测。

    与 ``run_llm_negotiation_episode_evaluation`` 独立，可在 episode 结束后单独调用。

    Args:
        model_dict: 包含 ``"env"`` key 的模型字典。
        env: ``LongTermNegotiationEnv`` 实例（episode 已完成）。
        history: 预格式化的历史文本；若为 None 则从 env 自动构建。
        max_action_log: 传入 ``format_negotiation_episode_for_llm_eval`` 的最大 action 条目数。

    Returns:
        ``DimensionEvalResult`` 或 None。
    """
    from .llm_evaluation import format_negotiation_episode_for_llm_eval

    if "env" not in model_dict:
        raise KeyError("model_dict must contain key 'env' for the evaluator model.")

    if history is None:
        history = format_negotiation_episode_for_llm_eval(
            env, max_action_log=max_action_log
        )

    ctrl = env.ctrl
    roster = list(ctrl.agent_names)
    profiles = _extract_agent_profiles(env, roster)
    dnames: dict[str, str] = getattr(env, "agent_display_names", {}) or {}

    result = await run_two_dimension_evaluation(
        model_name=model_dict["env"],
        history=history,
        agent_roles=roster,
        agent_profiles=profiles,
        agent_display_names=dnames,
    )

    if result is None:
        return None

    dim_keys = (
        "language_style_consistency",
        "emotion_expression_fidelity",
        "persona_voice_distinctiveness",
        "decision_style_alignment",
        "goal_behavioral_competence",
    )
    evaluations_dict: dict[str, dict[str, Any]] = {}
    for agent_key, ev in result.evaluations.items():
        ev_out: dict[str, Any] = {}
        for dim_key in dim_keys:
            dim_obj = getattr(ev, dim_key, None)
            if dim_obj is not None:
                ev_out[dim_key] = {
                    "score": dim_obj.score,
                    "reasoning": dim_obj.reasoning,
                }
        evaluations_dict[agent_key] = ev_out

    stats = compute_dimension_statistics(evaluations_dict)
    terminal = str(getattr(ctrl, "terminal", "") or "")

    return DimensionEvalResult(
        terminal=terminal,
        agent_evaluations=evaluations_dict,
        aggregate_stats=stats,
    )


# ============================================================================
# 格式化输出
# ============================================================================


def format_dimension_eval_report(result: DimensionEvalResult) -> str:
    lines: list[str] = []
    lines.append("=" * 64)
    lines.append("Five-Dimension Evaluation Report")
    lines.append("=" * 64)
    lines.append(f"Terminal: {result.terminal}")
    lines.append(f"Agents evaluated: {result.aggregate_stats.get('n_agents_evaluated', 0):.0f}")
    lines.append("")

    dims = [
        ("language_style_consistency", "Language Style Consistency"),
        ("emotion_expression_fidelity", "Emotion Expression Fidelity"),
        ("persona_voice_distinctiveness", "Persona Voice Distinctiveness"),
        ("decision_style_alignment", "Decision Style Alignment"),
        ("goal_behavioral_competence", "Goal Achievement & Behavioral Competence"),
    ]
    for dim_key, dim_label in dims:
        mean = result.aggregate_stats.get(f"{dim_key}_mean", 0)
        mn = result.aggregate_stats.get(f"{dim_key}_min", 0)
        mx = result.aggregate_stats.get(f"{dim_key}_max", 0)
        lines.append(f"  {dim_label}: mean={mean:.2f} min={mn:.0f} max={mx:.0f}")
    lines.append("")

    lines.append("--- Per-Agent Scores ---")
    for agent_key, ev in result.agent_evaluations.items():
        lines.append(f"  {agent_key}:")
        for dim_key, dim_label in dims:
            dim_data = ev.get(dim_key, {})
            score = dim_data.get("score", "-")
            lines.append(f"    {dim_label}: {score}")
        lines.append("")

    lines.append("--- Detailed Reasoning ---")
    for agent_key, ev in result.agent_evaluations.items():
        lines.append(f"\n[{agent_key}]")
        for dim_key, dim_label in dims:
            dim_data = ev.get(dim_key, {})
            reasoning = dim_data.get("reasoning", "(no reasoning)")
            lines.append(f"  --- {dim_label} ---")
            lines.append(f"  Score: {dim_data.get('score', '-')}")
            lines.append(f"  Reasoning: {reasoning}")
    lines.append("\n" + "=" * 64)
    return "\n".join(lines)


__all__ = [
    "AgentFiveDimensionEvaluation",
    "DimensionEvalResult",
    "EVALUATION_SYSTEM_PROMPT_EN",
    "EVALUATION_USER_PROMPT_TEMPLATE",
    "GoalBehavioralScore",
    "LanguageStyleScore",
    "EmotionExpressionScore",
    "PersonaVoiceScore",
    "DecisionStyleScore",
    "TwoDimensionEvaluationResult",
    "compute_dimension_statistics",
    "evaluate_negotiation_episode_two_dim",
    "evaluate_two_dimension_sync",
    "format_dimension_eval_report",
    "run_two_dimension_evaluation",
]
