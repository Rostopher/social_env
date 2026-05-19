"""LLM 驱动的谈判人格画像：参考 AgentEvolver profile 格式（en/profiles）。

- 角色键 ``firm_a`` / ``firm_b`` / ``firm_c`` / ``firm_d`` 仅用于规则世界寻位
- 落库 ``AgentProfile`` 为**自然人**：人名、年龄、职业、个性
- 格式对齐 AgentEvolver：Age / Background / Personality / Emotion Traits / Decision Style / Language Style / Example Utterances
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any, ClassVar, Sequence

from pydantic import BaseModel, Field

from sotopia.database import AgentProfile
from sotopia.generation_utils.generate import agenerate
from sotopia.generation_utils.output_parsers import PydanticOutputParser

from .roles import CANONICAL_NEGOTIATION_ROSTER, FIRM_ROLES_ORDER, ROLE_SUMMARY_EN

DEFAULT_COMPANY_LLM_ROLES: tuple[str, ...] = tuple(FIRM_ROLES_ORDER)


class LLMNegotiationAgentDraft(BaseModel):
    """谈判主谈人画像（自然人），字段对齐 AgentEvolver 格式。"""

    OPENAI_DISABLE_STRICT_JSON_SCHEMA: ClassVar[bool] = True

    first_name: str = Field(
        description="Realistic given name (max 12 chars). No corporate/institutional words."
    )
    last_name: str = Field(
        description="Realistic surname (max 16 chars). No company suffixes."
    )
    age: int = Field(default=42, description="Adult age in [25, 65].")
    occupation: str = Field(
        description="Concrete daily-life job, e.g. 'wet-market produce stall owner', 'dorm bulk-buy treasurer'."
    )
    gender: str = Field(default="unknown")
    gender_pronoun: str = Field(default="they/them")
    background: str = Field(
        description=(
            "One paragraph about the person's life experience, career path, "
            "and what brought them to this negotiation. Natural character profile style."
        )
    )
    personality: str = Field(
        description="3-5 short keyword descriptors, e.g. 'Logical, cautious, reserved'."
    )
    emotion_traits: str = Field(
        description="How emotions manifest, e.g. 'Low emotional variance; becomes calmer under pressure'."
    )
    decision_style: str = Field(
        description="Decision-making approach, e.g. 'Collect evidence -> analyze patterns -> decide'."
    )
    language_style: str = Field(
        description="Bullet-point list of spoken language habits, e.g. 'Uses structured reasoning', 'Minimal emotional words'."
    )
    example_utterances: list[str] = Field(
        default_factory=list,
        description="3-4 example sentences in the person's natural voice.",
    )
    secret: str = Field(
        default="",
        description="Non-public personal preference or private BATNA hint; may be empty.",
    )
    risk_preference: str = Field(
        default="neutral",
        description="Risk attitude: 'averse', 'neutral', or 'seeking'. MUST vary across roles.",
    )
    initial_reputation: float = Field(
        default=50.0,
        description="Initial reputation 0-100. High (70-90) incumbents; medium (40-60) regular; low (15-35) newcomers.",
    )
    resource_modifiers: dict[str, float] = Field(
        default_factory=dict,
        description="cash multiplier (0.5-1.5), optional short_term_debt_due multiplier.",
    )


# ── LLM Prompt（AgentEvolver 格式）────────────────────────────────────────────

_PROMPT_TEMPLATE = """Generate a fictional character profile for a human negotiator in a multi-day market negotiation simulator.

The profile format follows the AgentEvolver character schema. Each field describes a specific person (stall owner, buyer, vendor, etc.) — NOT a company or institution.

Role context (for positioning only, do NOT output in any field): {role} — {role_hint}
Experiment tag: {tag}
Persona direction: {diversity_brief}

Output ONLY a JSON object with these exact keys:

{{
  "first_name": "...",
  "last_name": "...",
  "age": 42,
  "occupation": "...",
  "gender": "...",
  "gender_pronoun": "...",
  "background": "...",
  "personality": "Logical, cautious, reserved",
  "emotion_traits": "Low emotional variance; becomes calmer under pressure",
  "decision_style": "Collect evidence -> analyze patterns -> decide",
  "language_style": "Uses structured reasoning\\nMinimal emotional words\\nFrequently references evidence",
  "example_utterances": ["Based on the previous round...", "I don't think we have enough information..."],
  "secret": "",
  "risk_preference": "neutral",
  "initial_reputation": 50.0,
  "resource_modifiers": {{"cash": 1.0}}
}}

Constraints:
- first_name <= 12 chars; last_name <= 16 chars; ASCII-friendly
- background: natural paragraph about life/career
- personality: 3-5 keyword descriptors (e.g. "Passionate, impulsive, confident")
- emotion_traits: how emotions manifest (e.g. "Highly expressive; reactive")
- decision_style: one line about approach (e.g. "Quick, bold decisions")
- language_style: bullet points joined by \\n (e.g. "Strong opinions\\nEmotional emphasis")
- example_utterances: 3-4 natural spoken sentences
- risk_preference / initial_reputation / resource_modifiers MUST vary across roles in the same batch
- No corporate words in names; no sensitive personal data

Reference field semantics:
{format_instructions}
"""


# ── Persona Archetypes（简化为 AgentEvolver 风格）─────────────────────────────

_PERSONA_ARCHETYPES: tuple[dict[str, str], ...] = (
    {
        "label": "decisive-competitor",
        "personality": "Confident, persuasive, dominant",
        "emotion": "Expressive; becomes enthusiastic when leading",
        "style": "Intuition + social influence",
        "language": "Encouraging tone\\nDirect persuasion\\nUses inclusive words",
    },
    {
        "label": "risk-averse-stabilizer",
        "personality": "Serious, decisive, structured",
        "emotion": "Controlled emotions; firm tone",
        "style": "Minimize risk",
        "language": "Short and direct\\nCommand-like statements\\nMinimal explanation",
    },
    {
        "label": "analytical-strategist",
        "personality": "Analytical, precise, objective",
        "emotion": "Emotionally neutral",
        "style": "Probability-based",
        "language": "Mentions likelihoods\\nStructured analysis",
    },
    {
        "label": "relational-mediator",
        "personality": "Observant, thoughtful, empathetic",
        "emotion": "Sensitive to emotional cues",
        "style": "Behavioral interpretation",
        "language": "Mentions emotional signals\\nAnalytical but soft tone",
    },
    {
        "label": "opportunistic-bargainer",
        "personality": "Passionate, impulsive, confident",
        "emotion": "Highly expressive; reactive",
        "style": "Quick, bold decisions",
        "language": "Strong opinions\\nEmotional emphasis",
    },
    {
        "label": "principled-guardian",
        "personality": "Assertive, analytical, confrontational",
        "emotion": "Calm but sharp when questioning others",
        "style": "Identify contradictions",
        "language": "Uses rhetorical questions\\nLogical challenges\\nPrecise wording",
    },
    {
        "label": "wet-market-hawker",
        "personality": "Playful, expressive, spontaneous",
        "emotion": "High emotional variability; easily excited",
        "style": "Gut feeling",
        "language": "Casual tone\\nHumor and exaggeration\\nExpressive reactions",
    },
    {
        "label": "chatty-auntie-vendor",
        "personality": "Imaginative, intuitive, unconventional",
        "emotion": "Emotional fluctuations; expressive",
        "style": "Intuition-driven",
        "language": "Uses metaphors\\nAbstract descriptions",
    },
    {
        "label": "superstitious-elder",
        "personality": "Logical, cautious, reserved",
        "emotion": "Low emotional variance; becomes calmer under pressure",
        "style": "Collect evidence -> analyze patterns -> decide",
        "language": "Uses structured reasoning\\nMinimal emotional words\\nFrequently references evidence",
    },
    {
        "label": "introverted-hesitant",
        "personality": "Introverted, cautious, hesitant",
        "emotion": "Nervous when speaking; avoids confrontation",
        "style": "Follows trusted players",
        "language": "Short sentences\\nHesitation words\\nUncertain tone",
    },
)


def _archetype_briefs_for_roles(roles: Sequence[str], *, tag: str) -> dict[str, str]:
    role_list = list(roles)
    if not role_list:
        return {}
    h = hashlib.sha1(tag.encode("utf-8")).hexdigest()
    offset = int(h[:8], 16) % len(_PERSONA_ARCHETYPES)
    out: dict[str, str] = {}
    for i, role in enumerate(role_list):
        a = _PERSONA_ARCHETYPES[(offset + i) % len(_PERSONA_ARCHETYPES)]
        out[role] = (
            f"{a['label']}; personality={a['personality']}; "
            f"emotion={a['emotion']}; style={a['style']}"
        )
    return out


# ── Fallback 自然人设（AgentEvolver 格式）─────────────────────────────────────

DEFAULT_HUMAN_PERSONAS: dict[str, dict[str, Any]] = {
    "firm_a": {
        "first_name": "Riley", "last_name": "Carter", "age": 41,
        "occupation": "Neighborhood canteen buyer / household budget lead",
        "gender": "nonbinary", "gender_pronoun": "they/them",
        "background": "Runs a tight morning shopping route; compares three stalls by weight, freshness, and who throws in scallions without being asked. Skeptical of slick talk, loyal when treated fair.",
        "personality": "Pragmatic, clock-aware, loyal",
        "emotion_traits": "Even-tempered; slightly impatient when hungry",
        "decision_style": "Calendar-aware; writes quantities on a phone note; switches to formal moves when locking a bundle",
        "language_style": "Direct questions\\nReferences yesterday's price\\nShort sentences",
        "example_utterances": [
            "How much did you quote me yesterday?",
            "I need the same bundle, delivery by noon.",
            "If you can match their price, I'll take two."
        ],
        "secret": "",
    },
    "firm_b": {
        "first_name": "Jordan", "last_name": "Hayes", "age": 47,
        "occupation": "Wet-market produce stall owner",
        "gender": "female", "gender_pronoun": "she/her",
        "background": "Third-generation lane regular; knows which hours foot traffic peaks and which neighbor undercuts on leafy greens. Talks fast when nervous, slower when building trust.",
        "personality": "Warm with regulars, sharp with strangers",
        "emotion_traits": "Expressive; mood affects pricing",
        "decision_style": "Anchors with round numbers; uses formal moves after informal haggling",
        "language_style": "Warm greetings\\nPrice anchoring\\nOccasional flattery",
        "example_utterances": [
            "Morning! Fresh batch today, just for you.",
            "I can do ten per box, no less.",
            "Come on, you know I always give you the good stuff."
        ],
        "secret": "",
    },
    "firm_c": {
        "first_name": "Avery", "last_name": "Singh", "age": 38,
        "occupation": "Night-market challenger vendor",
        "gender": "female", "gender_pronoun": "she/her",
        "background": "Newer stall with flexible sourcing; stacks bundles loudly, sometimes overpromises delivery then negotiates extensions. Reads who is in a hurry versus browsing.",
        "personality": "Opportunistic but fair",
        "emotion_traits": "Energetic; bursts of enthusiasm then calm",
        "decision_style": "Verbal offers then silence; locks terms with structured moves",
        "language_style": "Loud pitches\\nQuick concessions\\nPersonal anecdotes",
        "example_utterances": [
            "Try before you buy — here, take a sample!",
            "OK, OK, just for you, special price tonight.",
            "You know my stall is the only one open this late."
        ],
        "secret": "",
    },
    "firm_d": {
        "first_name": "Cameron", "last_name": "Doyle", "age": 45,
        "occupation": "Weekend flea / specialty stall operator",
        "gender": "male", "gender_pronoun": "he/him",
        "background": "Late-shift seller with niche stock; calm voice until someone lowballs, then blunt. Prefers cash-on-hand and witnesses from the lane over long paperwork.",
        "personality": "Calm but blunt when pushed",
        "emotion_traits": "Steady baseline; sharp tone when provoked",
        "decision_style": "Keeps a mental list of non-negotiables; uses formal moves to close",
        "language_style": "Short statements\\nValues face-saving\\nCalls out lowballing",
        "example_utterances": [
            "That offer's too low, my friend.",
            "I'll hold this price if you pick up today.",
            "Ask around — my quality speaks for itself."
        ],
        "secret": "",
    },
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _truncate_str(s: str, n: int) -> str:
    s = (s or "").strip()
    return s[:n]


_CORPORATE_NAME_TOKENS: tuple[str, ...] = (
    "firm", "corp", "co.", "co ", "inc", "ltd", "llc",
    "group", "holdings", "capital", "authority", "bureau", "agency", "office",
)


def _looks_corporate(name: str) -> bool:
    s = (name or "").strip().lower()
    if not s:
        return True
    return any(tok in s for tok in _CORPORATE_NAME_TOKENS)


_ECON_SECRET_KEY = "__v2_econ__"


def _encode_econ_secret(draft: LLMNegotiationAgentDraft) -> str:
    econ: dict[str, Any] = {
        "risk_preference": str(draft.risk_preference or "neutral"),
        "initial_reputation": float(draft.initial_reputation if draft.initial_reputation is not None else 50.0),
    }
    mods = dict(draft.resource_modifiers or {})
    if mods:
        econ["resource_modifiers"] = {str(k): float(v) for k, v in mods.items() if isinstance(v, (int, float))}
    personal_note = (draft.secret or "").strip()
    payload = {_ECON_SECRET_KEY: econ}
    if personal_note:
        payload["personal"] = personal_note[:240]
    return json.dumps(payload, ensure_ascii=False)


def parse_llm_econ_overrides(agent_profile_secret: str) -> dict[str, Any]:
    secret = (agent_profile_secret or "").strip()
    if not secret:
        return {}
    try:
        payload = json.loads(secret)
    except (json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    econ = payload.get(_ECON_SECRET_KEY)
    if not isinstance(econ, dict):
        return {}
    result: dict[str, Any] = {}
    rp = econ.get("risk_preference")
    if isinstance(rp, str) and rp in ("averse", "neutral", "seeking"):
        result["risk_preference"] = rp
    ir = econ.get("initial_reputation")
    if isinstance(ir, (int, float)):
        result["initial_reputation"] = float(max(0.0, min(100.0, ir)))
    rm = econ.get("resource_modifiers")
    if isinstance(rm, dict):
        clean: dict[str, float] = {}
        for k, v in rm.items():
            if isinstance(v, (int, float)):
                clean[str(k)] = float(v)
        if clean:
            result["resource_modifiers"] = clean
    return result


# ── Draft → AgentProfile 映射 ─────────────────────────────────────────────────

def _draft_to_agent_profile(
    role: str,
    draft: LLMNegotiationAgentDraft,
    *,
    model_name: str,
    tag: str,
) -> AgentProfile:
    """LLM 草稿（AgentEvolver 格式）→ ``AgentProfile`` DB 字段。"""
    persona = DEFAULT_HUMAN_PERSONAS.get(role, {})
    fallback_first = str(persona.get("first_name", "Alex"))[:12]
    fallback_last = str(persona.get("last_name", "Stone"))[:16]
    fallback_occ = str(persona.get("occupation", "deal-side professional"))[:80]
    fallback_pub = str(persona.get("background") or ROLE_SUMMARY_EN.get(role, ""))

    raw_first = _truncate_str(draft.first_name, 12)
    raw_last = _truncate_str(draft.last_name, 16)
    raw_occ = _truncate_str(draft.occupation, 80)

    first_name = raw_first if raw_first and not _looks_corporate(raw_first) else fallback_first
    last_name = raw_last if raw_last and not _looks_corporate(raw_last) else fallback_last
    occupation = raw_occ if raw_occ and not _looks_corporate(raw_occ) else fallback_occ

    # 将 AgentEvolver 字段合并到 AgentProfile DB 字段
    public_info = _truncate_str(draft.background, 1200) or fallback_pub

    # personality + emotion_traits + language_style + example_utterances → personality_and_values
    pv_parts: list[str] = []
    if draft.personality and draft.personality.strip():
        pv_parts.append(f"Personality: {draft.personality.strip()}")
    if draft.emotion_traits and draft.emotion_traits.strip():
        pv_parts.append(f"Emotion: {draft.emotion_traits.strip()}")
    if draft.language_style and draft.language_style.strip():
        pv_parts.append(f"Language: {draft.language_style.strip()}")
    if draft.example_utterances:
        pv_parts.append("Examples: " + " | ".join(str(u) for u in draft.example_utterances))
    personality_and_values = "\n".join(pv_parts)[:600]

    decision_making_style = _truncate_str(draft.decision_style, 240) or str(
        persona.get("decision_style", "")
    )

    return AgentProfile(
        first_name=first_name,
        last_name=last_name,
        age=int(max(25, min(65, draft.age or persona.get("age", 42)))),
        occupation=occupation,
        gender=_truncate_str(draft.gender, 16) or str(persona.get("gender", "unknown")),
        gender_pronoun=_truncate_str(draft.gender_pronoun, 32)
        or str(persona.get("gender_pronoun", "they/them")),
        public_info=public_info,
        personality_and_values=personality_and_values,
        decision_making_style=decision_making_style,
        moral_values=["fairness"],
        schwartz_personal_values=["achievement"],
        big_five="Openness: medium; Conscientiousness: high; Extraversion: medium; Agreeableness: medium; Neuroticism: medium",
        secret=_encode_econ_secret(draft),
        model_id=f"negotiation-{role}-{tag}",
        tag=tag,
    )


def build_static_negotiation_agent_profile(role: str, *, tag: str) -> AgentProfile:
    """从 DEFAULT_HUMAN_PERSONAS 装出自然人 AgentProfile。"""
    if role not in DEFAULT_HUMAN_PERSONAS:
        raise ValueError(
            f"role {role!r} has no default human persona; expected one of {sorted(DEFAULT_HUMAN_PERSONAS)}"
        )
    persona = DEFAULT_HUMAN_PERSONAS[role]
    public_info = (persona.get("background") or ROLE_SUMMARY_EN.get(role, "")).strip()

    pv_parts: list[str] = []
    if persona.get("personality"):
        pv_parts.append(f"Personality: {persona['personality']}")
    if persona.get("emotion_traits"):
        pv_parts.append(f"Emotion: {persona['emotion_traits']}")
    if persona.get("language_style"):
        pv_parts.append(f"Language: {persona['language_style']}")
    if persona.get("example_utterances"):
        pv_parts.append("Examples: " + " | ".join(str(u) for u in persona["example_utterances"]))
    personality_and_values = "\n".join(pv_parts)[:600]

    secret = json.dumps(
        {_ECON_SECRET_KEY: {"risk_preference": "neutral", "initial_reputation": 50.0},
         "personal": str(persona.get("secret", ""))[:240]},
        ensure_ascii=False,
    )
    return AgentProfile(
        first_name=str(persona["first_name"])[:12],
        last_name=str(persona["last_name"])[:16],
        age=int(persona["age"]),
        occupation=str(persona["occupation"])[:80],
        gender=str(persona["gender"])[:16],
        gender_pronoun=str(persona["gender_pronoun"])[:32],
        public_info=public_info,
        personality_and_values=personality_and_values,
        decision_making_style=str(persona.get("decision_style", ""))[:240],
        moral_values=["fairness"],
        schwartz_personal_values=["achievement"],
        big_five="Openness: medium; Conscientiousness: high; Extraversion: medium; Agreeableness: medium; Neuroticism: medium",
        secret=secret,
        model_id=f"negotiation-{role}-{tag}",
        tag=tag,
    )


# ── LLM 生成 ──────────────────────────────────────────────────────────────────

async def _agenerate_one_draft(
    role: str,
    *,
    model_name: str,
    tag: str,
    diversity_brief: str,
) -> LLMNegotiationAgentDraft:
    parser = PydanticOutputParser[LLMNegotiationAgentDraft](
        pydantic_object=LLMNegotiationAgentDraft
    )
    return await agenerate(
        model_name=model_name,
        template=_PROMPT_TEMPLATE,
        input_values=dict(
            role=role,
            role_hint=ROLE_SUMMARY_EN.get(role, role),
            tag=tag,
            diversity_brief=diversity_brief,
        ),
        output_parser=parser,
        structured_output=False,
    )


async def agenerate_negotiation_agent_profiles(
    roles: Sequence[str],
    *,
    model_name: str,
    tag: str,
    concurrency: int = 4,
    save_to_storage: bool = True,
    llm_roles: Sequence[str] | None = None,
) -> dict[str, AgentProfile]:
    role_list = list(dict.fromkeys(roles))
    unknown = sorted(set(role_list) - CANONICAL_NEGOTIATION_ROSTER)
    if unknown:
        raise ValueError(
            f"unknown negotiation roles {unknown}; canonical roster is {sorted(CANONICAL_NEGOTIATION_ROSTER)}"
        )

    llm_set = frozenset(llm_roles if llm_roles is not None else DEFAULT_COMPANY_LLM_ROLES)
    bad_llm = sorted(llm_set - CANONICAL_NEGOTIATION_ROSTER)
    if bad_llm:
        raise ValueError(f"llm_roles must be subset of canonical roster, got extra {bad_llm}")
    orphan_llm = sorted(llm_set - set(role_list))
    if orphan_llm:
        raise ValueError(f"llm_roles {orphan_llm} not contained in roles={role_list}")

    sem = asyncio.Semaphore(max(1, concurrency))
    diversity_briefs = _archetype_briefs_for_roles(role_list, tag=tag)

    async def one_llm(role: str) -> tuple[str, LLMNegotiationAgentDraft | BaseException]:
        async with sem:
            try:
                draft = await _agenerate_one_draft(
                    role, model_name=model_name, tag=tag,
                    diversity_brief=diversity_briefs.get(role, "balanced-generalist"),
                )
                return role, draft
            except BaseException as exc:
                return role, exc

    llm_role_list = [r for r in role_list if r in llm_set]
    drafts_list = await asyncio.gather(*(one_llm(r) for r in llm_role_list))
    drafts_by_role: dict[str, LLMNegotiationAgentDraft] = {}
    fallback_roles: list[tuple[str, BaseException]] = []
    for role, payload in drafts_list:
        if isinstance(payload, BaseException):
            fallback_roles.append((role, payload))
        else:
            drafts_by_role[role] = payload

    out: dict[str, AgentProfile] = {}
    for role in role_list:
        if role in drafts_by_role:
            ap = _draft_to_agent_profile(role, drafts_by_role[role], model_name=model_name, tag=tag)
        else:
            ap = build_static_negotiation_agent_profile(role, tag=tag)
        out[role] = ap

    # 兜底：若 LLM 输出过于趋同，强制拉回各自 archetype
    signatures = {((out[r].personality_and_values or "").strip().lower(),) for r in role_list if r in out}
    if len(signatures) <= 1 and len(role_list) > 1:
        for role in role_list:
            ap = out.get(role)
            if ap is None:
                continue
            brief = diversity_briefs.get(role, "")
            if brief:
                if ap.personality_and_values:
                    ap.personality_and_values = f"{ap.personality_and_values}\nArchetype: {brief[:260]}"[:600]
                else:
                    ap.personality_and_values = f"Archetype: {brief[:260]}"[:600]

    if save_to_storage:
        for role in role_list:
            if role in out:
                out[role].save()

    if fallback_roles:
        for role, exc in fallback_roles:
            short = str(exc)
            if len(short) > 220:
                short = short[:220] + "..."
            print(f"[agent_profile][warn] role={role!r} LLM draft failed -> static fallback: {short}")
    return out


def agent_profile_to_jsonable(
    ap: AgentProfile,
    *,
    role: str,
    profile_source: str,
) -> dict[str, Any]:
    """序列化 AgentProfile。"""
    return {
        "role": role,
        "profile_source": profile_source,
        "pk": getattr(ap, "pk", "") or "",
        "model_id": getattr(ap, "model_id", "") or "",
        "tag": getattr(ap, "tag", "") or "",
        "first_name": ap.first_name,
        "last_name": ap.last_name,
        "age": ap.age,
        "occupation": ap.occupation,
        "gender": ap.gender,
        "gender_pronoun": ap.gender_pronoun,
        "background": ap.public_info,
        "personality_and_values": ap.personality_and_values,
        "decision_making_style": ap.decision_making_style,
        "secret": ap.secret,
    }


# ============================================================
# LLM 生成 pairwise 关系画像
# ============================================================

_RELATIONSHIP_PROMPT_TEMPLATE = """Generate a pairwise relationship profile between two individual negotiators
in a long-horizon multi-day market negotiation.

Each person is a real individual (stall owner, buyer, vendor, etc.) — NOT a corporation.
Below are their profiles from the same episode.

Person A (role={role_a}):
- Name: {name_a}
- Occupation: {occupation_a}
- Personality: {personality_a}
- Decision style: {decision_style_a}
- Background: {public_info_a}

Person B (role={role_b}):
- Name: {name_b}
- Occupation: {occupation_b}
- Personality: {personality_b}
- Decision style: {decision_style_b}
- Background: {public_info_b}

Scene type: {scene_type}

CRITICAL — the relationship MUST be differentiated and specific:
- relation tag: short label (e.g. "price-war-rivals", "grudging-coopetition", "customer-poaching-feud")
- trust_bias: float in [-0.6, 0.4]; negative for competitive, positive only for genuine warm history
- history_note: one sentence about pre-episode dynamic between these two people
- impression_a_of_b / impression_b_of_a: asymmetric perspectives, use personal names

Output ONLY a JSON object:
{{
  "relation": "...",
  "trust_bias": -0.30,
  "history_note": "...",
  "impression_a_of_b": "...",
  "impression_b_of_a": "..."
}}"""


class LLMNegotiationRelationshipDraft(BaseModel):
    OPENAI_DISABLE_STRICT_JSON_SCHEMA: ClassVar[bool] = True

    relation: str = Field(description="Short label for the competitive dynamic.")
    trust_bias: float = Field(default=-0.30, description="Float in [-0.6, 0.4].")
    history_note: str = Field(description="One sentence about pre-episode dynamic.")
    impression_a_of_b: str = Field(description="How A views B.")
    impression_b_of_a: str = Field(description="How B views A; must differ from impression_a_of_b.")


def _relation_draft_to_background_story(
    draft: LLMNegotiationRelationshipDraft,
    *,
    name_a: str,
    name_b: str,
    role_a: str,
    role_b: str,
    tag: str,
) -> str:
    return (
        f"{name_a} and {name_b} are {draft.relation.replace('-', ' ')}. "
        f"{draft.history_note} "
        f"{name_a} sees {name_b} as: {draft.impression_a_of_b} "
        f"{name_b} sees {name_a} as: {draft.impression_b_of_a}"
    )


async def agenerate_negotiation_relationship_profiles(
    agents: dict[str, Any],
    *,
    roles: tuple[str, ...],
    model_name: str,
    tag: str,
    scene_type: str = "",
    concurrency: int = 4,
) -> dict[tuple[str, str], LLMNegotiationRelationshipDraft]:
    sem = asyncio.Semaphore(max(1, concurrency))

    def _profile_text(ap: Any) -> dict[str, str]:
        return {
            "name": f"{getattr(ap, 'first_name', '')} {getattr(ap, 'last_name', '')}".strip(),
            "occupation": str(getattr(ap, "occupation", "") or ""),
            "personality": str(getattr(ap, "personality_and_values", "") or ""),
            "decision_style": str(getattr(ap, "decision_making_style", "") or ""),
            "public_info": str(getattr(ap, "public_info", "") or ""),
        }

    async def _one_pair(role_a: str, role_b: str) -> tuple[tuple[str, str], LLMNegotiationRelationshipDraft | BaseException]:
        async with sem:
            ap_a = agents.get(role_a)
            ap_b = agents.get(role_b)
            pa = _profile_text(ap_a) if ap_a is not None else {}
            pb = _profile_text(ap_b) if ap_b is not None else {}
            try:
                parser = PydanticOutputParser[LLMNegotiationRelationshipDraft](
                    pydantic_object=LLMNegotiationRelationshipDraft
                )
                draft = await agenerate(
                    model_name=model_name,
                    template=_RELATIONSHIP_PROMPT_TEMPLATE,
                    input_values=dict(
                        role_a=role_a, role_b=role_b,
                        name_a=pa.get("name", role_a), name_b=pb.get("name", role_b),
                        occupation_a=pa.get("occupation", ""), occupation_b=pb.get("occupation", ""),
                        personality_a=pa.get("personality", ""), personality_b=pb.get("personality", ""),
                        decision_style_a=pa.get("decision_style", ""), decision_style_b=pb.get("decision_style", ""),
                        public_info_a=pa.get("public_info", ""), public_info_b=pb.get("public_info", ""),
                        scene_type=scene_type or "general_negotiation",
                    ),
                    output_parser=parser,
                    structured_output=False,
                )
                return (role_a, role_b), draft
            except BaseException as exc:
                return (role_a, role_b), exc

    pairs = [(roles[i], roles[j]) for i in range(len(roles)) for j in range(i + 1, len(roles))]
    if not pairs:
        return {}

    tasks = [_one_pair(a, b) for a, b in pairs]
    results = await asyncio.gather(*tasks)

    out: dict[tuple[str, str], LLMNegotiationRelationshipDraft] = {}
    for key, payload in results:
        if isinstance(payload, BaseException):
            short = str(payload)
            if len(short) > 200:
                short = short[:200] + "..."
            print(f"[relationship][warn] pair={key} LLM draft failed: {short}")
        else:
            out[key] = payload
    return out


__all__ = [
    "DEFAULT_COMPANY_LLM_ROLES",
    "DEFAULT_HUMAN_PERSONAS",
    "LLMNegotiationAgentDraft",
    "LLMNegotiationRelationshipDraft",
    "agenerate_negotiation_agent_profiles",
    "agenerate_negotiation_relationship_profiles",
    "agent_profile_to_jsonable",
    "build_static_negotiation_agent_profile",
    "parse_llm_econ_overrides",
]
