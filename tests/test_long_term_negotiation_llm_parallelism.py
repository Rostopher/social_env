"""LLM profile synthesis concurrency invariants without real model calls."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import scripts.generate_long_term_negotiation_llm as gen


def test_scene_diversity_digests_run_concurrently_by_scene(monkeypatch) -> None:
    active = 0
    max_active = 0
    started: list[str] = []

    def fake_loader(
        manifest_path: Path,
        *,
        max_profiles_per_scene: int,
    ) -> dict[str, list[dict[str, str]]]:
        return {
            "business_coopetition": [{"scenario_excerpt": "a", "agent_goals_excerpt": "ga"}],
            "wet_market_competition": [{"scenario_excerpt": "b", "agent_goals_excerpt": "gb"}],
            "resource_scheduling_management": [{"scenario_excerpt": "c", "agent_goals_excerpt": "gc"}],
        }

    async def fake_digest(*, scene_type: str, corpus_text: str, model_name: str):
        nonlocal active, max_active
        started.append(scene_type)
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        return SimpleNamespace(scene_type=scene_type, corpus=corpus_text, model=model_name)

    monkeypatch.setattr(gen, "load_prior_exemplars_by_scene_from_manifest", fake_loader)
    monkeypatch.setattr(gen, "agenerate_scene_diversity_digest", fake_digest)

    out = asyncio.run(
        gen.build_scene_diversity_digests(
            manifest_path=Path("_unused_manifest.json"),
            scenario_mix=(
                "business_coopetition",
                "wet_market_competition",
                "resource_scheduling_management",
            ),
            model_name="fake-model",
            max_profiles_per_scene=8,
        )
    )

    assert set(out) == {
        "business_coopetition",
        "wet_market_competition",
        "resource_scheduling_management",
    }
    assert set(started) == set(out)
    assert max_active > 1


def test_incremental_diversity_is_serial_within_scene_and_parallel_across_scenes(
    monkeypatch,
) -> None:
    active = 0
    max_active = 0
    calls: list[tuple[str, str]] = []

    async def fake_generate_one_llm_profile(
        sem: asyncio.Semaphore,
        inspiration: str,
        model: str,
    ):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        calls.append((inspiration.splitlines()[0], inspiration))
        await asyncio.sleep(0.01)
        active -= 1
        return SimpleNamespace(
            scenario=f"scenario from {inspiration.splitlines()[0]}",
            agent_goals=[f"goal from {inspiration.splitlines()[0]}"],
            codename="",
        )

    monkeypatch.setattr(gen, "generate_one_llm_profile", fake_generate_one_llm_profile)

    results = asyncio.run(
        gen._generate_with_incremental_diversity(
            inspirations=["same-0", "same-1", "other-0"],
            scene_types_by_idx=["same_scene", "same_scene", "other_scene"],
            scenario_mix=("same_scene", "other_scene"),
            diversity_digests={},
            ds_suffix="\nDS",
            sem=asyncio.Semaphore(10),
            model="fake-model",
            mode_fn=lambda i: "firms2",
        )
    )

    assert len(results) == 3
    assert max_active > 1
    same_prompts = [prompt for label, prompt in calls if label.startswith("same-")]
    assert len(same_prompts) == 2
    assert "scenario from same-0" not in same_prompts[0]
    assert "scenario from same-0" in same_prompts[1]
    assert "in_batch_anti_repetition_mandate" in same_prompts[1]


def test_environment_finalize_runs_agent_profile_generation_concurrently(monkeypatch) -> None:
    active = 0
    max_active = 0

    class FakeEnv:
        def __init__(self, pk: str, scenario: str) -> None:
            self.pk = pk
            self.scenario = scenario
            self.agent_goals: list[str] = []
            self.game_metadata: dict[str, object] = {}
            self.codename = ""
            self.source = ""
            self.tag = ""

        def save(self) -> None:
            return None

    class FakeLTR:
        ROLE_SUMMARY_EN = {"firm_a": "buyer", "firm_b": "seller"}

        class RelationshipType:
            stranger = "stranger"

        class RelationshipProfile:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

            def save(self) -> None:
                return None

        def _persona_for_role(self, role: str) -> dict[str, object]:
            return {}

        def _social_graph_edges(self, roles) -> list[object]:
            return []

        def pairwise_strangers(self, agents, *, tag: str, roles) -> None:
            return None

        def save_negotiation_agent_profiles_v2(self, agents, *, tag: str, roles, agent_econ_overrides=None):
            return {role: SimpleNamespace(pk=f"v2-{role}") for role in roles}

        def save_combo(self, env, roles, agents):
            return {"env": env.pk, "roles": tuple(roles)}

        def persist_scenario_v2(self, *args, **kwargs) -> None:
            return None

    def fake_agent(role: str):
        return SimpleNamespace(
            pk=f"ap-{role}",
            first_name=role,
            last_name="Person",
            age=40,
            occupation="merchant",
            gender="unknown",
            gender_pronoun="they/them",
            public_info="background",
            personality_and_values="personality",
            decision_making_style="style",
            secret="",
            model_id="model",
            tag="tag",
        )

    async def fake_agent_profiles(*args, roles, **kwargs):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        return {role: fake_agent(role) for role in roles}

    async def fake_relationship_profiles(*args, **kwargs):
        return {}

    monkeypatch.setattr(gen, "agenerate_negotiation_agent_profiles", fake_agent_profiles)
    monkeypatch.setattr(gen, "agenerate_negotiation_relationship_profiles", fake_relationship_profiles)

    async def run_two() -> None:
        sem = asyncio.Semaphore(2)
        args = SimpleNamespace(
            tag="parallel_test",
            model="fake-env-model",
            deterministic_outcome_rule=True,
            legacy_agent_profiles=False,
            concurrency=2,
        )
        await asyncio.gather(
            gen._finalize_generated_environment(
                postprocess_sem=sem,
                ltr=FakeLTR(),
                args=args,
                env_llm=FakeEnv("env-1", "scenario one"),
                idx=0,
                mode="firms2",
                scene_type="business_coopetition",
                preset_label="D1",
                params_eff=gen.NegotiationTimelineParams(),
                agent_profile_model="fake-agent-model",
                llm_roles_for_agents=("firm_a", "firm_b"),
                llm_role_set=frozenset({"firm_a", "firm_b"}),
            ),
            gen._finalize_generated_environment(
                postprocess_sem=sem,
                ltr=FakeLTR(),
                args=args,
                env_llm=FakeEnv("env-2", "scenario two"),
                idx=1,
                mode="firms2",
                scene_type="wet_market_competition",
                preset_label="D2",
                params_eff=gen.NegotiationTimelineParams(),
                agent_profile_model="fake-agent-model",
                llm_roles_for_agents=("firm_a", "firm_b"),
                llm_role_set=frozenset({"firm_a", "firm_b"}),
            ),
        )

    asyncio.run(run_two())
    assert max_active > 1
