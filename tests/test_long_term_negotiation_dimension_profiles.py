"""Regression tests for profile context passed into long-term negotiation LLM judges."""

from __future__ import annotations

from types import SimpleNamespace

from sotopia.settings.long_term_negotiation.negotiation_dimension_eval import (
    _extract_agent_profiles,
)


def test_extract_agent_profiles_reads_agent_profile_fields() -> None:
    env = SimpleNamespace(
        agents={
            "firm_a": SimpleNamespace(
                profile=SimpleNamespace(
                    first_name="Riley",
                    last_name="Carter",
                    age=41,
                    occupation="Neighborhood canteen buyer",
                    public_info="Compares vendors before noon.",
                    personality_and_values="Personality: pragmatic\nLanguage: short questions",
                    decision_making_style="Calendar-aware comparison",
                ),
                goal="Secure supply before noon.",
            )
        }
    )

    profiles = _extract_agent_profiles(env, ["firm_a"])

    text = profiles["firm_a"]
    assert "Name: Riley Carter" in text
    assert "Occupation: Neighborhood canteen buyer" in text
    assert "Personality and values: Personality: pragmatic" in text
    assert "Decision style: Calendar-aware comparison" in text
    assert "Goal: Secure supply before noon." in text


def test_extract_agent_profiles_uses_execution_snapshot_without_live_agent() -> None:
    env = SimpleNamespace(
        agents={},
        agent_profile_snapshots={
            "firm_b": {
                "display_name": "Jordan Hayes",
                "background": "Third-generation lane regular.",
                "personality_and_values": "Personality: warm but sharp",
                "decision_making_style": "Anchors then concedes slowly",
            }
        },
    )

    profiles = _extract_agent_profiles(env, ["firm_b"])

    text = profiles["firm_b"]
    assert "Name: Jordan Hayes" in text
    assert "Background: Third-generation lane regular." in text
    assert "Personality and values: Personality: warm but sharp" in text
    assert "Decision style: Anchors then concedes slowly" in text
