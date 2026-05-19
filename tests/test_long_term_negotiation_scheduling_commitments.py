"""Scheduling commitment regressions for firms-only long-term negotiation."""

from __future__ import annotations

import unittest

from sotopia.settings.long_term_negotiation import (
    NegotiationTimelineParams,
    NegotiationWorldController,
)


class LongTermNegotiationSchedulingCommitmentsTest(unittest.TestCase):
    def test_reciprocal_same_roster_requests_auto_accept_into_session(self) -> None:
        ctrl = NegotiationWorldController(
            ("firm_a", "firm_b", "firm_c"),
            NegotiationTimelineParams(D=3, s_max_per_day=1),
        )
        ctrl.start_episode()
        for agent in ("firm_a", "firm_b", "firm_c"):
            self.assertEqual(
                ctrl.submit_invite_json(
                    agent,
                    {
                        "negotiation_op": "session_request",
                        "proposed_participants": ["firm_a", "firm_b", "firm_c"],
                        "purpose": "align supply terms",
                    },
                ),
                "ok",
            )

        ctrl.finish_invite_phase()
        ctrl.resolve_scheduling()

        self.assertEqual(ctrl.phase.value, "session")
        self.assertEqual(len(ctrl._resolved_sessions), 1)
        self.assertEqual(
            set(ctrl._resolved_sessions[0].participants),
            {"firm_a", "firm_b", "firm_c"},
        )
        row = ctrl.scheduling_resolution_log[-1]
        self.assertEqual(
            row["slot_commitments"],
            {
                "firm_a": ["firm_a", "firm_b", "firm_c"],
                "firm_b": ["firm_a", "firm_b", "firm_c"],
                "firm_c": ["firm_a", "firm_b", "firm_c"],
            },
        )
        self.assertEqual(row["after_merge_unique"], [["firm_a", "firm_b", "firm_c"]])
        self.assertEqual(row["final_sessions"], [["firm_a", "firm_b", "firm_c"]])

    def test_accepting_different_incoming_roster_withdraws_own_request(self) -> None:
        ctrl = NegotiationWorldController(
            ("firm_a", "firm_b", "firm_c"),
            NegotiationTimelineParams(D=3, s_max_per_day=1),
        )
        ctrl.start_episode()
        self.assertEqual(
            ctrl.submit_invite_json(
                "firm_a",
                {
                    "negotiation_op": "session_request",
                    "proposed_participants": ["firm_a", "firm_b", "firm_c"],
                    "purpose": "larger supply discussion",
                },
            ),
            "ok",
        )
        self.assertEqual(
            ctrl.submit_invite_json(
                "firm_b",
                {
                    "negotiation_op": "session_request",
                    "proposed_participants": ["firm_a", "firm_b"],
                    "purpose": "principal-only terms",
                },
            ),
            "ok",
        )

        ctrl.finish_invite_phase()
        self.assertEqual(
            ctrl.submit_response_json(
                "firm_a",
                {
                    "negotiation_op": "session_response",
                    "requester": "firm_b",
                    "accept": True,
                },
            ),
            "ok",
        )
        ctrl.resolve_scheduling()

        self.assertEqual(ctrl.phase.value, "session")
        self.assertEqual(len(ctrl._resolved_sessions), 1)
        self.assertEqual(set(ctrl._resolved_sessions[0].participants), {"firm_a", "firm_b"})
        row = ctrl.scheduling_resolution_log[-1]
        self.assertEqual(row["withdrawn_invite_requesters"], ["firm_a"])
        self.assertEqual(row["slot_commitments"]["firm_a"], ["firm_a", "firm_b"])
        self.assertEqual(row["slot_commitments"]["firm_b"], ["firm_a", "firm_b"])
        self.assertIsNone(row["slot_commitments"]["firm_c"])
        self.assertEqual(row["valid_candidates"], [["firm_a", "firm_b"]])


if __name__ == "__main__":
    unittest.main()
