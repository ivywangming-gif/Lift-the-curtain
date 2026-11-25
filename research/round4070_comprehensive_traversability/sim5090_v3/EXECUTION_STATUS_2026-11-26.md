# SIM5090 V3 Execution Status (2026-11-26)

**State: INCOMPLETE.** This update continues the existing V3 protocol and does not alter the frozen V2 cohort or the 56-scene matrix. Raw Isaac outputs remain in the ignored `outputs/round4070_comprehensive_traversability/sim5090_v3/` tree.

## Latest physical run

`BI_A02_RIGID_BOARD_s0020_jv250` ran in Isaac Sim 5.1 / Isaac Lab 0.48.0 on the RTX 5090. Native USD reopened; PhysX completed 4,545 recorded steps at 5 ms; the run stopped on `NATIVE_OBSTACLE_CONTACT_STOP`; bilateral retract returned within 0.3 mm position error and was verified. The run recorded 213 Native tensor hand-contact samples and 17 mechanical force samples. It was a physics diagnostic, not a formal dataset episode.

The worker now also applies `PhysxContactReportAPI` to the discovered articulation root `/World/envs/env_0/Robot/pelvis` and records the reporting prim and threshold in `contact_report_contract.json`. This did **not** resolve the contact-report event stream: `get_contact_report()` returned zero events, as did the callback event log. The rigid-board tensor sensor independently recorded contact. Therefore, the empty event stream is an instrumentation/path issue and cannot be interpreted as absence of rigid contact. Its exact cause remains undetermined. The run did not test cloth attachment or deformable contact.

A separate read-only geometry audit of `BI_A01_BASIC_CLOTH_s0019_cfg49a8cbfb_jv250` compared every recorded cloth mesh sample against the verified native G1 collision shapes. Across 6,402 synchronized states at 5 ms spacing, 39 collision shapes, 1,536 cloth triangles and 19,883 broad-phase candidate pairs, every pair was `DISJOINT`; exact closed intersections and conservative-envelope overlaps were both zero. Left-hand and right-hand candidate pairs numbered 11,947 and 7,936. Every candidate pair has a separating face plane; the minimum such lower bound is 11.526 mm. This is evidence that the recorded probe trajectory did not geometrically meet the cloth at sampled physics steps. The lower bound applies to these broad-phase candidate pairs, not to every rejected pair or the global closest distance. It does not prove continuous-time clearance or explain whether collision filtering would work after contact. The machine-readable result and source hashes are in [BI_A01_BASIC_CLOTH_s0019_contact_geometry_v2.json](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/BI_A01_BASIC_CLOTH_s0019_contact_geometry_v2.json); the reusable audit is [audit_sim5090_v3_contact_geometry.py](../../../scripts/round4070_g/audit_sim5090_v3_contact_geometry.py).

The worker and checkpoint scripts pass Python compilation. The focused scene-builder/observation/campaign tests pass 13 tests. The separate frozen builder-inventory hash test fails on the existing local `BI_A01_BASIC_CLOTH.json` plan hash (working tree `70717d…`, recorded manifest `ed4fd4…`); the modified plan files were not changed or staged in this update.

## Current evidence boundary

- The latest progress refresh records 115 Isaac launches, 627,022 primary steps plus 298,715 follow-up branch steps, for 925,737 reported steps. Three crashed launches have unknown exact step counts.
- Nine runs contain Native hand-contact samples; all are from the rigid-board scene and have verified retract. No deformable-hand contact has been confirmed.
- The 56 matrix rows remain intact. All 53 Builder-ready scenes have at least one attempt; three material-asset omissions remain unavailable. Attempted does not mean physically validated.
- There are 40 dataset exports, 32 outcome-supervision-eligible episodes, and 18 physical configuration IDs. Export labels remain P/B/U = 17/14/9. All exports still lack a frozen configuration-group split; admitted V3 training count remains zero.
- Four basic-curtain LHS configurations have Native USD and matching PhysX parameter readback. None has recorded hand contact, so they are parameter-randomization evidence only.
- The existing video index has decode-checked videos for 4 scenes across 9 directories. No full 5 m approach through navigation to a 2 m PointGoal has been recorded.
- No V3 action-conditioned GRU, M0-M6 retraining, risk calibration, or fixed/adaptive closed-loop comparison has been run. The frozen V2 models and 400-episode cohort were not re-audited in this update.

## Next technical gate

The contact-report API on the articulation root was an instrumentation diagnostic, not a fix. Before expanding cloth-contact collection, first reconcile the fixed initial-surface probe-depth measurement with the exact geometry audit: the nominal probe reached 51.8 mm past the initial plane on the left, yet the sampled hand shapes and current cloth triangles remained disjoint. Validate the deformed surface and candidate point in the same world frame, then run a bounded contact/retract regression; only if the geometry truly overlaps without force should collision filtering or deformable contact be treated as the next root cause. Preserve unknown labels where contact or independent outcome evidence is absent. Continue isolating the 6 cm wall, dense-mesh, and high-speed cloth process crashes; do not count those failures as scene validation.

The broader report is [FINAL_SIM5090_V3_RESEARCH_REPORT_ZH.md](FINAL_SIM5090_V3_RESEARCH_REPORT_ZH.md). The resumable raw state and generated scene/video indexes are linked there.
