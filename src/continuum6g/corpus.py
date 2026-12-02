"""Curated 3GPP, O-RAN, and IETF specification corpus for continuum-6g."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SpecClause:
    """Structured specification clause with verifiable invariants and search keywords."""

    clause_id: str
    standard: str
    title: str
    domain: str
    summary: str
    invariants: list[str]
    keywords: list[str]


DEFAULT_SPEC_CORPUS: list[SpecClause] = [
    SpecClause(
        clause_id="3GPP TS 38.300 §9.2.3.4",
        standard="3GPP TS 38.300",
        title="NR Conditional Handover (CHO) Overview and Architecture",
        domain="mobility",
        summary=(
            "Defines NR Conditional Handover (CHO) where the UE executes handover toward "
            "a prepared candidate target cell only when configured execution conditions are met. "
            "Decouples handover preparation (advance target resource allocation across Xn, NG, "
            "or F1 interfaces) from execution to reduce handover failure (HOF) and radio link "
            "failure (RLF) caused by late RRC signaling at cell boundaries or high-speed mobility, "
            "and requires releasing non-selected candidate target resources upon completion."
        ),
        invariants=[
            (
                "CHO execution occurs autonomously at the UE only when configured execution "
                "conditions hold, without waiting for a late RRCReconfiguration at cell edge."
            ),
            (
                "Upon handover completion to the selected target cell, source gNB must initiate "
                "CHO cancellation and release reserved resources at all remaining candidate cells."
            ),
            (
                "Early or conditional data forwarding and SN status transfer must preserve "
                "lossless PDCP sequence continuity across candidate execution."
            ),
        ],
        keywords=[
            "CHO",
            "conditional handover",
            "TS 38.300",
            "9.2.3.4",
            "HOF",
            "RLF",
            "mobility",
            "handover preparation",
            "candidate release",
            "Xn",
            "NG",
        ],
    ),
    SpecClause(
        clause_id="3GPP TS 38.331 §5.3.5.13",
        standard="3GPP TS 38.331",
        title="Conditional Reconfiguration (CHO) RRC Procedures, A4 Prep, and A3/A5 Execution",
        domain="rrc-mobility",
        summary=(
            "Specifies RRC Conditional Reconfiguration (condReconfig / ConditionalReconfiguration-r16) "
            "via condReconfigToAddModList and condReconfigToRemoveList supporting up to "
            "maxNrofCondCells-r16 = 8 candidate target cells. Network triggers candidate preparation "
            "from EventA4 neighbor reports and configures MeasConfig with MeasId entries referencing "
            "CondEventA3 or CondEventA5 execution conditions (up to two measIds evaluated with "
            "logical AND over timeToTrigger) paired with stored condRRCReconfig payloads."
        ),
        invariants=[
            (
                "At most maxNrofCondCells-r16 = 8 candidate CHO configurations may be stored "
                "concurrently in UE VarConditionalReconfig."
            ),
            (
                "Each candidate condExecutionCond references 1 or 2 MeasId entries in MeasConfig, "
                "requiring logical AND satisfaction across all referenced events before applying "
                "condRRCReconfig."
            ),
            (
                "EventA4 preparation thresholds and A3/A5 execution thresholds (a3-Offset, "
                "hysteresis, timeToTrigger) must remain coordinated to prevent premature execution "
                "or mobility ping-pong."
            ),
            (
                "Upon applying a selected condRRCReconfig, the UE transmits "
                "RRCReconfigurationComplete to the target cell and clears all remaining CHO entries."
            ),
        ],
        keywords=[
            "CHO",
            "TS 38.331",
            "5.3.5.13",
            "condReconfig",
            "ConditionalReconfiguration",
            "MeasConfig",
            "EventA4",
            "A4-prep",
            "A3",
            "A5",
            "CondEventA3",
            "CondEventA5",
            "maxNrofCondCells",
            "8 candidates",
            "timeToTrigger",
            "RRCReconfiguration",
        ],
    ),
    SpecClause(
        clause_id="3GPP TS 38.473 §8.3.4",
        standard="3GPP TS 38.473",
        title="F1AP UE Context Modification with Conditional Handover (CHO) Initiation",
        domain="f1ap-control-plane",
        summary=(
            "Specifies the F1AP UE Context Modification procedure between gNB-CU and gNB-DU, "
            "carrying the Conditional Handover (CHO) Initiation / Conditional Handover Information IE "
            "to prepare or update candidate DU cell contexts, allocate target C-RNTI and lower-layer "
            "radio resources, exchange CU-to-DU and DU-to-CU RRC Information containers, and "
            "release unused candidate contexts when CHO is cancelled or replaced."
        ),
        invariants=[
            (
                "F1AP UE CONTEXT MODIFICATION REQUEST carrying CHO Initiation IE must preserve "
                "active source DU bearers until CHO execution or explicit cancellation."
            ),
            (
                "gNB-DU must return a valid DU to CU RRC Information container (CellGroupConfig) "
                "and allocated C-RNTI in UE CONTEXT MODIFICATION RESPONSE."
            ),
            (
                "On CHO cancellation or completion at another candidate, gNB-CU must trigger F1AP "
                "context release or modification to reclaim reserved DU radio resources."
            ),
        ],
        keywords=[
            "F1AP",
            "TS 38.473",
            "8.3.4",
            "UE Context Modification",
            "CHO initiation",
            "gNB-CU",
            "gNB-DU",
            "CellGroupConfig",
            "C-RNTI",
        ],
    ),
    SpecClause(
        clause_id="3GPP TS 28.541 §4.3.26",
        standard="3GPP TS 28.541",
        title="NRCellDU Network Resource Model (NRM) Managed Object Attributes",
        domain="oam-nrm",
        summary=(
            "Defines the 5G Network Resource Model (NRM) NRCellDU Information Object Class (IOC) "
            "representing an NR cell served by a gNB-DU. Standardizes core managed attributes "
            "including cellLocalId, nRPCI, nRTAC, arfcnDL, arfcnUL, bSChannelBwDL, bSChannelBwUL, "
            "ssbFrequency, ssbPeriodicity, ssbSubCarrierSpacing, ssbOffset, ssbDuration, "
            "pLMNInfoList, administrativeState, operationalState, and cellState."
        ),
        invariants=[
            (
                "NRCellDU cellLocalId and nRPCI must remain unique within the gNB-DU scope and "
                "collision-free across configured neighbor relations."
            ),
            (
                "SSB frequency, offset, periodicity, and subcarrier spacing attributes must align "
                "with arfcnDL and bSChannelBwDL channel raster constraints."
            ),
            (
                "Changes to administrativeState (LOCKED, UNLOCKED, SHUTTINGDOWN) must synchronize "
                "consistently with operationalState and cellState."
            ),
        ],
        keywords=[
            "NRCellDU",
            "TS 28.541",
            "4.3.26",
            "NRM",
            "managed object",
            "cellLocalId",
            "nRPCI",
            "nRTAC",
            "arfcnDL",
            "ssbFrequency",
            "administrativeState",
            "operationalState",
        ],
    ),
    SpecClause(
        clause_id="3GPP TS 28.552 §5.1.1.4",
        standard="3GPP TS 28.552",
        title="RRC.ConnMean and 5G Mobility Performance Measurement (PM) Counters",
        domain="observability-pm",
        summary=(
            "Defines 5G NR Performance Measurement (PM) counters for RRC connection occupancy and "
            "mobility assurance, including RRC.ConnMean (mean number of UEs in RRC_CONNECTED "
            "state over the granularity period via periodic sampling), RRC.ConnMax, "
            "RRC.ConnEstabAtt, RRC.ConnEstabSucc, and mobility handover counters (MM.HoPrepAtt, "
            "MM.HoPrepSucc, MM.HoExeAtt, MM.HoExeSucc) used to detect connection drops, "
            "ping-pong oscillations, and RLF regressions."
        ),
        invariants=[
            (
                "RRC.ConnMean must be computed as the arithmetic mean of periodic RRC_CONNECTED UE "
                "samples collected within each PM granularity period."
            ),
            (
                "Handover execution success count (MM.HoExeSucc) must not exceed handover "
                "execution attempts (MM.HoExeAtt) within a synchronized interval."
            ),
            (
                "PM counter identifiers and granularity timestamps must remain schema-consistent "
                "across O1 PM telemetry exports for KPI regression gates."
            ),
        ],
        keywords=[
            "RRC.ConnMean",
            "TS 28.552",
            "5.1.1.4",
            "PM counters",
            "RRC_CONNECTED",
            "RRC.ConnMax",
            "MM.HoExeSucc",
            "MM.HoPrepSucc",
            "mobility KPI",
            "observability",
        ],
    ),
    SpecClause(
        clause_id="IETF RFC 6241 §7.2",
        standard="IETF RFC 6241",
        title="NETCONF <edit-config>, <commit>, and <confirmed-commit> Datastore Semantics",
        domain="netconf-yang",
        summary=(
            "Specifies the NETCONF <edit-config> RPC for modifying <candidate/> or <running/> "
            "datastores using merge, replace, create, delete, or remove operations with "
            "test-then-set and rollback-on-error options, paired with <commit> and "
            "<confirmed-commit> (<confirmed/>, <confirm-timeout>, <persist>, <persist-id>) so "
            "unconfirmed configuration commits automatically roll back <running/> upon timeout."
        ),
        invariants=[
            (
                "Every <edit-config> staged in <candidate/> must pass YANG validation before "
                "<commit> promotes the configuration into <running/>."
            ),
            (
                "A <confirmed-commit> must automatically revert <running/> to its pre-commit "
                "snapshot if a confirming <commit> is not received before confirm-timeout expires."
            ),
            (
                "Concurrent datastore writes must be serialized via <lock>/<unlock> or explicit "
                "optimistic concurrency guards to avoid partial configuration interleaving."
            ),
        ],
        keywords=[
            "RFC 6241",
            "7.2",
            "NETCONF",
            "edit-config",
            "<edit-config>",
            "commit",
            "<commit>",
            "confirmed-commit",
            "<confirmed-commit>",
            "running",
            "candidate",
            "datastore",
            "rollback-on-error",
            "confirm-timeout",
        ],
    ),
    SpecClause(
        clause_id="O-RAN WG10 O1",
        standard="O-RAN WG10 O1",
        title="O1 Configuration Management, Transaction Provenance, and Readback Verification",
        domain="o1-management",
        summary=(
            "Defines the O-RAN O1 interface (SMO to Managed Element / O-CU / O-DU) over "
            "NETCONF/YANG for configuration, performance, and fault management. Requires "
            "structured transaction provenance (tx-id audit trail), optimistic compare-and-swap "
            "concurrency control (if-match ETag/revision precondition), and mandatory post-commit "
            "readback verification comparing <running/> against intended YANG configuration."
        ),
        invariants=[
            (
                "Every O1 configuration mutation must carry a unique tx-id for end-to-end "
                "transaction provenance and audit traceability."
            ),
            (
                "O1 write paths must enforce if-match compare-and-swap preconditions and reject "
                "stale revisions instead of silently overwriting concurrent state."
            ),
            (
                "After every <commit>, the O1 client must perform a NETCONF <get-config> readback "
                "verification confirming <running/> matches the committed target payload."
            ),
        ],
        keywords=[
            "O-RAN",
            "WG10",
            "O1",
            "NETCONF",
            "YANG",
            "tx-id",
            "if-match",
            "CAS",
            "transaction provenance",
            "readback verification",
            "configuration management",
        ],
    ),
    SpecClause(
        clause_id="O-RAN WG2",
        standard="O-RAN WG2",
        title="Non-RT RIC rApp Conflict Mitigation and Priority Lease Arbitration",
        domain="non-rt-ric",
        summary=(
            "Specifies O-RAN WG2 Non-RT RIC conflict detection and mitigation across multiple "
            "rApps issuing overlapping A1 policies or O1/R1 configuration mutations (direct, "
            "indirect, and implicit conflicts). Enforces priority-based parameter lease "
            "arbitration with bounded TTLs, scoped ownership locks, priority preemption, and "
            "audit logging to eliminate multi-rApp parameter oscillation."
        ),
        invariants=[
            (
                "No two rApps may simultaneously hold active write leases over the same managed "
                "parameter scope (such as NRCellDU mobility or transmit power targets)."
            ),
            (
                "Lower-priority rApp mutations targeting an actively leased parameter must be "
                "rejected or deferred unless preempted by a strictly higher-priority lease."
            ),
            (
                "Every lease grant, renewal, preemption, and TTL expiration must emit an immutable "
                "conflict arbitration record."
            ),
        ],
        keywords=[
            "O-RAN",
            "WG2",
            "rApp",
            "Non-RT RIC",
            "conflict mitigation",
            "priority lease",
            "lease arbitration",
            "A1",
            "R1",
            "oscillation",
        ],
    ),
    SpecClause(
        clause_id="O-RAN WG3 E2SM-RC",
        standard="O-RAN WG3 E2SM-RC",
        title="E2SM-RC Service Style 3 INSERT and POLICY Control for Anti-Ping-Pong A3 Offset Tuning",
        domain="near-rt-ric",
        summary=(
            "Defines O-RAN Near-RT RIC E2SM-RC (RAN Control) Service Style 3 (Connected Mode "
            "Mobility Control) supporting RIC Control Request INSERT (inline call-processing "
            "intervention) and POLICY (parametric rule updates) to dynamically tune A3 offset "
            "(a3-Offset), hysteresis, timeToTrigger, and cellIndividualOffset for anti-ping-pong "
            "handover stabilization across 3 to 200 km/h UE mobility regimes."
        ),
        invariants=[
            (
                "E2SM-RC Style 3 INSERT and POLICY actions must constrain a3-Offset, hysteresis, "
                "and timeToTrigger within valid 3GPP TS 38.331 ASN.1 IE bounds."
            ),
            (
                "Anti-ping-pong A3 offset tuning must be validated against E2SM-KPM and PM "
                "mobility counters so ping-pong suppression does not trigger RLF or HOF spikes."
            ),
            (
                "Concurrent xApp mobility control actions on the same cell or UE must pass "
                "Near-RT RIC conflict mitigation prior to E2 dispatch."
            ),
        ],
        keywords=[
            "E2SM-RC",
            "WG3",
            "Service Style 3",
            "INSERT",
            "POLICY",
            "anti-ping-pong",
            "A3 offset",
            "a3-Offset",
            "hysteresis",
            "timeToTrigger",
            "Near-RT RIC",
            "xApp",
            "mobility",
        ],
    ),
    SpecClause(
        clause_id="O-RAN E3AP / dApp",
        standard="O-RAN E3AP / dApp",
        title="Sub-10ms Real-Time dApp Control Loop and Widening-Only PRB Blanking Mask Union",
        domain="real-time-dapp",
        summary=(
            "Covers O-RAN E3AP (E3 Application Protocol) control and telemetry exchange between "
            "the Near-RT RIC / E2 node and real-time dApps operating inside a sub-10ms TTI-scale "
            "loop for spectrum coordination and interference suppression. Enforces the "
            "widening-only PRB blanking mask union safety invariant: active blanking bitmasks "
            "combine strictly via monotonic bitwise OR union over baseline safety masks so a dApp "
            "can never narrow or unblank protected PRBs within an active lease."
        ),
        invariants=[
            (
                "Real-time dApp E3AP telemetry ingestion and control actuation must complete "
                "within the sub-10ms (< 10 ms) real-time control loop budget."
            ),
            (
                "Effective PRB blanking mask must equal the monotonic bitwise OR union of "
                "baseline safety masks and active dApp masks (effective_mask = baseline_mask | "
                "dapp_mask; widening-only, never narrowing)."
            ),
            (
                "A dApp must never unmask or clear PRB bits protected by a higher-priority lease "
                "or O1/E2 safety floor prior to explicit lease expiry or revocation."
            ),
        ],
        keywords=[
            "E3AP",
            "dApp",
            "sub-10ms",
            "real-time",
            "PRB",
            "PRB blanking mask",
            "widening-only",
            "bitwise OR",
            "mask union",
            "interference",
            "TTI",
        ],
    ),
]
