"""
Agent 7: Consensus + Escalation Agent
Port: 8007

Implementation note from spec + strategy doc:
  "This agent is implemented as a LangGraph conditional node — not a standalone
  microservice — living inside the orchestrator's graph."

However, for hackathon demo purposes we also expose it as a REST endpoint
at /consensus so the Orchestrator can call it over HTTP (same as other agents).
The LangGraph graph definition is in graph.py and is the canonical implementation.
The REST endpoint calls the same core logic.

Pipeline:
  1. Collect all specialist agent outputs
  2. Run conflict detection (pure Python rules — deterministic)
  3. Route: no_conflict → consensus | resolve → tiebreaker RAG | escalate → human flag
  4. Compute weighted aggregate confidence (capped at 0.99)
  5. Return ConsensusOutput for Explanation Agent

Confidence weights (from spec):
  Diagnosis Agent:  0.35
  Lab Agent:        0.30
  Imaging Agent:    0.25
  Tiebreaker boost: 0.05 (small bonus for catching + fixing a conflict)
"""
import os
import sys
from contextlib import asynccontextmanager
from typing import Optional
from typing import Annotated

from fastapi import FastAPI, HTTPException
from stream_endpoints import consensus_router as stream_router

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from typing import TypedDict


sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from conflict_detector import (
    detect_conflicts,
    route_consensus,
    get_max_severity,
    Conflict,
)
from tiebreaker import tiebreaker


# ── Confidence weights (from spec) ────────────────────────────────────────────
WEIGHTS = {
    "diagnosis":  0.35,
    "lab":        0.30,
    "imaging":    0.25,
    "tiebreaker": 0.05,
}


# ── LangGraph State Definition ─────────────────────────────────────────────────
class MediTwinState(TypedDict):
    patient_id: str
    chief_complaint: str
    patient_state: Optional[dict]
    diagnosis_output: Optional[dict]
    lab_output: Optional[dict]
    imaging_output: Optional[dict]
    drug_safety_output: Optional[dict]
    digital_twin_output: Optional[dict]
    detected_conflicts: Optional[list]
    consensus_status: Optional[str]
    final_assessment: Optional[dict]
    human_review_required: bool
    imaging_available: bool
    error_log: list


# ── Core consensus logic ───────────────────────────────────────────────────────

def compute_aggregate_confidence(
    diagnosis_output: Optional[dict],
    lab_output: Optional[dict],
    imaging_output: Optional[dict],
    resolution: Optional[dict],
    conflicts: Optional[list] = None,
) -> float:
    """
    Weighted aggregate confidence from all agent signals.
    Never returns > 0.99 — we're never 100% certain in medicine.

    FIX: Imaging penalty is only applied when imaging is NOT already flagged
    as a conflict being escalated. If imaging is contradictory and we've
    already escalated, we don't double-penalize the aggregate confidence —
    the escalation flag already communicates the problem.
    """
    score = 0.0
    conflicts = conflicts or []

    # Diagnosis Agent confidence (weight 0.35)
    if diagnosis_output:
        dx_conf = 0.0
        differential = diagnosis_output.get("differential_diagnosis", [])
        if differential:
            dx_conf = float(differential[0].get("confidence", 0.0))
        score += dx_conf * WEIGHTS["diagnosis"]

    # Lab Agent confidence boost (weight 0.30)
    if lab_output:
        lab_boost = float(
            lab_output.get("diagnosis_confirmation", {}).get("lab_confidence_boost", 0.0)
        )
        lab_signal = min(0.85, 0.5 + lab_boost)
        score += lab_signal * WEIGHTS["lab"]

    # Imaging Agent confidence (weight 0.25)
    # Rules:
    #   1. If imaging CONFIRMS the diagnosis → add positive weight.
    #   2. If imaging CONTRADICTS and that contradiction is already an escalated
    #      conflict → skip entirely (don't double-penalize; escalation already surfaces it).
    #   3. If imaging CONTRADICTS and is NOT escalated, only penalize when imaging
    #      was actually clinically relevant to the diagnosis (respiratory ICD codes).
    #      A normal CXR on a UTI is expected and should not drag down confidence.
    if imaging_output and not imaging_output.get("mock", False):
        img_confirms = imaging_output.get("confirms_diagnosis", False)
        img_conf = float(imaging_output.get("model_output", {}).get("confidence", 0.0))

        imaging_already_escalated = any(
            c.type == "imaging_clinical_dissociation"
            for c in conflicts
            if hasattr(c, "type")
        )

        # Is the top diagnosis one where chest imaging is clinically expected?
        top_dx_code = (diagnosis_output or {}).get("top_icd10_code", "")
        imaging_clinically_relevant = top_dx_code.startswith(("J", "R0", "I26", "I27"))

        if img_confirms:
            score += img_conf * WEIGHTS["imaging"]
        elif imaging_already_escalated:
            pass  # conflict already surfaced — don't touch the score
        elif imaging_clinically_relevant:
            # Imaging contradicts a diagnosis it was supposed to confirm → penalize
            score -= img_conf * WEIGHTS["imaging"] * 0.3
        # else: imaging is irrelevant to this diagnosis (e.g. UTI) → ignore result

    # Small bonus if system caught and resolved a conflict
    if resolution:
        score += WEIGHTS["tiebreaker"]

    return round(min(max(score, 0.30), 0.99), 2)


def build_escalation_actions(conflicts: list[Conflict]) -> list[str]:
    """Build recommended escalation actions from conflict details."""
    actions = set()
    for c in conflicts:
        if c.type == "imaging_clinical_dissociation":
            extra_actions = c.extra.get("recommended_actions", [])
            actions.update(extra_actions)
        elif c.type == "diagnosis_lab_mismatch":
            actions.add("Clinical review of lab results vs clinical presentation")
            actions.add("Consider repeat laboratory testing")
        elif c.type == "treatment_contraindicated":
            if c.extra.get("alternatives_available"):
                actions.add("Review Drug Safety Agent alternatives before prescribing")
            actions.add("Pharmacist consultation for safe medication selection")
    return sorted(actions)


def build_escalation_reason(conflicts: list[Conflict]) -> str:
    """
    FIX: Build a combined escalation reason that covers ALL conflicts,
    not just conflicts[0]. Prioritizes CRITICAL drug safety issues
    and imaging dissociation — both are patient-safety relevant.
    """
    if not conflicts:
        return "Multiple agent disagreements detected"

    reason_parts = []

    # Surface drug safety (CRITICAL allergy/interaction) first if present
    drug_conflicts = [c for c in conflicts if c.type == "treatment_contraindicated"]
    imaging_conflicts = [c for c in conflicts if c.type == "imaging_clinical_dissociation"]
    lab_conflicts = [c for c in conflicts if c.type == "diagnosis_lab_mismatch"]

    if drug_conflicts:
        reason_parts.append(drug_conflicts[0].description)
    if imaging_conflicts:
        reason_parts.append(imaging_conflicts[0].description)
    if lab_conflicts:
        reason_parts.append(lab_conflicts[0].description)

    # Fallback: any other conflicts not covered above
    covered = set(id(c) for c in drug_conflicts + imaging_conflicts + lab_conflicts)
    for c in conflicts:
        if id(c) not in covered:
            reason_parts.append(c.description)

    return " | ".join(reason_parts)


def run_consensus(
    diagnosis_output: Optional[dict],
    lab_output: Optional[dict],
    imaging_output: Optional[dict],
    drug_safety_output: Optional[dict],
    patient_state: Optional[dict],
) -> dict:
    """
    Core consensus pipeline. Shared by LangGraph node and REST endpoint.
    Returns ConsensusOutput dict.
    """
    # Step 1: Detect conflicts
    conflicts = detect_conflicts(
        diagnosis_output=diagnosis_output,
        lab_output=lab_output,
        imaging_output=imaging_output,
        drug_safety_output=drug_safety_output,
    )

    # Step 2: Route
    route = route_consensus(conflicts)

    resolution = None
    consensus_status = "FULL_CONSENSUS"
    human_review_required = False
    escalation_flag = None

    # Step 3: Handle each route
    if route == "no_conflict":
        consensus_status = "FULL_CONSENSUS"

    elif route == "resolve":
        primary_conflict = max(
            conflicts,
            key=lambda c: {"HIGH": 2, "MODERATE": 1, "LOW": 0}.get(c.severity, 0)
        )
        resolution = tiebreaker.resolve(primary_conflict, patient_state or {})

        if resolution:
            consensus_status = "CONFLICT_RESOLVED"
        else:
            # Tiebreaker unavailable (ChromaDB down or collection empty) —
            # fall back to conservative escalation WITH a proper escalation_flag
            consensus_status = "ESCALATION_REQUIRED"
            human_review_required = True
            max_sev = get_max_severity(conflicts)
            escalation_flag = {
                "priority": "URGENT" if max_sev == "HIGH" else "MODERATE",
                "reason": (
                    f"Tiebreaker RAG unavailable. Manual review required. "
                    + build_escalation_reason(conflicts)
                ),
                "recommended_actions": build_escalation_actions(conflicts),
            }

    elif route == "escalate":
        consensus_status = "ESCALATION_REQUIRED"
        human_review_required = True

        escalation_actions = build_escalation_actions(conflicts)
        max_sev = get_max_severity(conflicts)

        # FIX: Use build_escalation_reason() to cover ALL conflicts in the reason
        escalation_flag = {
            "priority": "URGENT" if max_sev == "HIGH" else "MODERATE",
            "reason": build_escalation_reason(conflicts),
            "recommended_actions": escalation_actions,
        }

    # Step 4: Aggregate confidence
    # FIX: Pass conflicts list so imaging penalty logic knows what's already escalated
    aggregate_confidence = compute_aggregate_confidence(
        diagnosis_output, lab_output, imaging_output, resolution,
        conflicts=conflicts,
    )

    # Step 5: Build final assessment
    top_dx = ""
    top_icd10 = ""
    top_dx_display = ""
    if resolution and resolution.get("resolved_diagnosis"):
        top_icd10 = resolution["resolved_diagnosis"]
        top_dx_display = resolution.get("resolved_diagnosis_display", top_icd10)
        top_dx = f"{top_icd10} — {top_dx_display}"
    elif diagnosis_output:
        top_icd10 = diagnosis_output.get("top_icd10_code", "")
        top_dx_display = diagnosis_output.get("top_diagnosis", "")
        top_dx = f"{top_icd10} — {top_dx_display}" if top_icd10 else top_dx_display

    # Build consensus summary
    if consensus_status == "FULL_CONSENSUS":
        sources = []
        if diagnosis_output:
            sources.append("diagnosis")
        if lab_output and lab_output.get("diagnosis_confirmation", {}).get("confirms_top_diagnosis"):
            sources.append("lab analysis")
        if imaging_output and imaging_output.get("confirms_diagnosis") and not imaging_output.get("mock"):
            sources.append("imaging")
        source_str = " and ".join(sources) or "clinical assessment"
        summary = (
            f"All diagnostic modalities agree: {top_dx_display} with "
            f"{aggregate_confidence:.0%} aggregate confidence. "
            f"Consistent findings from {source_str}."
        )
    elif consensus_status == "CONFLICT_RESOLVED":
        summary = (
            f"Conflict detected and resolved: {conflicts[0].description.rstrip('.')}. "
            f"Resolution: {resolution.get('reasoning', 'Tiebreaker RAG applied').rstrip('.')}."
        )
    else:
        conflict_count = len(conflicts)
        # Use the highest-priority conflict description for the summary (full, unsliced).
        # The complete multi-conflict reason is already in escalation_flag.reason —
        # no need to duplicate and truncate it here.
        primary_reason = build_escalation_reason(conflicts)
        # Trim trailing period from reason before appending our own sentence
        primary_reason_clean = primary_reason.rstrip(".")
        summary = (
            f"Escalation required ({conflict_count} conflict(s) detected). "
            f"{primary_reason_clean}. "
            "Human clinical review recommended before proceeding."
        )

    return {
        "consensus_status": consensus_status,
        "final_diagnosis": top_dx or None,
        "final_icd10_code": top_icd10 or None,
        "aggregate_confidence": aggregate_confidence,
        "confidence_components": {
            "diagnosis_agent_weight": WEIGHTS["diagnosis"],
            "lab_agent_weight": WEIGHTS["lab"],
            "imaging_agent_weight": WEIGHTS["imaging"],
        },
        "human_review_required": human_review_required,
        "escalation_flag": escalation_flag,
        "conflict_count": len(conflicts),

        # FIX: Include confidence_a and confidence_b so Explanation Agent
        # has full conflict data without having to re-derive it
        "conflicts": [
            {
                "type": c.type,
                "severity": c.severity,
                "description": c.description,
                "agent_a": c.agent_a,
                "output_a": c.output_a,
                "confidence_a": round(c.confidence_a, 3),
                "agent_b": c.agent_b,
                "output_b": c.output_b,
                "confidence_b": round(c.confidence_b, 3),
            }
            for c in conflicts
        ],
        "resolution": resolution,
        "consensus_summary": summary,
        "partial_outputs_available": True,
    }


# ── LangGraph Node ─────────────────────────────────────────────────────────────

def consensus_node(state: MediTwinState) -> dict:
    result = run_consensus(
        diagnosis_output=state.get("diagnosis_output"),
        lab_output=state.get("lab_output"),
        imaging_output=state.get("imaging_output"),
        drug_safety_output=state.get("drug_safety_output"),
        patient_state=state.get("patient_state"),
    )
    return {
        "detected_conflicts": result["conflicts"],
        "consensus_status": result["consensus_status"],
        "human_review_required": result["human_review_required"],
        "final_assessment": result,
    }


def route_after_consensus(state: MediTwinState) -> str:
    status = state.get("consensus_status", "FULL_CONSENSUS")
    if status == "ESCALATION_REQUIRED":
        return "escalation"
    return "explanation"


def build_consensus_subgraph() -> StateGraph:
    graph = StateGraph(MediTwinState)
    graph.add_node("consensus", consensus_node)
    graph.add_edge(START, "consensus")
    graph.add_conditional_edges(
        "consensus",
        route_after_consensus,
        {
            "explanation": END,
            "escalation":  END,
        }
    )
    return graph.compile()


# ── FastAPI REST endpoint ──────────────────────────────────────────────────────

class ConsensusRequest(BaseModel):
    diagnosis_output:    Optional[dict] = None
    lab_output:          Optional[dict] = None
    imaging_output:      Optional[dict] = None
    drug_safety_output:  Optional[dict] = None
    patient_state:       Optional[dict] = None


class ConsensusResponse(BaseModel):
    consensus_status:       str
    final_diagnosis:        Optional[str]
    final_icd10_code:       Optional[str]
    aggregate_confidence:   float
    confidence_components:  dict
    human_review_required:  bool
    escalation_flag:        Optional[dict]
    conflict_count:         int
    conflicts:              list
    resolution:             Optional[dict]
    consensus_summary:      str
    partial_outputs_available: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("✓ Consensus + Escalation Agent started")
    yield
    print("✓ Consensus Agent shutdown")


app = FastAPI(
    title="MediTwin Consensus + Escalation Agent",
    description="Conflict detection, tiebreaker RAG, and aggregate confidence scoring",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(stream_router)


@app.post("/consensus", response_model=ConsensusResponse)
async def consensus(request: ConsensusRequest) -> ConsensusResponse:
    try:
        result = run_consensus(
            diagnosis_output=request.diagnosis_output,
            lab_output=request.lab_output,
            imaging_output=request.imaging_output,
            drug_safety_output=request.drug_safety_output,
            patient_state=request.patient_state,
        )
        return ConsensusResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Consensus failed: {e}")


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "agent": "consensus",
        "version": "1.0.0",
        "conflict_types": [
            "diagnosis_lab_mismatch",
            "imaging_clinical_dissociation",
            "treatment_contraindicated",
        ],
        "routing_options": ["no_conflict", "resolve", "escalate"],
        "tiebreaker_ready": tiebreaker._ready,
        "confidence_weights": WEIGHTS,
    }


from fastapi import Request
from fastapi.responses import JSONResponse

@app.get("/.well-known/agent-card.json")
async def agent_card(request: Request):
    base_url = str(request.base_url).rstrip("/").replace("http://", "https://")
    return JSONResponse({
        "name": "MediTwin Consensus + Escalation Agent",
        "description": (
            "Cross-agent conflict resolution and confidence aggregation agent for MediTwin AI. "
            "Collects outputs from the Diagnosis, Lab Analysis, Imaging Triage, and Drug Safety "
            "agents, runs deterministic conflict detection across three conflict types "
            "(diagnosis_lab_mismatch, imaging_clinical_dissociation, treatment_contraindicated), "
            "and routes to one of three outcomes: FULL_CONSENSUS (no conflicts), "
            "CONFLICT_RESOLVED (tiebreaker RAG resolves the highest-severity conflict), or "
            "ESCALATION_REQUIRED (human review flagged with priority + recommended actions). "
            "Computes a weighted aggregate confidence score (Diagnosis 35%, Lab 30%, Imaging 25%, "
            "Tiebreaker bonus 5%, capped at 0.99). Operates as both a LangGraph conditional node "
            "inside the orchestrator's StateGraph and as a standalone REST microservice at "
            "POST /consensus. Outputs ConsensusOutput for the Explanation Agent."
        ),
        "version": "1.0.0",
        "url": base_url,
        "provider": {
            "organization": "MediTwin AI",
            "name": "Tayyab Hussain",
            "url": "https://github.com/hssn5667/consensus-agent"
        },
        "supportedInterfaces": [
            {
                "url": f"{base_url}/consensus",
                "protocolBinding": "HTTP+JSON",
                "protocolVersion": "1.0",
                "description": (
                    "Blocking consensus — runs the full conflict detection + routing + confidence "
                    "aggregation pipeline and returns a complete ConsensusResponse."
                )
            },
            {
                "url": f"{base_url}/stream",
                "protocolBinding": "HTTP+SSE",
                "protocolVersion": "1.0",
                "description": (
                    "SSE streaming consensus — emits status/result/complete events in real time "
                    "as each pipeline step (conflict detection, routing, tiebreaker, scoring) "
                    "completes."
                )
            }
        ],
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
            "conflictDetection": True,
            "tiebreakerRag": True,
            "humanEscalation": True,
            "aggregateConfidence": True,
            "langgraphNode": True
        },
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json", "text/event-stream"],
        "skills": [
            {
                "id": "run_consensus",
                "name": "Run Consensus + Escalation (Blocking)",
                "description": (
                    "Full 5-step consensus pipeline: (1) conflict detection — pure Python "
                    "deterministic rules check all pairwise agent outputs for "
                    "diagnosis_lab_mismatch (lab confidence boost vs diagnosis confidence "
                    "delta), imaging_clinical_dissociation (imaging prediction vs diagnosis "
                    "ICD-10 code relevance), and treatment_contraindicated (drug safety flags "
                    "from Drug Safety Agent); (2) route — no_conflict → skip, resolve → run "
                    "tiebreaker RAG on highest-severity conflict, escalate → flag for human "
                    "review; (3) tiebreaker RAG — ChromaDB retrieval to find guideline "
                    "consensus for conflicting diagnoses, returns resolved_diagnosis + "
                    "reasoning; (4) confidence aggregation — weighted score across Diagnosis "
                    "(0.35), Lab (0.30), Imaging (0.25) with tiebreaker bonus (0.05), imaging "
                    "penalty only when clinically relevant, capped at 0.99; (5) build "
                    "ConsensusOutput — status, final diagnosis, aggregate confidence, all "
                    "conflicts with both-agent details, escalation flag with priority + "
                    "recommended actions, and human-readable summary."
                ),
                "tags": ["conflict-detection", "tiebreaker", "rag", "chromadb", "escalation",
                         "confidence", "diagnosis", "lab", "imaging", "drug-safety"],
                "inputModes": ["application/json"],
                "outputModes": ["application/json"]
            },
            {
                "id": "stream_consensus",
                "name": "Stream Consensus (SSE)",
                "description": (
                    "SSE streaming variant of run_consensus. Emits ordered events: status "
                    "(conflict detection, routing, tiebreaker, scoring), result (per-step "
                    "output summary), and a final complete event containing the full "
                    "ConsensusResponse with all conflicts and the escalation flag."
                ),
                "tags": ["sse", "streaming", "consensus", "real-time"],
                "inputModes": ["application/json"],
                "outputModes": ["text/event-stream"]
            }
        ],
        "consensusConfig": {
            "conflictTypes": [
                {
                    "id": "diagnosis_lab_mismatch",
                    "description": "Lab confidence boost is too low or contradicts the top diagnosis confidence",
                    "severity": "MODERATE"
                },
                {
                    "id": "imaging_clinical_dissociation",
                    "description": "CNN imaging prediction contradicts the top diagnosis for a respiratory ICD code",
                    "severity": "HIGH"
                },
                {
                    "id": "treatment_contraindicated",
                    "description": "Drug Safety Agent flags a CRITICAL allergy or drug-drug interaction",
                    "severity": "HIGH"
                }
            ],
            "routingOptions": {
                "no_conflict":  "FULL_CONSENSUS — all agents agree, aggregate confidence computed",
                "resolve":      "CONFLICT_RESOLVED — tiebreaker RAG resolves highest-severity conflict",
                "escalate":     "ESCALATION_REQUIRED — human review flagged with priority + recommended actions"
            },
            "confidenceWeights": {
                "diagnosis_agent":  0.35,
                "lab_agent":        0.30,
                "imaging_agent":    0.25,
                "tiebreaker_bonus": 0.05,
                "cap":              0.99,
                "floor":            0.30
            },
            "tiebreakerConfig": {
                "method": "ChromaDB RAG retrieval",
                "collection": "medical_knowledge",
                "fallback": "Conservative escalation to ESCALATION_REQUIRED if ChromaDB unavailable"
            },
            "dualModeArchitecture": {
                "langgraphNode": "consensus_node() — called inside orchestrator StateGraph, routes to explanation or escalation",
                "restEndpoint": "POST /consensus — standalone HTTP microservice for direct calls"
            },
            "escalationPriorities": {
                "URGENT":   "At least one HIGH-severity conflict (imaging dissociation or treatment contraindicated)",
                "MODERATE": "Only MODERATE-severity conflicts (diagnosis-lab mismatch)"
            }
        }
    })

