import json

from .model import parse_json_response
from .semantics import canonical, project_option
from .tools import VisualTools
from .relations import read_relation


AGENT_INSTRUCTIONS = """You answer questions about body identity and image coordinates using real observations.
Use original-image pixel coordinates. Anatomical left/right does not equal image left/right.
Maintain state with frame (body/screen/unknown), target, owner, body_identity, target_box, owner_box, anchor, visibility,
evidence_refs, unresolved_gaps. Identity is a hypothesis, never ground truth.
body_identity is strictly left/right/left_front/right_front/left_hind/right_hind/unknown, not a person name or phrase.
Boxes are [x1,y1,x2,y2] within the stated original width and height, never normalized to 0..1000.
For body frame, target_box and owner_box are required for a determinate answer; anchor may be null.
For screen frame, anchor must be a numeric [x,y] point with a question-specified meaning.
Choose at most one call each to crop_view(box:[x1,y1,x2,y2],context:0..2),
locate_parts(owner_box:[x1,y1,x2,y2] or null), render_frame(observation_ids:[existing IDs]).
Keep body context in crops when needed. Missing locator results are not evidence.
Return a single JSON object with state, action, arguments. To finish, action="answer"
and semantic_answer must be left/right/left_front/right_front/left_hind/right_hind/unknown.
Evidence references can only name original or real observation IDs. Never invent tool returns.
"""


def run_agent(policy, image_path, question, options, output, locator=None, tools_enabled=True):
    tools = VisualTools(image_path, output, locator)
    history, generations, views = [], [], [str(image_path)]
    result, reason = "unknown", "budget_exhausted"
    for step in range(4):
        prompt = AGENT_INSTRUCTIONS + f"\nOriginal image size: {tools.image.size}.\nQuestion: {question}"
        if not tools_enabled or step == 3:
            prompt += "\nNo tool calls permitted now. Answer or return unknown."
        prompt += "\nHistory: " + json.dumps(history, ensure_ascii=False)
        response = policy.generate(views, prompt)
        generations.append(response)
        try:
            decision = parse_json_response(response["text"])
            state = decision.get("state", {})
            if not isinstance(state, dict):
                raise ValueError("state must be a JSON object")
            available = {"original"} | {o["observation_id"] for o in tools.observations if o["status"] == "ok"}
            refs = state.get("evidence_refs", [])
            if not isinstance(refs, list) or any(ref not in available for ref in refs):
                raise ValueError("fabricated evidence reference")
            action = decision["action"]
            if action == "answer":
                declared = canonical(decision["semantic_answer"])
                result = read_relation(state, tools.image.size) if declared != "unknown" else "unknown"
                if result != declared:
                    raise ValueError("declared answer disagrees with typed state relation")
                if result != "unknown" and not refs:
                    raise ValueError("answer requires an observation reference")
                reason = "insufficient_evidence" if result == "unknown" else None
                history.append({"decision": decision})
                break
            if not tools_enabled or step == 3:
                raise ValueError("tool budget exhausted")
            obs = tools.execute(action, decision.get("arguments", {}))
            # Artifact paths are retained in audit logs, not exposed as visual/textual clues.
            public = {k:v for k,v in obs.items() if k not in ("view_path", "image_sha256", "view_sha256")}
            history.append({"decision": decision, "observation": public})
            if obs.get("view_path"):
                views.append(obs["view_path"])
        except (ValueError, KeyError, TypeError) as exc:
            result, reason = "unknown", "invalid_response: " + str(exc)
            history.append({"error": reason})
            break
    try:
        letter = project_option(result, options)
    except ValueError as exc:
        letter, result, reason = None, "unknown", "projection_failure: " + str(exc)
    return {"semantic_answer": result, "option": letter, "reason": reason,
        "state": history[-1].get("decision", {}).get("state", {}) if history else {},
        "trace": history, "observations": tools.observations, "generations": generations,
        "tool_calls": len(tools.used), "generated_tokens": sum(g["generated_tokens"] for g in generations),
        "elapsed_seconds": sum(g["elapsed_seconds"] for g in generations) + sum(o["elapsed_seconds"] for o in tools.observations)}

