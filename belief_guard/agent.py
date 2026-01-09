from typing import Callable, Optional, List, Dict, Any
import json
from datetime import datetime

from .belief_graph import BeliefGraph
from .belief_node import BeliefNode, SourceType
from .advocate import DevilsAdvocate
from .auditor import SelfAuditor

LLMCallable = Callable[[str, str], str]

class BeliefGuardAgent:
    BELIEF_EXTRACTION_PROMPT = """Analyze this response and extract any factual claims being made.
Focus on claims about:
- States of things (X is Y)
- Actions taken (X did Y)
- Relationships (X relates to Y)
- Quantities and measurements

Respond in JSON:
{
    "claims": [
        {
            "claim": "the specific claim",
            "type": "state|action|relationship|quantity|other",
            "confidence_suggested": 0.0 to 1.0
        }
    ]
}"""

    CONTEXT_INJECTION_PROMPT = """You are an AI assistant with a structured memory system.
Your beliefs and knowledge are tracked and verified for consistency.

CURRENT VERIFIED BELIEFS (treat as ground truth):
{beliefs}

IMPORTANT RULES:
1. Never contradict the verified beliefs above
2. If asked about something not in your beliefs, say you don't know
3. If you make a new claim, it will be fact-checked
4. Acknowledge uncertainty when appropriate

Now respond to the user."""

    def __init__(
        self,
        llm_call: LLMCallable,
        persistence_path: Optional[str] = None,
        enable_debate: bool = True,
        debate_threshold: float = 0.5,
        auto_audit_interval: int = 10,
    ):
        self.llm_call = llm_call
        self.graph = BeliefGraph(persistence_path)
        self.advocate = DevilsAdvocate(llm_call) if enable_debate else None
        self.auditor = SelfAuditor(self.graph, llm_call)
        
        self.enable_debate = enable_debate
        self.debate_threshold = debate_threshold
        self.auto_audit_interval = auto_audit_interval
        self.interaction_count = 0
        
        self.history: List[Dict[str, str]] = []
    
    def chat(
        self,
        user_message: str,
        additional_context: str = "",
    ) -> str:
        self.interaction_count += 1
        
        if self.auto_audit_interval > 0 and self.interaction_count % self.auto_audit_interval == 0:
            self._run_background_audit()
        
        beliefs_context = self._format_beliefs_for_context()
        system_prompt = self.CONTEXT_INJECTION_PROMPT.format(beliefs=beliefs_context)
        
        if additional_context:
            system_prompt += f"\n\nAdditional context: {additional_context}"
        
        response = self.llm_call(system_prompt, user_message)
        
        claims = self._extract_claims(response)
        
        validated_claims = []
        rejected_claims = []
        
        for claim_data in claims:
            claim = claim_data["claim"]
            suggested_conf = claim_data.get("confidence_suggested", 0.5)
            
            existing = self.graph.find_belief_by_claim(claim)
            if existing:
                validated_claims.append(claim)
                continue
            
            if self.enable_debate and self.advocate and suggested_conf >= self.debate_threshold:
                context_beliefs = [b.claim for b in self.graph.get_high_confidence_beliefs()]
                debate_result = self.advocate.full_debate(claim, context_beliefs)
                
                if debate_result["final_verdict"] == "rejected":
                    rejected_claims.append({
                        "claim": claim,
                        "reason": debate_result["debate_log"][-1] if debate_result["debate_log"] else "Failed validation"
                    })
                else:
                    self.graph.add_belief(
                        claim=debate_result["final_claim"],
                        confidence=debate_result["final_confidence"],
                        source=SourceType.DEBATE_SURVIVED,
                        source_detail=f"Survived {len(debate_result['debate_log'])} debate round(s)"
                    )
                    validated_claims.append(debate_result["final_claim"])
            else:
                self.graph.add_belief(
                    claim=claim,
                    confidence=suggested_conf * 0.7,
                    source=SourceType.INFERRED,
                )
                validated_claims.append(claim)
        
        if rejected_claims:
            response = self._regenerate_without_claims(user_message, response, rejected_claims)
        
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": response})
        
        return response
    
    def add_user_stated_belief(self, claim: str, confidence: float = 0.9) -> BeliefNode:
        return self.graph.add_belief(
            claim=claim,
            confidence=confidence,
            source=SourceType.USER_STATED,
            source_detail="Explicitly stated by user"
        )
    
    def query_beliefs(self, min_confidence: float = 0.5) -> List[Dict[str, Any]]:
        beliefs = self.graph.get_high_confidence_beliefs(min_confidence)
        return [
            {
                "claim": b.claim,
                "confidence": self.graph.get_effective_confidence(b.id),
                "source": b.source.value,
            }
            for b in beliefs
        ]
    
    def get_belief_summary(self) -> str:
        return self.graph.to_summary()
    
    def run_audit(self) -> dict:
        return self.auditor.full_audit()
    
    def _format_beliefs_for_context(self) -> str:
        beliefs = self.graph.get_high_confidence_beliefs(threshold=0.6)
        
        if not beliefs:
            return "(No verified beliefs yet)"
        
        lines = []
        for b in beliefs[:15]:
            conf = self.graph.get_effective_confidence(b.id)
            icon = "✓" if conf > 0.8 else "~"
            lines.append(f"{icon} {b.claim}")
        
        return "\n".join(lines)
    
    def _extract_claims(self, response: str) -> List[dict]:
        try:
            extraction = self.llm_call(
                self.BELIEF_EXTRACTION_PROMPT,
                f"RESPONSE TO ANALYZE:\n{response}"
            )
            result = json.loads(extraction)
            return result.get("claims", [])
        except:
            return []
    
    def _regenerate_without_claims(
        self,
        original_query: str,
        original_response: str,
        rejected_claims: List[dict]
    ) -> str:
        rejected_summary = "\n".join(
            f"- {rc['claim']}" for rc in rejected_claims
        )
        
        regenerate_prompt = f"""Your previous response contained claims that failed fact-checking.

REJECTED CLAIMS:
{rejected_summary}

Regenerate a response to the user's query WITHOUT these claims.
Be honest about what you don't know.

ORIGINAL QUERY: {original_query}
"""
        
        beliefs_context = self._format_beliefs_for_context()
        system_prompt = self.CONTEXT_INJECTION_PROMPT.format(beliefs=beliefs_context)
        
        return self.llm_call(system_prompt, regenerate_prompt)
    
    def _run_background_audit(self) -> None:
        audit = self.auditor.full_audit()
        
        if audit["status"] != "healthy":
            for issue in audit["issues"]:
                if issue["type"] == "contradiction":
                    for bid in issue["belief_ids"]:
                        current = self.graph.get_effective_confidence(bid)
                        self.graph.update_confidence(bid, current * 0.7)
            
            for belief in self.graph.get_expired_beliefs():
                self.graph.remove_belief(belief.id)
