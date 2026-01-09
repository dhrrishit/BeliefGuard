from typing import List, Tuple, Callable
import json
import random

from .belief_graph import BeliefGraph
from .belief_node import BeliefNode

LLMCallable = Callable[[str, str], str]

class SelfAuditor:
    CONSISTENCY_CHECK_PROMPT = """You are testing a knowledge base for logical consistency.
Given these beliefs, generate test questions that would reveal contradictions.

Focus on:
1. If A implies B, check both directions
2. Find beliefs that might secretly contradict each other
3. Test edge cases and boundary conditions

Respond in JSON:
{
    "test_questions": [
        {"question": "...", "expected_answer": "...", "tests_beliefs": ["belief_id1", "belief_id2"]}
    ],
    "potential_issues": ["any immediate issues you spot"]
}"""
    
    CONTRADICTION_ANALYSIS_TEMPLATE = """Analyze if these two beliefs can both be true:

BELIEF A: %s
BELIEF B: %s

Consider:
- Direct contradiction
- Implicit contradiction (they can't both be true given normal assumptions)
- Possible reconciliation

Respond in JSON with keys: contradicts (true/false), confidence (0.0 to 1.0), explanation (string), reconciliation (string)."""
    
    def __init__(self, graph: BeliefGraph, llm_call: LLMCallable):
        self.graph = graph
        self.llm_call = llm_call
    
    def generate_consistency_tests(self, sample_size: int = 10) -> List[dict]:
        beliefs = self.graph.get_high_confidence_beliefs(threshold=0.5)
        if not beliefs:
            return []
        
        sample = random.sample(beliefs, min(sample_size, len(beliefs)))
        beliefs_str = "\n".join(
            f"[{b.id[:8]}] {b.claim} (confidence: {self.graph.get_effective_confidence(b.id):.0%})"
            for b in sample
        )
        
        try:
            response = self.llm_call(
                self.CONSISTENCY_CHECK_PROMPT,
                f"BELIEFS:\n{beliefs_str}"
            )
            result = json.loads(response)
            return result.get("test_questions", [])
        except:
            return []
    
    def check_pair_consistency(
        self, 
        belief_a: BeliefNode, 
        belief_b: BeliefNode
    ) -> Tuple[bool, float, str]:
        prompt = self.CONTRADICTION_ANALYSIS_TEMPLATE % (belief_a.claim, belief_b.claim)
        
        try:
            response = self.llm_call("Analyze belief consistency.", prompt)
            result = json.loads(response)
            
            contradicts = result.get("contradicts", False)
            confidence = result.get("confidence", 0.5)
            explanation = result.get("explanation", "")
            
            return not contradicts, confidence, explanation
        except:
            return True, 0.5, "Unable to analyze"
    
    def full_audit(self) -> dict:
        issues = []
        
        contradictions = self.graph.find_all_contradictions()
        for a, b in contradictions:
            consistent, conf, explanation = self.check_pair_consistency(a, b)
            if not consistent and conf > 0.6:
                issues.append({
                    "type": "contradiction",
                    "description": explanation,
                    "belief_ids": [a.id, b.id],
                    "severity": "high" if conf > 0.8 else "medium"
                })
        
        expired = self.graph.get_expired_beliefs()
        for belief in expired:
            issues.append({
                "type": "expired",
                "description": f"Belief has expired: {belief.claim[:50]}",
                "belief_ids": [belief.id],
                "severity": "low"
            })
        
        for belief in self.graph.get_all_beliefs():
            if belief.dependencies:
                effective = self.graph.get_effective_confidence(belief.id)
                base = belief.effective_confidence()
                
                if effective < 0.3 and base > 0.5:
                    issues.append({
                        "type": "weak_chain",
                        "description": f"Belief '{belief.claim[:40]}' has weak dependencies",
                        "belief_ids": [belief.id] + belief.dependencies,
                        "severity": "medium"
                    })
        
        recommendations = self._generate_recommendations(issues)
        
        critical_count = sum(1 for i in issues if i.get("severity") == "high")
        if critical_count > 2:
            status = "critical"
        elif issues:
            status = "issues_found"
        else:
            status = "healthy"
        
        return {
            "status": status,
            "contradiction_count": len(contradictions),
            "weak_chain_count": sum(1 for i in issues if i["type"] == "weak_chain"),
            "expired_count": len(expired),
            "issues": issues,
            "recommendations": recommendations,
        }
    
    def _generate_recommendations(self, issues: List[dict]) -> List[str]:
        recommendations = []
        
        contradiction_issues = [i for i in issues if i["type"] == "contradiction"]
        if contradiction_issues:
            recommendations.append(
                f"Resolve {len(contradiction_issues)} contradiction(s) by reviewing conflicting beliefs"
            )
        
        weak_chains = [i for i in issues if i["type"] == "weak_chain"]
        if weak_chains:
            recommendations.append(
                f"Strengthen {len(weak_chains)} belief(s) with weak dependency chains"
            )
        
        expired = [i for i in issues if i["type"] == "expired"]
        if expired:
            recommendations.append(
                f"Review and refresh {len(expired)} expired belief(s)"
            )
        
        if not issues:
            recommendations.append("Belief graph is consistent. Consider adding more beliefs.")
        
        return recommendations
