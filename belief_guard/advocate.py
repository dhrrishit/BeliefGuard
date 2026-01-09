from typing import Optional, Tuple, List, Callable
import json

LLMCallable = Callable[[str, str], str]

class DevilsAdvocate:
    CHALLENGE_SYSTEM_PROMPT = """You are a rigorous fact-checker and logic validator.
Your job is to find flaws, contradictions, and unsupported assumptions in claims.

Be adversarial but fair. Look for:
1. Logical inconsistencies
2. Contradictions with established facts
3. Unsupported leaps of reasoning
4. Vague or unfalsifiable claims

Respond in JSON format:
{
    "challenges": ["list of specific challenges to the claim"],
    "severity": "low|medium|high|critical",
    "verdict": "accept|reject|needs_clarification",
    "reasoning": "brief explanation"
}"""

    DEFENSE_SYSTEM_PROMPT = """You are defending a claim that has been challenged.
Provide clear, logical responses to each challenge.
Be honest - if a challenge is valid, acknowledge it.

Respond in JSON format:
{
    "responses": ["response to each challenge in order"],
    "claim_still_valid": true|false,
    "adjusted_confidence": 0.0 to 1.0,
    "revised_claim": "if needed, a more accurate version of the claim"
}"""

    def __init__(self, llm_call: LLMCallable):
        self.llm_call = llm_call
    
    def challenge(
        self,
        claim: str,
        context_beliefs: List[str] = None,
    ) -> Tuple[str, List[str]]:
        context_str = ""
        if context_beliefs:
            context_str = "\n\nExisting beliefs to check against:\n" + "\n".join(
                f"- {b}" for b in context_beliefs[:10]
            )
        
        user_message = f"""Analyze this claim for flaws:

CLAIM: {claim}
{context_str}

Generate challenges to test this claim's validity."""
        
        try:
            response = self.llm_call(self.CHALLENGE_SYSTEM_PROMPT, user_message)
            result = json.loads(response)
            return result.get("severity", "medium"), result.get("challenges", [])
        except (json.JSONDecodeError, KeyError):
            return "medium", ["Unable to parse challenge response"]
    
    def defend(
        self,
        claim: str,
        challenges: List[str],
    ) -> Tuple[bool, float, Optional[str]]:
        challenges_str = "\n".join(f"{i+1}. {c}" for i, c in enumerate(challenges))
        
        user_message = f"""CLAIM: {claim}

CHALLENGES:
{challenges_str}

Defend this claim against each challenge."""
        
        try:
            response = self.llm_call(self.DEFENSE_SYSTEM_PROMPT, user_message)
            result = json.loads(response)
            
            survived = result.get("claim_still_valid", False)
            confidence = result.get("adjusted_confidence", 0.5)
            revised = result.get("revised_claim") if not survived else None
            
            return survived, confidence, revised
        except (json.JSONDecodeError, KeyError):
            return False, 0.3, None
    
    def full_debate(
        self,
        claim: str,
        context_beliefs: List[str] = None,
        max_rounds: int = 2,
    ) -> dict:
        current_claim = claim
        debate_log = []
        
        for round_num in range(max_rounds):
            severity, challenges = self.challenge(current_claim, context_beliefs)
            
            if not challenges or severity == "low":
                return {
                    "original_claim": claim,
                    "final_verdict": "accepted",
                    "final_confidence": 0.85,
                    "final_claim": current_claim,
                    "debate_log": debate_log,
                }
            
            survived, confidence, revised_claim = self.defend(current_claim, challenges)
            
            debate_log.append({
                "round": round_num + 1,
                "challenges": challenges,
                "survived": survived,
                "confidence_after": confidence,
            })
            
            if not survived:
                if revised_claim:
                    current_claim = revised_claim
                else:
                    return {
                        "original_claim": claim,
                        "final_verdict": "rejected",
                        "final_confidence": confidence,
                        "final_claim": claim,
                        "debate_log": debate_log,
                    }
            elif confidence >= 0.7:
                return {
                    "original_claim": claim,
                    "final_verdict": "accepted" if current_claim == claim else "modified",
                    "final_confidence": confidence,
                    "final_claim": current_claim,
                    "debate_log": debate_log,
                }
        
        return {
            "original_claim": claim,
            "final_verdict": "modified" if current_claim != claim else "accepted",
            "final_confidence": 0.6,
            "final_claim": current_claim,
            "debate_log": debate_log,
        }

class QuickValidator:
    QUICK_CHECK_PROMPT = """Quickly evaluate this claim for obvious issues.
Only flag critical problems. Be concise.

Respond in JSON:
{"valid": true|false, "issue": "brief issue if not valid, null otherwise"}"""
    
    def __init__(self, llm_call: LLMCallable):
        self.llm_call = llm_call
    
    def check(self, claim: str) -> Tuple[bool, Optional[str]]:
        try:
            response = self.llm_call(self.QUICK_CHECK_PROMPT, f"CLAIM: {claim}")
            result = json.loads(response)
            return result.get("valid", True), result.get("issue")
        except:
            return True, None
