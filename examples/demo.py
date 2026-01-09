import os
import json
from typing import Callable

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

def create_mock_llm() -> Callable[[str, str], str]:
    responses = {
        "challenge": json.dumps({
            "challenges": [
                "What is the source of this information?",
                "Is this consistent with other known facts?"
            ],
            "severity": "medium",
            "verdict": "needs_clarification",
            "reasoning": "Claim requires verification"
        }),
        "defend": json.dumps({
            "responses": ["Based on prior context", "Consistent with user statements"],
            "claim_still_valid": True,
            "adjusted_confidence": 0.8,
            "revised_claim": None
        }),
        "extract": json.dumps({
            "claims": [
                {"claim": "The user has 3 apples", "type": "quantity", "confidence_suggested": 0.9}
            ]
        }),
    }
    
    def mock_llm(system_prompt: str, user_message: str) -> str:
        if "find flaws" in system_prompt.lower() or "challenge" in system_prompt.lower():
            return responses["challenge"]
        elif "defend" in system_prompt.lower():
            return responses["defend"]
        elif "extract" in system_prompt.lower():
            return responses["extract"]
        else:
            return "I am a mock response. Configure an API key for real responses."
    
    return mock_llm

def create_openai_llm(api_key: str, model: str = "gpt-4o-mini") -> Callable[[str, str], str]:
    client = openai.OpenAI(api_key=api_key)
    
    def call_openai(system_prompt: str, user_message: str) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.7,
        )
        return response.choices[0].message.content
    
    return call_openai

def create_anthropic_llm(api_key: str, model: str = "claude-3-haiku-20240307") -> Callable[[str, str], str]:
    client = anthropic.Anthropic(api_key=api_key)
    
    def call_anthropic(system_prompt: str, user_message: str) -> str:
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text
    
    return call_anthropic

def create_gemini_llm(api_key: str, model: str = "gemini-2.0-flash") -> Callable[[str, str], str]:
    genai.configure(api_key=api_key)
    model_instance = genai.GenerativeModel(model)
    
    def call_gemini(system_prompt: str, user_message: str) -> str:
        combined_prompt = f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\nUSER MESSAGE:\n{user_message}"
        response = model_instance.generate_content(combined_prompt)
        return response.text
    
    return call_gemini

def get_llm_callable() -> Callable[[str, str], str]:
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key and HAS_OPENAI:
        print("✓ Using OpenAI API")
        return create_openai_llm(openai_key)
    
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key and HAS_ANTHROPIC:
        print("✓ Using Anthropic API")
        return create_anthropic_llm(anthropic_key)
        
    google_key = os.environ.get("GOOGLE_API_KEY")
    if google_key and HAS_GEMINI:
        print("✓ Using Gemini API")
        return create_gemini_llm(google_key)
    
    print("⚠ No API key found. Using mock LLM for demo.")
    print("  Set OPENAI_API_KEY, ANTHROPIC_API_KEY or GOOGLE_API_KEY for real responses.")
    return create_mock_llm()

def main():
    print("=" * 60)
    print("  BeliefGuard Demo - Adversarial Belief Graph System")
    print("=" * 60)
    print()
    
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from belief_guard import BeliefGuardAgent, BeliefGraph, SourceType
    
    llm = get_llm_callable()
    agent = BeliefGuardAgent(
        llm_call=llm,
        persistence_path="demo_beliefs.json",
        enable_debate=True,
    )
    
    print("\n[Step 1] Adding user-stated beliefs...")
    print("-" * 40)
    
    agent.add_user_stated_belief("The user's name is Alice", confidence=0.95)
    agent.add_user_stated_belief("Alice has 5 gold coins", confidence=0.9)
    agent.add_user_stated_belief("Alice is currently in the forest", confidence=0.85)
    
    print(agent.get_belief_summary())
    
    print("\n[Step 2] Testing belief-aware chat...")
    print("-" * 40)
    
    response1 = agent.chat("What items do I have?")
    print(f"Q: What items do I have?")
    print(f"A: {response1[:200]}...")
    
    print("\n[Step 3] Testing contradiction detection...")
    print("-" * 40)
    
    agent.graph.add_belief(
        claim="Alice is in the castle",
        confidence=0.7,
        source=SourceType.INFERRED
    )
    
    forest_belief = agent.graph.find_belief_by_claim("Alice is currently in the forest")
    castle_belief = agent.graph.find_belief_by_claim("Alice is in the castle")
    
    if forest_belief and castle_belief:
        agent.graph.mark_contradiction(forest_belief.id, castle_belief.id)
        print("✓ Marked contradiction between location beliefs")
    
    print("\n[Step 4] Running self-audit...")
    print("-" * 40)
    
    audit_result = agent.run_audit()
    print(f"Audit Status: {audit_result['status']}")
    print(f"Contradictions: {audit_result['contradiction_count']}")
    print(f"Issues: {len(audit_result['issues'])}")
    
    for rec in audit_result['recommendations']:
        print(f"  → {rec}")
    
    print("\n[Step 5] Final belief state...")
    print("-" * 40)
    print(agent.get_belief_summary())
    
    print("\n" + "=" * 60)
    print("Demo complete! Beliefs saved to 'demo_beliefs.json'")
    print("=" * 60)

if __name__ == "__main__":
    main()
