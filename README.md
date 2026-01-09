# BeliefGuard

Adversarial Belief Graph for near-zero hallucination AI state management.

## What Makes This Unique

Unlike simple fact-checking databases, BeliefGuard uses:

1. **Dynamic Belief Graph** - Every claim has confidence scores, dependencies, and temporal validity
2. **Devil's Advocate Validation** - New claims are challenged in an adversarial debate before acceptance
3. **Confidence Cascades** - Weak premises automatically reduce confidence in dependent conclusions
4. **Self-Auditing** - Synthetic questions probe for hidden contradictions

```
User Input → Agent Response → Devil's Advocate Challenge
                                      ↓
                            Survives? → Add to Belief Graph
                            Fails?   → Regenerate Response
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from belief_guard import BeliefGuardAgent

# Your LLM call function (OpenAI, Anthropic, etc.)
def my_llm(system_prompt: str, user_message: str) -> str:
    # ... your API call here ...
    return response_text

# Create agent
agent = BeliefGuardAgent(
    llm_call=my_llm,
    persistence_path="beliefs.json",
    enable_debate=True,
)

# Add known facts
agent.add_user_stated_belief("User's name is Alice")

# Chat with belief-aware responses
response = agent.chat("What is my name?")
# → "Your name is Alice" (verified against belief graph)

# Run consistency audit
audit = agent.run_audit()
print(audit['status'])  # 'healthy' | 'issues_found' | 'critical'
```

## API Keys

Set one of these environment variables:
- `OPENAI_API_KEY` - For GPT models
- `ANTHROPIC_API_KEY` - For Claude models
- `GOOGLE_API_KEY` - For Gemini models

## Running the Demo

```bash
python -m examples.demo
```

## Architecture

```
belief_guard/
├── belief_node.py   # BeliefNode dataclass with confidence tracking
├── belief_graph.py  # Graph storage with cascade propagation
├── advocate.py      # Devil's Advocate adversarial validation
├── auditor.py       # Self-consistency checker
└── agent.py         # Main agent wrapper
```


