from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List
from enum import Enum
import uuid

class SourceType(Enum):
    USER_STATED = "user_stated"
    INFERRED = "inferred"
    EXTERNAL_API = "external_api"
    DEBATE_SURVIVED = "debate_survived"
    ASSUMED = "assumed"

@dataclass
class BeliefNode:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    claim: str = ""
    confidence: float = 0.5
    source: SourceType = SourceType.ASSUMED
    source_detail: str = ""
    
    dependencies: List[str] = field(default_factory=list)
    dependents: List[str] = field(default_factory=list)
    contradicts: List[str] = field(default_factory=list)
    
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    last_verified: Optional[datetime] = None
    
    debate_attempts: int = 0
    debate_wins: int = 0
    
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at
    
    def get_debate_survival_rate(self) -> float:
        if self.debate_attempts == 0:
            return 0.0
        return self.debate_wins / self.debate_attempts
    
    def effective_confidence(self) -> float:
        base = self.confidence
        
        if self.debate_attempts > 0:
            survival = self.get_debate_survival_rate()
            base = 0.7 * base + 0.3 * survival
        
        if self.expires_at and not self.is_expired():
            time_left = (self.expires_at - datetime.now()).total_seconds()
            total_duration = (self.expires_at - self.created_at).total_seconds()
            if total_duration > 0:
                freshness = time_left / total_duration
                if freshness < 0.5:
                    base *= (0.5 + freshness)
        
        return min(max(base, 0.0), 1.0)
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "claim": self.claim,
            "confidence": self.confidence,
            "source": self.source.value,
            "source_detail": self.source_detail,
            "dependencies": self.dependencies,
            "dependents": self.dependents,
            "contradicts": self.contradicts,
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "last_verified": self.last_verified.isoformat() if self.last_verified else None,
            "debate_attempts": self.debate_attempts,
            "debate_wins": self.debate_wins,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "BeliefNode":
        return cls(
            id=data["id"],
            claim=data["claim"],
            confidence=data["confidence"],
            source=SourceType(data["source"]),
            source_detail=data.get("source_detail", ""),
            dependencies=data.get("dependencies", []),
            dependents=data.get("dependents", []),
            contradicts=data.get("contradicts", []),
            created_at=datetime.fromisoformat(data["created_at"]),
            expires_at=datetime.fromisoformat(data["expires_at"]) if data.get("expires_at") else None,
            last_verified=datetime.fromisoformat(data["last_verified"]) if data.get("last_verified") else None,
            debate_attempts=data.get("debate_attempts", 0),
            debate_wins=data.get("debate_wins", 0),
        )
