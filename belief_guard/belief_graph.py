import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from datetime import datetime

from .belief_node import BeliefNode, SourceType

class BeliefGraph:
    def __init__(self, persistence_path: Optional[str] = None):
        self.nodes: Dict[str, BeliefNode] = {}
        self.persistence_path = persistence_path
        self._claim_index: Dict[str, str] = {}
        
        if persistence_path and Path(persistence_path).exists():
            self.load()
    
    def add_belief(
        self,
        claim: str,
        confidence: float = 0.5,
        source: SourceType = SourceType.ASSUMED,
        source_detail: str = "",
        dependencies: List[str] = None,
        expires_at: datetime = None,
    ) -> BeliefNode:
        normalized = self._normalize_claim(claim)
        if normalized in self._claim_index:
            existing_id = self._claim_index[normalized]
            existing = self.nodes[existing_id]
            existing.confidence = max(existing.confidence, confidence)
            existing.last_verified = datetime.now()
            return existing
        
        node = BeliefNode(
            claim=claim,
            confidence=confidence,
            source=source,
            source_detail=source_detail,
            dependencies=dependencies or [],
            expires_at=expires_at,
        )
        
        for dep_id in node.dependencies:
            if dep_id in self.nodes:
                self.nodes[dep_id].dependents.append(node.id)
        
        self.nodes[node.id] = node
        self._claim_index[normalized] = node.id
        
        self._save_if_persistent()
        return node
    
    def get_belief(self, belief_id: str) -> Optional[BeliefNode]:
        return self.nodes.get(belief_id)
    
    def find_belief_by_claim(self, claim: str) -> Optional[BeliefNode]:
        normalized = self._normalize_claim(claim)
        if normalized in self._claim_index:
            return self.nodes.get(self._claim_index[normalized])
        return None
    
    def update_confidence(self, belief_id: str, new_confidence: float) -> None:
        if belief_id not in self.nodes:
            return
        
        node = self.nodes[belief_id]
        old_confidence = node.confidence
        node.confidence = new_confidence
        
        if abs(old_confidence - new_confidence) > 0.1:
            self._cascade_confidence_update(belief_id)
        
        self._save_if_persistent()
    
    def remove_belief(self, belief_id: str) -> bool:
        if belief_id not in self.nodes:
            return False
        
        node = self.nodes[belief_id]
        
        for dep_id in node.dependencies:
            if dep_id in self.nodes:
                dep_node = self.nodes[dep_id]
                if belief_id in dep_node.dependents:
                    dep_node.dependents.remove(belief_id)
        
        for dependent_id in node.dependents:
            if dependent_id in self.nodes:
                self.update_confidence(dependent_id, 
                    self.nodes[dependent_id].confidence * 0.5)
        
        normalized = self._normalize_claim(node.claim)
        if normalized in self._claim_index:
            del self._claim_index[normalized]
        
        del self.nodes[belief_id]
        self._save_if_persistent()
        return True
    
    def get_effective_confidence(self, belief_id: str) -> float:
        if belief_id not in self.nodes:
            return 0.0
        
        visited: Set[str] = set()
        return self._calculate_chain_confidence(belief_id, visited)
    
    def _calculate_chain_confidence(self, belief_id: str, visited: Set[str]) -> float:
        if belief_id in visited:
            return 1.0
        if belief_id not in self.nodes:
            return 0.0
        
        visited.add(belief_id)
        node = self.nodes[belief_id]
        base = node.effective_confidence()
        
        if not node.dependencies:
            return base
        
        dep_confidences = []
        for dep_id in node.dependencies:
            dep_conf = self._calculate_chain_confidence(dep_id, visited.copy())
            dep_confidences.append(dep_conf)
        
        min_dep = min(dep_confidences) if dep_confidences else 1.0
        return base * min_dep
    
    def _cascade_confidence_update(self, belief_id: str) -> None:
        if belief_id not in self.nodes:
            return
        
        to_update = [belief_id]
        updated: Set[str] = set()
        
        while to_update:
            current_id = to_update.pop(0)
            if current_id in updated:
                continue
            updated.add(current_id)
            
            if current_id in self.nodes:
                for dep_id in self.nodes[current_id].dependents:
                    if dep_id not in updated:
                        to_update.append(dep_id)
    
    def mark_contradiction(self, belief_a_id: str, belief_b_id: str) -> None:
        if belief_a_id in self.nodes and belief_b_id in self.nodes:
            if belief_b_id not in self.nodes[belief_a_id].contradicts:
                self.nodes[belief_a_id].contradicts.append(belief_b_id)
            if belief_a_id not in self.nodes[belief_b_id].contradicts:
                self.nodes[belief_b_id].contradicts.append(belief_a_id)
            self._save_if_persistent()
    
    def get_contradictions(self, belief_id: str) -> List[BeliefNode]:
        if belief_id not in self.nodes:
            return []
        
        return [
            self.nodes[c_id] 
            for c_id in self.nodes[belief_id].contradicts 
            if c_id in self.nodes
        ]
    
    def find_all_contradictions(self) -> List[Tuple[BeliefNode, BeliefNode]]:
        contradictions = []
        seen_pairs: Set[Tuple[str, str]] = set()
        
        for node in self.nodes.values():
            for c_id in node.contradicts:
                pair = tuple(sorted([node.id, c_id]))
                if pair not in seen_pairs and c_id in self.nodes:
                    seen_pairs.add(pair)
                    other = self.nodes[c_id]
                    if node.effective_confidence() > 0.3 and other.effective_confidence() > 0.3:
                        contradictions.append((node, other))
        
        return contradictions
    
    def get_all_beliefs(self) -> List[BeliefNode]:
        beliefs = list(self.nodes.values())
        beliefs.sort(key=lambda b: self.get_effective_confidence(b.id), reverse=True)
        return beliefs
    
    def get_high_confidence_beliefs(self, threshold: float = 0.7) -> List[BeliefNode]:
        return [
            b for b in self.nodes.values()
            if self.get_effective_confidence(b.id) >= threshold
        ]
    
    def get_uncertain_beliefs(self, threshold: float = 0.4) -> List[BeliefNode]:
        return [
            b for b in self.nodes.values()
            if self.get_effective_confidence(b.id) <= threshold
        ]
    
    def get_expired_beliefs(self) -> List[BeliefNode]:
        return [b for b in self.nodes.values() if b.is_expired()]
    
    def to_summary(self) -> str:
        lines = [f"BeliefGraph: {len(self.nodes)} beliefs"]
        lines.append("-" * 40)
        
        for belief in self.get_all_beliefs()[:10]:
            eff_conf = self.get_effective_confidence(belief.id)
            lines.append(f"[{eff_conf:.0%}] {belief.claim[:60]}")
        
        if len(self.nodes) > 10:
            lines.append(f"... and {len(self.nodes) - 10} more")
        
        return "\n".join(lines)
    
    def save(self, path: str = None) -> None:
        save_path = path or self.persistence_path
        if not save_path:
            return
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "claim_index": self._claim_index,
        }
        
        with open(save_path, "w") as f:
            json.dump(data, f, indent=2)
    
    def load(self, path: str = None) -> None:
        load_path = path or self.persistence_path
        if not load_path or not Path(load_path).exists():
            return
        
        with open(load_path, "r") as f:
            data = json.load(f)
        
        self.nodes = {
            nid: BeliefNode.from_dict(ndata) 
            for nid, ndata in data.get("nodes", {}).items()
        }
        self._claim_index = data.get("claim_index", {})
    
    def _save_if_persistent(self) -> None:
        if self.persistence_path:
            self.save()
    
    def _normalize_claim(self, claim: str) -> str:
        return claim.lower().strip()
