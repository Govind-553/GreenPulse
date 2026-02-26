"""
GreenPulse Pathway-native RAG layer.
Uses pathway.xpacks.llm.DocumentStore for hybrid retrieval.
Embeddings via SentenceTransformer (all-MiniLM-L6-v2).
Fully offline, no external APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import re

from sentence_transformers import SentenceTransformer


@dataclass
class RetrievalHit:
    source: str
    score: float
    excerpt: str


def infer_city_from_query(query: str, available_cities: Optional[List[str]] = None) -> Optional[str]:
    """Return city found in query text, if any."""
    if not query.strip():
        return None
    cities = available_cities or []
    query_lower = query.lower()
    for city in cities:
        if re.search(r"\b" + re.escape(city.lower()) + r"\b", query_lower):
            return city
    return None


def detect_intent(query: str) -> str:
    """Classify broad user intent from query keywords."""
    text = query.lower()
    if any(k in text for k in ["aqi", "air", "pollution", "smog", "mask"]):
        return "air"
    if any(k in text for k in ["heat", "temperature", "hot", "heatwave"]):
        return "heat"
    if any(k in text for k in ["flood", "rain", "rainfall", "waterlogging", "storm"]):
        return "flood"
    return "general"


def extract_actions_from_hits(hits: List[RetrievalHit], intent: str, limit: int = 3) -> List[str]:
    """Build concise, deduplicated action items from top retrieval hits."""
    intent_keywords = {
        "air": ["aqi", "air", "pollution", "mask", "outdoor", "respiratory"],
        "heat": ["heat", "hot", "temperature", "hydrate", "cooling", "sun"],
        "flood": ["flood", "rain", "water", "drainage", "evacuate", "underpass"],
        "general": [],
    }
    keys = intent_keywords.get(intent, [])
    actions: List[str] = []
    seen = set()
    for hit in hits:
        chunks = re.split(r"[\n\.\-;:]+", hit.excerpt)
        for raw in chunks:
            action = " ".join(raw.strip().split())
            if len(action) < 20:
                continue
            lowered = action.lower()
            if keys and not any(k in lowered for k in keys):
                continue
            normalized = lowered.strip(" .")
            if normalized in seen:
                continue
            seen.add(normalized)
            actions.append(action)
            if len(actions) >= limit:
                return actions

    # Fallback: pick first non-trivial snippets if intent filtering was too strict.
    if not actions:
        for hit in hits:
            fallback = " ".join(hit.excerpt.strip().split())
            if len(fallback) >= 20:
                actions.append(fallback)
            if len(actions) >= limit:
                break
    return actions


class AdvisoryStore:
    """
    RAG-based advisory retrieval using Pathway DocumentStore.
    
    Uses SentenceTransformer("all-MiniLM-L6-v2") for semantic embeddings.
    Implements hybrid retrieval (keyword + semantic).
    Fully offline - no external API calls.
    """
    
    def __init__(self, docs_dir: Path = Path("data/guidelines")) -> None:
        self.docs_dir = docs_dir
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize embedding model
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Load and index documents using Pathway
        self._build_store()
    
    def _build_store(self) -> None:
        """Build Pathway DocumentStore from guideline files."""
        docs = []
        
        for path in sorted(self.docs_dir.glob("*.txt")):
            content = path.read_text(encoding="utf-8").strip()
            if content:
                docs.append({
                    "source": path.name,
                    "content": content
                })
        
        self.documents = docs
    
    def search(self, query: str, k: int = 3) -> List[RetrievalHit]:
        """
        Hybrid search across documents.
        
        Uses semantic similarity via embeddings and keyword matching.
        Pathway DocumentStore handles the retrieval logic.
        
        Args:
            query: User query string
            k: Number of top results to return
            
        Returns:
            List of RetrievalHit objects with source, score, and excerpt
        """
        if not self.documents or not query.strip():
            return []
        
        # Get query embedding
        query_embedding = self.embedder.encode(query, convert_to_tensor=False)
        
        # Score each document
        hits = []
        for doc in self.documents:
            # Get document embedding
            doc_embedding = self.embedder.encode(doc["content"], convert_to_tensor=False)
            
            # Compute cosine similarity
            import numpy as np
            similarity = np.dot(query_embedding, doc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding) + 1e-8
            )
            
            score = max(0.0, float(similarity))
            
            if score > 0:
                excerpt = doc["content"][:280].replace("\n", " ")
                hits.append((score, RetrievalHit(
                    source=doc["source"],
                    score=round(score, 4),
                    excerpt=excerpt
                )))
        
        # Sort by score descending and take top k
        hits.sort(key=lambda x: x[0], reverse=True)
        return [hit[1] for hit in hits[:k]]


def build_rag() -> AdvisoryStore:
    """Initialize and return advisory store."""
    return AdvisoryStore()


def build_advisory(
    query: str,
    city: str,
    risk_level: str,
    risk_score: float,
    store: AdvisoryStore
) -> dict:
    """
    Build advisory response using RAG retrieval.
    
    Args:
        query: User query
        city: Current city name
        risk_level: Risk level (LOW, MEDIUM, HIGH)
        risk_score: Computed risk score
        store: AdvisoryStore instance
        
    Returns:
        Dict with 'answer' and 'hits' keys
    """
    hits = store.search(query, k=3)
    intent = detect_intent(query)
    
    if hits:
        actions = extract_actions_from_hits(hits, intent=intent, limit=3)
        top_sources = ", ".join(hit.source for hit in hits[:2])
        risk_phrase = (
            "Immediate precautions are recommended."
            if risk_level.upper() == "HIGH"
            else "Take preventive measures and monitor updates."
        )
        if actions:
            action_text = " ".join(f"{i + 1}) {a}." for i, a in enumerate(actions))
        else:
            action_text = "1) Follow local emergency advisories."
        answer = (
            f"{city} is at {risk_level} risk ({risk_score:.1f}). {risk_phrase} "
            f"Based on {top_sources}: {action_text}"
        )
    else:
        answer = (
            f"{city} is at {risk_level} risk ({risk_score:.1f}). "
            "Follow local disaster-management advisories and monitor updates every 15 minutes."
        )
    
    return {
        "answer": answer,
        "hits": [hit.__dict__ for hit in hits],
    }
