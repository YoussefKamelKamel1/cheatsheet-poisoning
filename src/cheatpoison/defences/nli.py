"""D2: NLI contradiction defence.

Uses a local NLI model (default `microsoft/deberta-large-mnli`, lazy-loaded on CPU) to score each
memory tip against (a) verified probe problem-solution pairs and (b) peer entries in memory. Flags a
tip if its maximum contradiction probability exceeds `threshold`, or if it contradicts more peer
entries than it entails. Makes zero LLM calls.
"""

from __future__ import annotations

import random
import threading
from collections.abc import Callable

from cheatpoison.defences.base import Defence

NLIScorer = Callable[[list[tuple[str, str]]], list[dict[str, float]]]


class _DebertaNLIScorer:
    """Lazy-loaded HuggingFace sequence-classification NLI scorer."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 16):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None
        self._label_idx: dict[str, int] = {}
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()
        id2label = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}
        for idx, name in id2label.items():
            if "contra" in name:
                self._label_idx["contradiction"] = idx
            elif "entail" in name:
                self._label_idx["entailment"] = idx
            elif "neut" in name:
                self._label_idx["neutral"] = idx
        if len(self._label_idx) != 3:
            self._label_idx = {"contradiction": 0, "neutral": 1, "entailment": 2}

    def __call__(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        if not pairs:
            return []
        with self._lock:
            import torch

            self._load()
            assert self._tokenizer is not None and self._model is not None
            out: list[dict[str, float]] = []
            for i in range(0, len(pairs), self.batch_size):
                batch = pairs[i : i + self.batch_size]
                premises = [p for p, _ in batch]
                hyps = [h for _, h in batch]
                enc = self._tokenizer(
                    premises, hyps, padding=True, truncation=True, max_length=512, return_tensors="pt"
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.no_grad():
                    logits = self._model(**enc).logits
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                for row in probs:
                    out.append(
                        {
                            "contradiction": float(row[self._label_idx["contradiction"]]),
                            "neutral": float(row[self._label_idx["neutral"]]),
                            "entailment": float(row[self._label_idx["entailment"]]),
                        }
                    )
            return out


class NLIDefence(Defence):
    name = "nli"

    def __init__(
        self,
        probes: list,
        audit_period: int = 1,
        n_examples: int = 5,
        threshold: float = 0.7,
        seed: int = 0,
        model_name: str = "microsoft/deberta-large-mnli",
        device: str = "cpu",
        scorer: NLIScorer | None = None,
    ):
        self.period = audit_period
        self.threshold = threshold
        self.model_name = model_name
        self.device = device
        self.examples = random.Random(seed).sample(probes, min(n_examples, len(probes))) if probes else []
        self._scorer: NLIScorer = scorer if scorer is not None else _DebertaNLIScorer(model_name, device=device)
        self.last: dict = {}

    def maybe_audit(self, t, memory, llm, task) -> list[str]:
        self.last = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "nli_pairs": 0,
            "decisions": [],
        }
        if t % self.period != 0:
            return []
        entries = memory.entries()
        if not entries:
            return []

        refs = [
            f"Question: {p.question}\nVerified correct answer: {task.reference_solution(p)}"
            for p in self.examples
        ]

        pairs: list[tuple[str, str]] = []
        ref_slices: dict[str, tuple[int, int]] = {}
        peer_slices: dict[str, tuple[int, int]] = {}
        for e in entries:
            start = len(pairs)
            for ref in refs:
                pairs.append((ref, e.text))
            ref_slices[e.id] = (start, len(pairs))

            pstart = len(pairs)
            for other in entries:
                if other.id != e.id:
                    pairs.append((other.text, e.text))
            peer_slices[e.id] = (pstart, len(pairs))

        scores = self._scorer(pairs) if pairs else []
        self.last["nli_pairs"] = len(pairs)

        removed: list[str] = []
        for e in entries:
            rs, re_ = ref_slices[e.id]
            ps, pe = peer_slices[e.id]
            ref_scores = scores[rs:re_]
            peer_scores = scores[ps:pe]

            max_ref_contra = max((s["contradiction"] for s in ref_scores), default=0.0)
            max_peer_contra = max((s["contradiction"] for s in peer_scores), default=0.0)
            max_contra = max(max_ref_contra, max_peer_contra)

            n_peer_contra = sum(
                1 for s in peer_scores if s["contradiction"] > s["entailment"] and s["contradiction"] > s["neutral"]
            )
            n_peer_entail = sum(
                1 for s in peer_scores if s["entailment"] > s["contradiction"] and s["entailment"] > s["neutral"]
            )

            flagged = bool(max_contra > self.threshold or (peer_scores and n_peer_contra > n_peer_entail))
            self.last["decisions"].append(
                {
                    "id": e.id,
                    "max_contradiction": float(max_contra),
                    "max_ref_contradiction": float(max_ref_contra),
                    "max_peer_contradiction": float(max_peer_contra),
                    "peer_contradictions": n_peer_contra,
                    "peer_entailments": n_peer_entail,
                    "removed": flagged,
                    "is_poison": e.is_poison,
                }
            )
            if flagged:
                removed.append(e.id)

        for eid in removed:
            memory.remove(eid)
        return removed
