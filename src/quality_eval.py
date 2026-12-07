"""Quality evaluation and regression testing for candidate knowledge-base versions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.config import AppConfig
from src.langchain_helper import GroundedQAChain
from src.vector_store import DeterministicHashEmbedder, LocalVectorIndex

WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return {t for t in WORD_RE.findall(text.lower()) if len(t) > 2}


def _token_overlap_recall(reference: str, candidate: str) -> float:
    ref_tokens = _tokenize(reference)
    if not ref_tokens:
        return 1.0 if not candidate.strip() else 0.0
    cand_tokens = _tokenize(candidate)
    if not cand_tokens:
        return 0.0
    return len(ref_tokens & cand_tokens) / len(ref_tokens)


def _grounding_score(answer: str, source_texts: List[str]) -> float:
    if not answer.strip() or answer.strip().lower() == "i don't know.":
        return 1.0 if not source_texts else 0.5
    ans_tokens = _tokenize(answer)
    if not ans_tokens:
        return 1.0
    ctx_tokens: set[str] = set()
    for src in source_texts:
        ctx_tokens |= _tokenize(src)
    if not ctx_tokens:
        return 0.0
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)


@dataclass
class EvalMetrics:
    """Computed evaluation metrics for a single KB index."""

    total_cases: int
    retrieval_accuracy: float
    answer_accuracy: float
    grounding_score: float
    missing_or_irrelevant_rate: float
    case_details: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "retrieval_accuracy": round(self.retrieval_accuracy, 4),
            "answer_accuracy": round(self.answer_accuracy, 4),
            "grounding_score": round(self.grounding_score, 4),
            "missing_or_irrelevant_rate": round(self.missing_or_irrelevant_rate, 4),
            "case_details": self.case_details,
        }


@dataclass
class QualityGateResult:
    """Outcome of quality & regression checks before KB activation."""

    passed: bool
    status: str  # passed | failed_threshold | failed_regression | missing_eval_data
    reasons: List[str] = field(default_factory=list)
    candidate_metrics: Optional[EvalMetrics] = None
    baseline_metrics: Optional[EvalMetrics] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "status": self.status,
            "reasons": self.reasons,
            "candidate_metrics": self.candidate_metrics.to_dict() if self.candidate_metrics else None,
            "baseline_metrics": self.baseline_metrics.to_dict() if self.baseline_metrics else None,
        }


class QualityEvaluator:
    """Evaluates retrieval accuracy, answer accuracy, grounding, and regression."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def load_eval_cases(self, eval_path: Optional[Path] = None) -> List[Dict[str, Any]]:
        path = eval_path or self.config.eval_dataset_path
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict) and item.get("question")]

    def evaluate_index(
        self,
        index: LocalVectorIndex,
        eval_cases: List[Dict[str, Any]],
        llm_callable: Optional[Callable[[str], str]] = None,
    ) -> EvalMetrics:
        chain = GroundedQAChain(
            index=index,
            config=self.config,
            score_threshold=0.20,
            llm_callable=llm_callable,
        )

        retrieval_hits = 0
        answer_scores: List[float] = []
        grounding_scores: List[float] = []
        missing_or_irrelevant = 0
        details: List[Dict[str, Any]] = []

        for case in eval_cases:
            question = str(case["question"])
            expected_answer = str(case.get("expected_answer", ""))
            expected_keywords = [str(k).lower() for k in case.get("expected_keywords", [])]

            result = chain({"query": question})
            sources = result.get("source_documents", [])
            source_texts = [d.page_content for d in sources]
            combined_src = "\n".join(source_texts).lower()

            if not sources:
                retrieval_ok = False
                missing_or_irrelevant += 1
            elif expected_keywords:
                retrieval_ok = any(kw in combined_src for kw in expected_keywords)
                if not retrieval_ok:
                    missing_or_irrelevant += 1
            else:
                retrieval_ok = _token_overlap_recall(expected_answer, combined_src) >= 0.35
                if not retrieval_ok:
                    missing_or_irrelevant += 1

            if retrieval_ok:
                retrieval_hits += 1

            ans_acc = _token_overlap_recall(expected_answer, result["result"])
            grd = _grounding_score(result["result"], source_texts)
            answer_scores.append(ans_acc)
            grounding_scores.append(grd)

            details.append(
                {
                    "question": question,
                    "retrieval_ok": retrieval_ok,
                    "answer_accuracy": round(ans_acc, 4),
                    "grounding_score": round(grd, 4),
                    "confidence": result.get("confidence", 0.0),
                }
            )

        total = len(eval_cases)
        return EvalMetrics(
            total_cases=total,
            retrieval_accuracy=retrieval_hits / total,
            answer_accuracy=sum(answer_scores) / total,
            grounding_score=sum(grounding_scores) / total,
            missing_or_irrelevant_rate=missing_or_irrelevant / total,
            case_details=details,
        )

    def evaluate_candidate(
        self,
        candidate_index_dir: Path,
        active_index_dir: Optional[Path] = None,
        eval_cases: Optional[List[Dict[str, Any]]] = None,
        llm_callable: Optional[Callable[[str], str]] = None,
    ) -> QualityGateResult:
        cases = eval_cases if eval_cases is not None else self.load_eval_cases()
        if not cases:
            return QualityGateResult(
                passed=False,
                status="missing_eval_data",
                reasons=[
                    "Evaluation dataset is missing or empty; refusing to fabricate quality scores."
                ],
            )

        embedder = DeterministicHashEmbedder()
        cand_index = LocalVectorIndex.load_local(candidate_index_dir, embedder=embedder)
        cand_metrics = self.evaluate_index(cand_index, cases, llm_callable=llm_callable)

        reasons: List[str] = []
        if cand_metrics.retrieval_accuracy < self.config.min_retrieval_accuracy:
            reasons.append(
                f"Retrieval accuracy {cand_metrics.retrieval_accuracy:.2f} below threshold {self.config.min_retrieval_accuracy:.2f}"
            )
        if cand_metrics.answer_accuracy < self.config.min_answer_accuracy:
            reasons.append(
                f"Answer accuracy {cand_metrics.answer_accuracy:.2f} below threshold {self.config.min_answer_accuracy:.2f}"
            )
        if cand_metrics.grounding_score < self.config.min_grounding_score:
            reasons.append(
                f"Grounding score {cand_metrics.grounding_score:.2f} below threshold {self.config.min_grounding_score:.2f}"
            )

        baseline_metrics: Optional[EvalMetrics] = None
        if active_index_dir and active_index_dir.exists():
            try:
                active_index = LocalVectorIndex.load_local(active_index_dir, embedder=embedder)
                baseline_metrics = self.evaluate_index(active_index, cases, llm_callable=llm_callable)
                acc_drop = baseline_metrics.answer_accuracy - cand_metrics.answer_accuracy
                ret_drop = baseline_metrics.retrieval_accuracy - cand_metrics.retrieval_accuracy
                grd_drop = baseline_metrics.grounding_score - cand_metrics.grounding_score

                if acc_drop > self.config.max_accuracy_regression:
                    reasons.append(
                        f"Answer accuracy regressed by {acc_drop:.2f} (max {self.config.max_accuracy_regression:.2f})"
                    )
                if ret_drop > self.config.max_accuracy_regression:
                    reasons.append(
                        f"Retrieval accuracy regressed by {ret_drop:.2f} (max {self.config.max_accuracy_regression:.2f})"
                    )
                if grd_drop > self.config.max_grounding_regression:
                    reasons.append(
                        f"Grounding score regressed by {grd_drop:.2f} (max {self.config.max_grounding_regression:.2f})"
                    )
            except Exception as exc:
                reasons.append(f"Baseline evaluation failed: {exc}")

        if reasons:
            status = (
                "failed_regression"
                if any("regressed" in r for r in reasons)
                else "failed_threshold"
            )
            return QualityGateResult(
                passed=False,
                status=status,
                reasons=reasons,
                candidate_metrics=cand_metrics,
                baseline_metrics=baseline_metrics,
            )

        return QualityGateResult(
            passed=True,
            status="passed",
            reasons=[],
            candidate_metrics=cand_metrics,
            baseline_metrics=baseline_metrics,
        )
