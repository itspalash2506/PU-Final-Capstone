"""
POST /api/v1/eval — Run DeepEval metrics against the live RAG pipeline.

Workflow:
  1. Accept EvalRequest with optional test_cases list.
     If test_cases is empty, fall back to evaluation/test_cases.SAMPLE_TEST_CASES.
  2. If use_cached_outputs=True, pre-fill actual_output from eval_output_cache table
     (skips the live RAG pipeline entirely — much faster re-evaluation).
     Otherwise, call the live RAG pipeline for any case missing an actual_output.
  3. Run harness.run_evaluation() — calls DeepEval metrics (faithfulness,
     answer relevancy, contextual precision, contextual recall).
  4. Persist per-case scores to EvaluationResult table.
  5. Cache actual_output per test case in eval_output_cache for future fast re-runs.
  6. Return EvalResponse with aggregate scores and eval_run_id.
"""

import uuid
import asyncio
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.core.security import validate_api_key, sanitize_query
from backend.db.session import get_db
from backend.db.models import EvaluationResult
from backend.db.repositories import EvalResultRepo, EvalOutputCacheRepo, LLMJudgeRepo
from backend.schemas.work_order import EvalRequest, EvalResponse, JudgeScoreResponse, JudgeStatsResponse
from backend.agents import run_agent_graph
from backend.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()


def _fill_actual_outputs(test_cases: list[dict]) -> list[dict]:
    """
    For any test case that has no actual_output, call the RAG pipeline live.
    Modifies test_cases in-place and returns the list.
    """
    for tc in test_cases:
        if tc.get("actual_output"):
            continue
        try:
            query = sanitize_query(tc["input"])
            result = run_agent_graph(query=query, top_k=5)
            tc["actual_output"] = result.get("answer", "")

            if not tc.get("retrieval_context"):
                sources = result.get("sources", [])
                tc["retrieval_context"] = [
                    f"Machine {s['machine_id']} | Issue: {s['issue_description']} | "
                    f"Notes: {s.get('technician_notes') or 'N/A'}"
                    for s in sources
                ]
        except Exception as exc:
            logger.warning(
                "Failed to get live answer for eval test case",
                extra={"case_id": tc.get("id"), "error": str(exc)},
            )
            tc["actual_output"] = tc.get("actual_output") or ""
    return test_cases


def _apply_cached_outputs(test_cases: list[dict], cache: dict[str, dict]) -> list[dict]:
    """
    Pre-fill actual_output and retrieval_context from cache.
    Cases not found in cache are left empty (will fall back to live RAG).
    """
    for tc in test_cases:
        cached = cache.get(tc.get("id", ""))
        if cached and cached.get("actual_output"):
            tc["actual_output"] = cached["actual_output"]
            if not tc.get("retrieval_context") and cached.get("retrieval_context"):
                tc["retrieval_context"] = cached["retrieval_context"]
    return test_cases


@router.post("/eval", response_model=EvalResponse, dependencies=[Depends(validate_api_key)])
async def eval_endpoint(
    request: EvalRequest,
    db: Session = Depends(get_db),
) -> EvalResponse:
    """
    Run DeepEval evaluation.

    Set use_cached_outputs=true to skip live RAG calls and score previously
    cached answers — much faster for re-evaluation.
    """
    from evaluation.harness import run_evaluation
    from evaluation.test_cases import SAMPLE_TEST_CASES

    run_id = request.run_id or str(uuid.uuid4())

    raw_cases = request.test_cases if request.test_cases else list(SAMPLE_TEST_CASES)
    raw_cases = raw_cases[:20]

    cache_repo = EvalOutputCacheRepo(db)

    if request.use_cached_outputs:
        cached = cache_repo.get_all()
        if not cached:
            raise HTTPException(
                status_code=422,
                detail="No cached outputs found. Run a full evaluation first (use_cached_outputs=false).",
            )
        filled_cases = _apply_cached_outputs(raw_cases, cached)
        # Any cases still missing outputs fall back to live RAG
        filled_cases = await asyncio.get_event_loop().run_in_executor(
            None, lambda: _fill_actual_outputs(filled_cases)
        )
        logger.info("Eval using cached outputs", extra={"run_id": run_id, "cached_count": len(cached)})
    else:
        filled_cases = await asyncio.get_event_loop().run_in_executor(
            None, lambda: _fill_actual_outputs(raw_cases)
        )

    # Run DeepEval
    try:
        eval_output = await asyncio.get_event_loop().run_in_executor(
            None, lambda: run_evaluation(filled_cases, run_id=run_id)
        )
    except Exception as exc:
        logger.error("DeepEval run failed", extra={"run_id": run_id, "error": str(exc)}, exc_info=True)
        return EvalResponse(
            eval_run_id=run_id,
            results={"error": -1.0},
            total_cases=len(filled_cases),
        )

    # Persist per-case metric scores
    result_repo = EvalResultRepo(db)
    db_results: list[EvaluationResult] = []
    for case_info in eval_output.get("per_case", []):
        case_id = case_info.get("id", "unknown")
        for metric_name, score in case_info.get("scores", {}).items():
            db_results.append(
                EvaluationResult(
                    eval_run_id=run_id,
                    test_case_id=case_id,
                    metric_name=metric_name,
                    score=float(score),
                )
            )
    if db_results:
        result_repo.bulk_insert(db_results)

    # Cache the actual outputs for future fast re-runs (only on live runs)
    if not request.use_cached_outputs:
        outputs_to_cache = [
            {
                "test_case_id": tc.get("id", f"case_{i}"),
                "actual_output": tc.get("actual_output", ""),
                "retrieval_context": __import__("json").dumps(tc.get("retrieval_context") or []),
            }
            for i, tc in enumerate(filled_cases)
            if tc.get("actual_output")
        ]
        if outputs_to_cache:
            cache_repo.upsert_many(outputs_to_cache)

    logger.info(
        "Evaluation complete",
        extra={
            "run_id": run_id,
            "total_cases": eval_output["total_cases"],
            "passed": eval_output.get("passed", 0),
            "results": eval_output["results"],
            "used_cache": request.use_cached_outputs,
        },
    )

    return EvalResponse(
        eval_run_id=run_id,
        results=eval_output["results"],
        total_cases=eval_output["total_cases"],
    )


@router.get("/eval/test-cases", dependencies=[Depends(validate_api_key)])
async def eval_test_cases_endpoint(db: Session = Depends(get_db)):
    """Return the 5 built-in test cases merged with any cached actual outputs."""
    from evaluation.test_cases import SAMPLE_TEST_CASES
    cache_repo = EvalOutputCacheRepo(db)
    cached = cache_repo.get_all()

    cases = []
    for tc in SAMPLE_TEST_CASES:
        case_id = tc["id"]
        cached_data = cached.get(case_id, {})
        cases.append({
            "id": case_id,
            "input": tc["input"],
            "expected_output": tc.get("expected_output", ""),
            "retrieval_context": tc.get("retrieval_context", []),
            "actual_output": cached_data.get("actual_output", ""),
            "cached_at": cached_data.get("updated_at"),
        })
    return {"test_cases": cases, "total": len(cases)}


@router.get("/eval/cached-outputs", dependencies=[Depends(validate_api_key)])
async def eval_cached_outputs_endpoint(db: Session = Depends(get_db)):
    """Return cached actual_output per test case from the last live eval run."""
    cache_repo = EvalOutputCacheRepo(db)
    cached = cache_repo.get_all()
    return {"cached": cached, "count": len(cached)}


@router.get("/eval/history", dependencies=[Depends(validate_api_key)])
async def eval_history_endpoint(
    limit: int = 10,
    db: Session = Depends(get_db),
):
    """Return up to N most recent evaluation runs with aggregate scores."""
    repo = EvalResultRepo(db)
    runs = repo.get_recent_runs(limit=min(limit, 50))
    return {"runs": runs}


@router.get("/eval/runs/{run_id}", dependencies=[Depends(validate_api_key)])
async def eval_run_detail_endpoint(
    run_id: str,
    db: Session = Depends(get_db),
):
    """Return aggregate and per-case scores for a specific evaluation run."""
    repo = EvalResultRepo(db)
    summary = repo.get_run_summary(run_id)
    if not summary:
        raise HTTPException(status_code=404, detail="Eval run not found")
    per_case = repo.get_per_case_scores(run_id)
    return {
        "eval_run_id": run_id,
        "aggregate_scores": summary,
        "per_case": per_case,
        "total_cases": len(per_case),
    }


# ── LLM Judge endpoints ───────────────────────────────────────────────────────

@router.get("/eval/judge/stats", response_model=JudgeStatsResponse, dependencies=[Depends(validate_api_key)])
async def judge_stats_endpoint(db: Session = Depends(get_db)):
    """Return aggregate LLM judge scores across all scored query responses."""
    stats = LLMJudgeRepo(db).get_aggregate_stats()
    if not stats:
        return JudgeStatsResponse(total_scored=0)
    return JudgeStatsResponse(**stats)


@router.get("/eval/judge/recent", dependencies=[Depends(validate_api_key)])
async def judge_recent_endpoint(
    limit: int = 20,
    db: Session = Depends(get_db),
):
    """Return the N most recent LLM judge scores with their query text."""
    rows = LLMJudgeRepo(db).get_recent(limit=min(limit, 100))
    return {"scores": rows, "total": len(rows)}


@router.get("/eval/judge/{query_log_id}", response_model=JudgeScoreResponse, dependencies=[Depends(validate_api_key)])
async def judge_score_endpoint(
    query_log_id: str,
    db: Session = Depends(get_db),
):
    """Return the LLM judge score for a specific query response."""
    row = LLMJudgeRepo(db).get_by_query_log_id(query_log_id)
    if not row:
        raise HTTPException(status_code=404, detail="No judge score found for this query")
    return JudgeScoreResponse(
        query_log_id=row.query_log_id,
        overall_score=row.overall_score,
        groundedness=row.groundedness,
        actionability=row.actionability,
        completeness=row.completeness,
        specificity=row.specificity,
        safety=row.safety,
        reasoning=row.reasoning,
        passed=row.passed,
        model_used=row.model_used,
        created_at=row.created_at.isoformat(),
    )
