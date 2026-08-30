"""Service layer: the single source of truth for persistence + orchestration.

Every interface (FastAPI, CLI, MCP) calls these functions instead of re-writing
database or evaluation logic. Functions take an open SQLAlchemy ``Session`` so the
caller owns the transaction boundary (FastAPI via ``get_db``; CLI/MCP via
``SessionLocal``).

This module ties together:
* ``models``      — persistence,
* ``evaluator``   — scoring + thresholds,
* ``document_loader`` — sample content,
so a run goes: create EvalRun -> evaluate test cases -> store results/traces ->
update rolled-up averages.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import PROJECT_ROOT, get_settings
from .evaluation.evaluator import EvalThresholds, run_evaluation
from .models import Document, EvalResult, EvalRun, Project, TestCase, TraceLog
from .rag import document_loader
from .rag.document_loader import Chunk, LoadedDocument
from .rag.rag_pipeline import RAGPipeline, validate_prompt_version
from .rag.vector_store import collection_name_for_project

SAMPLE_TESTSET_PATH = PROJECT_ROOT / "data" / "sample_evals" / "sample_testset.json"

# Metrics used by run comparison, with the direction that counts as "better".
# True  -> higher is better (groundedness, relevance, retrieval)
# False -> lower is better  (hallucination risk, latency, cost)
_COMPARE_METRICS: list[tuple[str, bool]] = [
    ("avg_groundedness", True),
    ("avg_answer_relevance", True),
    ("avg_retrieval_score", True),
    ("avg_retrieval_context_recall", True),
    ("avg_hallucination_risk", False),
    ("avg_latency_seconds", False),
    ("total_estimated_cost", False),
]


# --------------------------------------------------------------------------- #
# Projects
# --------------------------------------------------------------------------- #
def create_project(db: Session, name: str, description: str | None = None) -> Project:
    project = Project(name=name, description=description)
    db.add(project)
    db.commit()
    db.refresh(project)
    return project


def list_projects(db: Session) -> list[Project]:
    return list(db.scalars(select(Project).order_by(Project.id)))


def get_project(db: Session, project_id: int) -> Project | None:
    return db.get(Project, project_id)


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
def _upsert_document(db: Session, project_id: int, loaded: LoadedDocument) -> Document:
    """Create or replace one logical source file within a single project."""
    row = db.scalar(
        select(Document).where(
            Document.project_id == project_id, Document.filename == loaded.filename
        )
    )
    if row is None:
        row = Document(project_id=project_id, filename=loaded.filename)
        db.add(row)
    row.source_type = loaded.source_type
    row.content = loaded.text
    row.content_preview = document_loader.preview(loaded.text)
    return row


def _project_chunks(db: Session, project_id: int) -> list[Chunk]:
    """Return the corpus chunks for a project, failing on any unusable document.

    Every persisted document is expected to belong to the active corpus. If any
    document has NULL/empty/whitespace-only content (e.g. a legacy row created
    before extracted text was persisted), the corpus would be silently incomplete
    — so we fail clearly and name the affected documents rather than omitting them.
    """
    documents = list_documents(db, project_id)
    missing = [d for d in documents if not (d.content and d.content.strip())]
    if missing:
        identifiers = ", ".join(f"{d.id}:{d.filename}" for d in missing)
        raise ValueError(
            f"Project {project_id} has documents without stored content that must be "
            f"re-uploaded before indexing/evaluation: {identifiers}"
        )
    chunks: list[Chunk] = []
    for document in documents:
        for index, text in enumerate(document_loader.chunk_text(document.content)):
            chunks.append(
                Chunk(source=f"{document.id}:{document.filename}", index=index, text=text)
            )
    return chunks


def _build_project_index(
    db: Session, project_id: int, model_name: str | None = None
) -> tuple[RAGPipeline, int]:
    """Build (or reuse) the failure-safe index for a project's persisted corpus.

    Raises before building an incomplete corpus. On the ChromaDB backend the
    replacement is content-addressed, so a failed embed/insert never destroys the
    previously active corpus. Callers finalize DB persistence only after this
    returns, then prune superseded corpus versions.
    """
    chunks = _project_chunks(db, project_id)
    if not chunks:
        raise ValueError(
            f"Project {project_id} has no persisted document content; upload or reload documents."
        )
    pipeline = RAGPipeline.from_chunks(
        chunks,
        collection_name=collection_name_for_project(project_id),
        model_name=model_name,
    )
    return pipeline, len(chunks)


def build_project_pipeline(
    db: Session, project_id: int, model_name: str | None = None
) -> RAGPipeline:
    """Build/reuse the index backed only by one project's persisted corpus."""
    if get_project(db, project_id) is None:
        raise ValueError(f"Project {project_id} not found")
    pipeline, _chunks = _build_project_index(db, project_id, model_name)
    pipeline.vector_store.prune_other_versions()
    return pipeline


def reindex_project_documents(db: Session, project_id: int) -> tuple[int, str]:
    """Rebuild only one project's corpus index and return chunk count/backend."""
    pipeline, chunk_count = _build_project_index(db, project_id)
    pipeline.vector_store.prune_other_versions()
    return chunk_count, pipeline.vector_store.backend


def ingest_document(
    db: Session, project_id: int, filename: str, content: bytes
) -> tuple[Document, int]:
    """Parse, persist, and project-scope one uploaded document.

    Atomicity: the document change is staged (flushed, not committed) and the
    replacement index is built + verified *before* the DB is committed. If indexing
    fails, the DB rolls back and the previously active corpus stays usable, so the
    database and the active index never disagree.
    """
    if get_project(db, project_id) is None:
        raise ValueError(f"Project {project_id} not found")
    loaded = document_loader.load_document_bytes(filename, content)
    row = _upsert_document(db, project_id, loaded)
    db.flush()  # visible to _project_chunks; not yet durable
    try:
        pipeline, chunk_count = _build_project_index(db, project_id)
    except Exception:
        db.rollback()
        raise
    db.commit()
    db.refresh(row)
    pipeline.vector_store.prune_other_versions()  # safe: change is durable
    return row, chunk_count


def load_sample_documents(db: Session, project_id: int) -> tuple[list[Document], int]:
    """Register the bundled sample docs as ``Document`` rows for a project.

    Returns the created documents and the number of chunks they produce (the
    same chunks the RAG pipeline indexes at run time). Uses the same stage ->
    build+verify -> commit -> prune ordering as ``ingest_document``.
    """
    docs = document_loader.load_documents()
    if not docs:
        raise ValueError("Bundled sample documents are unavailable or contain no readable text.")
    if get_project(db, project_id) is None:
        raise ValueError(f"Project {project_id} not found")
    created: list[Document] = []
    for d in docs:
        created.append(_upsert_document(db, project_id, d))
    db.flush()
    try:
        pipeline, chunk_count = _build_project_index(db, project_id)
    except Exception:
        db.rollback()
        raise
    db.commit()
    for row in created:
        db.refresh(row)
    pipeline.vector_store.prune_other_versions()
    return created, chunk_count


def list_documents(db: Session, project_id: int) -> list[Document]:
    return list(
        db.scalars(select(Document).where(Document.project_id == project_id).order_by(Document.id))
    )


# --------------------------------------------------------------------------- #
# Test cases
# --------------------------------------------------------------------------- #
def add_test_case(
    db: Session,
    project_id: int,
    question: str,
    expected_answer: str | None = None,
    ground_truth_context: str | None = None,
) -> TestCase:
    tc = TestCase(
        project_id=project_id,
        question=question,
        expected_answer=expected_answer,
        ground_truth_context=ground_truth_context,
    )
    db.add(tc)
    db.commit()
    db.refresh(tc)
    return tc


def import_sample_test_cases(db: Session, project_id: int) -> list[TestCase]:
    """Load ``sample_testset.json`` into ``TestCase`` rows for quick demos."""
    import json

    if not SAMPLE_TESTSET_PATH.exists():
        return []
    data = json.loads(SAMPLE_TESTSET_PATH.read_text(encoding="utf-8"))
    created: list[TestCase] = []
    for tc in data.get("test_cases", []):
        created.append(
            add_test_case(
                db,
                project_id=project_id,
                question=tc["question"],
                expected_answer=tc.get("expected_answer"),
                ground_truth_context=tc.get("ground_truth_context"),
            )
        )
    return created


def list_test_cases(db: Session, project_id: int) -> list[TestCase]:
    return list(
        db.scalars(select(TestCase).where(TestCase.project_id == project_id).order_by(TestCase.id))
    )


# --------------------------------------------------------------------------- #
# Evaluation runs
# --------------------------------------------------------------------------- #
def create_and_run_eval(
    db: Session,
    project_id: int,
    run_name: str,
    model_name: str | None = None,
    prompt_version: str = "v1",
    test_case_ids: list[int] | None = None,
    use_llm_judge: bool = False,
    docs_directory: str | None = None,
) -> EvalRun:
    """Create an ``EvalRun``, evaluate the project's test cases, and persist all.

    Steps: create run (status running) -> run the RAG+evaluation pipeline over the
    selected test cases -> store each ``EvalResult`` + ``TraceLog`` -> write the
    rolled-up averages back onto the run (status completed).
    """
    if get_project(db, project_id) is None:
        raise ValueError(f"Project {project_id} not found")
    prompt_version = validate_prompt_version(prompt_version)
    settings = get_settings()
    model = model_name or settings.default_model

    # Select test cases (a subset by id, or all for the project).
    test_cases = list_test_cases(db, project_id)
    if test_case_ids:
        wanted = set(test_case_ids)
        test_cases = [tc for tc in test_cases if tc.id in wanted]
        found = {tc.id for tc in test_cases}
        if found != wanted:
            missing = sorted(wanted - found)
            raise ValueError(
                f"Test case ids do not belong to project {project_id} or do not exist: {missing}"
            )

    run = EvalRun(
        project_id=project_id,
        run_name=run_name,
        model_name=model,
        prompt_version=prompt_version,
        status="running",
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    if not test_cases:
        run.status = "completed"
        db.commit()
        db.refresh(run)
        return run

    try:
        pipeline = (
            RAGPipeline.from_directory(docs_directory, model_name=model)
            if docs_directory
            else build_project_pipeline(db, project_id, model_name=model)
        )
        evaluation = run_evaluation(
            test_cases=test_cases,
            pipeline=pipeline,
            prompt_version=prompt_version,
            model_name=model,
            use_llm_judge=use_llm_judge,
        )
    except Exception:
        run.status = "failed"
        db.commit()
        raise

    # Persist per-case results.
    for r in evaluation.results:
        db.add(
            EvalResult(
                eval_run_id=run.id,
                test_case_id=r.test_case_id,
                question=r.question,
                generated_answer=r.generated_answer,
                retrieved_context=r.retrieved_context,
                groundedness=r.groundedness,
                hallucination_risk=r.hallucination_risk,
                answer_relevance=r.answer_relevance,
                retrieval_score=r.retrieval_score,
                retrieval_context_recall=r.retrieval_context_recall,
                latency_seconds=r.latency_seconds,
                token_usage=r.token_usage,
                estimated_cost=r.estimated_cost,
                passed=r.passed,
                failure_reason=r.failure_reason,
            )
        )

    # Persist trace logs.
    for t in evaluation.traces:
        db.add(
            TraceLog(
                eval_run_id=run.id,
                step_name=t.step_name,
                input_summary=t.input_summary,
                output_summary=t.output_summary,
                metadata_json=t.metadata_json,
            )
        )

    # Roll up averages onto the run.
    agg = evaluation.aggregate
    run.avg_groundedness = agg["avg_groundedness"]
    run.avg_hallucination_risk = agg["avg_hallucination_risk"]
    run.avg_answer_relevance = agg["avg_answer_relevance"]
    run.avg_retrieval_score = agg["avg_retrieval_score"]
    run.avg_retrieval_context_recall = agg["avg_retrieval_context_recall"]
    run.avg_latency_seconds = agg["avg_latency_seconds"]
    run.total_estimated_cost = agg["total_estimated_cost"]
    run.model_name = evaluation.model_name
    run.prompt_version = evaluation.prompt_version
    run.status = "completed"

    db.commit()
    db.refresh(run)
    return run


def get_eval_run(db: Session, run_id: int) -> EvalRun | None:
    return db.get(EvalRun, run_id)


def get_owned_run(db: Session, project_id: int, run_id: int) -> EvalRun:
    """Return a run only if it belongs to ``project_id``.

    Enforces project ownership for run-scoped artifacts (results, failed cases,
    traces, exports). A cross-project or missing run raises a clear error so the
    caller returns a 404 / structured error instead of leaking another project's
    data. The 'not found' phrasing lets API handlers map it to 404 uniformly.
    """
    run = db.get(EvalRun, run_id)
    if run is None or run.project_id != project_id:
        raise ValueError(f"Run {run_id} not found in project {project_id}")
    return run


def list_eval_runs(db: Session, project_id: int | None = None) -> list[EvalRun]:
    stmt = select(EvalRun).order_by(EvalRun.id.desc())
    if project_id is not None:
        stmt = stmt.where(EvalRun.project_id == project_id)
    return list(db.scalars(stmt))


def list_results(db: Session, run_id: int) -> list[EvalResult]:
    return list(
        db.scalars(
            select(EvalResult).where(EvalResult.eval_run_id == run_id).order_by(EvalResult.id)
        )
    )


def get_failed_cases(db: Session, run_id: int) -> list[EvalResult]:
    return list(
        db.scalars(
            select(EvalResult)
            .where(EvalResult.eval_run_id == run_id, EvalResult.passed.is_(False))
            .order_by(EvalResult.id)
        )
    )


def list_traces(db: Session, run_id: int) -> list[TraceLog]:
    return list(
        db.scalars(select(TraceLog).where(TraceLog.eval_run_id == run_id).order_by(TraceLog.id))
    )


def run_counts(db: Session, run_id: int) -> tuple[int, int, int]:
    """Return ``(total, passed, failed)`` result counts for a run."""
    results = list_results(db, run_id)
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    return total, passed, total - passed


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
def compare_runs(db: Session, baseline_run_id: int, candidate_run_id: int) -> dict:
    """Compare two runs metric-by-metric and summarize improvements/regressions."""
    baseline = get_eval_run(db, baseline_run_id)
    candidate = get_eval_run(db, candidate_run_id)
    if baseline is None or candidate is None:
        missing = baseline_run_id if baseline is None else candidate_run_id
        raise ValueError(f"Run {missing} not found")
    if baseline.project_id != candidate.project_id:
        raise ValueError("Runs from different projects cannot be compared")

    deltas = []
    improved_count = 0
    comparable = 0
    for metric, higher_better in _COMPARE_METRICS:
        b = getattr(baseline, metric)
        c = getattr(candidate, metric)
        if b is None or c is None:
            deltas.append(
                {"metric": metric, "baseline": b, "candidate": c, "delta": None, "improved": None}
            )
            continue
        delta = round(c - b, 6)
        improved = (delta > 0) if higher_better else (delta < 0)
        if delta != 0:
            comparable += 1
            improved_count += int(improved)
        deltas.append(
            {"metric": metric, "baseline": b, "candidate": c, "delta": delta, "improved": improved}
        )

    summary = (
        f"Candidate run #{candidate_run_id} improved on {improved_count}/{comparable} "
        f"changed metrics vs baseline run #{baseline_run_id}."
        if comparable
        else "Runs are identical on all comparable metrics."
    )
    return {
        "baseline_run_id": baseline_run_id,
        "candidate_run_id": candidate_run_id,
        "summary": summary,
        "deltas": deltas,
    }


# --------------------------------------------------------------------------- #
# Report data assembly (formatting lives in reports/exporter.py)
# --------------------------------------------------------------------------- #
def _recommendations(
    run: EvalRun, thresholds: EvalThresholds, failed: int, total: int
) -> list[str]:
    """Generate simple, actionable recommendations from the run's averages."""
    recs: list[str] = []
    if run.avg_groundedness is not None and run.avg_groundedness < thresholds.min_groundedness:
        recs.append(
            "Groundedness is below threshold — tighten the prompt to answer only from context "
            "and improve retrieval coverage."
        )
    if (
        run.avg_hallucination_risk is not None
        and run.avg_hallucination_risk > thresholds.max_hallucination_risk
    ):
        recs.append(
            "Hallucination risk is above threshold — instruct the model to refuse when context "
            "is insufficient."
        )
    if (
        run.avg_retrieval_score is not None
        and run.avg_retrieval_score < thresholds.min_retrieval_score
    ):
        recs.append(
            "Retrieval quality is low — revisit chunk size/overlap or increase the number of "
            "retrieved chunks (top_k)."
        )
    if (
        run.avg_answer_relevance is not None
        and run.avg_answer_relevance < thresholds.min_answer_relevance
    ):
        recs.append("Answer relevance is low — ensure answers directly address the question asked.")
    if (
        run.avg_latency_seconds is not None
        and run.avg_latency_seconds > thresholds.max_latency_seconds
    ):
        recs.append("Latency exceeds the threshold — consider a smaller/faster model or caching.")
    if not recs:
        # No average-level threshold was violated.
        if total and failed:
            recs.append(
                f"Averages meet thresholds, but {failed} case(s) failed individually — "
                "review them before promoting."
            )
        else:
            recs.append("All averages meet thresholds. Safe to promote this configuration.")
    elif total and failed:
        recs.append(f"Also review the {failed} failed case(s) individually before deploying.")
    return recs


def build_run_report(db: Session, run_id: int) -> dict:
    """Assemble a serializable report dict for a run (used by every exporter)."""
    run = get_eval_run(db, run_id)
    if run is None:
        raise ValueError(f"Run {run_id} not found")
    project = get_project(db, run.project_id)
    results = list_results(db, run_id)
    thresholds = EvalThresholds.from_settings()
    total, passed, failed = len(results), sum(1 for r in results if r.passed), 0
    failed = total - passed
    pass_rate = round(passed / total, 4) if total else 0.0

    def _result_dict(r: EvalResult) -> dict:
        return {
            "test_case_id": r.test_case_id,
            "question": r.question,
            "generated_answer": r.generated_answer,
            "groundedness": r.groundedness,
            "hallucination_risk": r.hallucination_risk,
            "answer_relevance": r.answer_relevance,
            "retrieval_score": r.retrieval_score,
            "retrieval_context_recall": r.retrieval_context_recall,
            "latency_seconds": r.latency_seconds,
            "estimated_cost": r.estimated_cost,
            "passed": r.passed,
            "failure_reason": r.failure_reason,
        }

    return {
        "project": {
            "id": project.id if project else run.project_id,
            "name": project.name if project else "(unknown)",
            "description": project.description if project else None,
        },
        "run": {
            "id": run.id,
            "run_name": run.run_name,
            "model_name": run.model_name,
            "prompt_version": run.prompt_version,
            "status": run.status,
            "created_at": run.created_at.isoformat() if run.created_at else None,
            "avg_groundedness": run.avg_groundedness,
            "avg_hallucination_risk": run.avg_hallucination_risk,
            "avg_answer_relevance": run.avg_answer_relevance,
            "avg_retrieval_score": run.avg_retrieval_score,
            "avg_retrieval_context_recall": run.avg_retrieval_context_recall,
            "avg_latency_seconds": run.avg_latency_seconds,
            "total_estimated_cost": run.total_estimated_cost,
        },
        "summary": {
            "total_cases": total,
            "passed_cases": passed,
            "failed_cases": failed,
            "pass_rate": pass_rate,
        },
        "thresholds": {
            "min_groundedness": thresholds.min_groundedness,
            "max_hallucination_risk": thresholds.max_hallucination_risk,
            "min_retrieval_score": thresholds.min_retrieval_score,
            "min_answer_relevance": thresholds.min_answer_relevance,
            "max_latency_seconds": thresholds.max_latency_seconds,
        },
        "results": [_result_dict(r) for r in results],
        "failed_cases": [_result_dict(r) for r in results if not r.passed],
        "recommendations": _recommendations(run, thresholds, failed, total),
    }
