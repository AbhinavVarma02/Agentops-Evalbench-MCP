"""End-to-end tests for persisted documents and project corpus isolation."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agentops_evalbench import services
from agentops_evalbench.api.main import app
from agentops_evalbench.database import SessionLocal
from agentops_evalbench.models import Document
from agentops_evalbench.rag.document_loader import load_document_bytes
from agentops_evalbench.rag.vector_store import collection_name_for_project


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _minimal_pdf(text: str) -> bytes:
    """Build a tiny valid one-page PDF with extractable Helvetica text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(output)


def _create_project(client, name: str) -> int:
    response = client.post("/projects", json={"name": name})
    assert response.status_code == 201
    return response.json()["id"]


def _add_case(client, project_id: int, question: str, ground_truth: str) -> None:
    response = client.post(
        f"/projects/{project_id}/test-cases",
        json={"question": question, "ground_truth_context": ground_truth},
    )
    assert response.status_code == 201


def test_txt_markdown_pdf_ingestion_and_validation(client):
    project_id = _create_project(client, "Upload formats")
    uploads = [
        ("notes.txt", b"plain text sentinel"),
        ("guide.md", b"# Guide\n\nmarkdown sentinel"),
        ("manual.pdf", _minimal_pdf("pdf sentinel")),
    ]
    for filename, content in uploads:
        response = client.post(
            f"/projects/{project_id}/documents",
            files={"file": (filename, content)},
        )
        assert response.status_code == 201, response.text
        assert response.json()["chunks_indexed"] >= 1

    documents = client.get(f"/projects/{project_id}/documents").json()
    assert {doc["source_type"] for doc in documents} == {"text", "markdown", "pdf"}
    assert all("content" not in doc for doc in documents)

    unsupported = client.post(
        f"/projects/{project_id}/documents", files={"file": ("bad.exe", b"x")}
    )
    empty = client.post(f"/projects/{project_id}/documents", files={"file": ("empty.txt", b"")})
    unreadable = client.post(
        f"/projects/{project_id}/documents", files={"file": ("bad.pdf", b"not a pdf")}
    )
    assert unsupported.status_code == 422
    assert empty.status_code == 422
    assert unreadable.status_code == 422
    assert load_document_bytes("../../safe.txt", b"safe").filename == "safe.txt"


def test_project_indexes_are_stable_isolated_and_restart_rebuildable(client):
    project_a = _create_project(client, "Corpus A")
    project_b = _create_project(client, "Corpus B")
    alpha = "Project Alpha uses the albatross protocol for incident routing."
    beta = "Project Beta uses the narwhal protocol for release approval."

    assert (
        client.post(
            f"/projects/{project_a}/documents", files={"file": ("alpha.txt", alpha.encode())}
        ).status_code
        == 201
    )
    assert (
        client.post(
            f"/projects/{project_b}/documents", files={"file": ("beta.txt", beta.encode())}
        ).status_code
        == 201
    )
    _add_case(client, project_a, "Which protocol does Project Alpha use?", alpha)
    _add_case(client, project_b, "Which protocol does Project Beta use?", beta)

    run_a = client.post(f"/projects/{project_a}/eval-runs", json={"run_name": "alpha"}).json()
    run_b = client.post(f"/projects/{project_b}/eval-runs", json={"run_name": "beta"}).json()
    result_a = client.get(f"/projects/{project_a}/eval-runs/{run_a['id']}/results").json()[0]
    result_b = client.get(f"/projects/{project_b}/eval-runs/{run_b['id']}/results").json()[0]
    assert "albatross" in result_a["retrieved_context"]
    assert "narwhal" not in result_a["retrieved_context"]
    assert "narwhal" in result_b["retrieved_context"]
    assert "albatross" not in result_b["retrieved_context"]
    assert result_a["retrieval_context_recall"] == 1.0
    assert result_b["retrieval_context_recall"] == 1.0
    assert run_a["total_estimated_cost"] == 0.0
    assert run_b["total_estimated_cost"] == 0.0
    incompatible = client.post(
        "/eval-runs/compare",
        json={"baseline_run_id": run_a["id"], "candidate_run_id": run_b["id"]},
    )
    assert incompatible.status_code == 422

    assert collection_name_for_project(project_a) == collection_name_for_project(project_a)
    assert collection_name_for_project(project_a) != collection_name_for_project(project_b)

    # Reset/reindex A, then prove B's already-built store and persisted source remain usable.
    with SessionLocal() as session:
        pipeline_a = services.build_project_pipeline(session, project_a)
        pipeline_b = services.build_project_pipeline(session, project_b)
    pipeline_a.vector_store.reset()
    existing_b = "\n".join(text for text, _score in pipeline_b.retrieve("narwhal"))
    assert "narwhal" in existing_b

    assert client.post(f"/projects/{project_a}/documents/reindex").status_code == 200
    with SessionLocal() as restarted_session:
        pipeline_b = services.build_project_pipeline(restarted_session, project_b)
        retrieved = "\n".join(text for text, _score in pipeline_b.retrieve("narwhal"))
    assert "narwhal" in retrieved
    assert "albatross" not in retrieved


def test_mixed_legacy_and_current_documents_fail_clearly(client):
    """A NULL/blank-content legacy doc alongside valid docs must not be omitted."""
    project_id = _create_project(client, "Mixed legacy corpus")
    assert (
        client.post(
            f"/projects/{project_id}/documents",
            files={"file": ("good.txt", b"albatross protocol details")},
        ).status_code
        == 201
    )
    # Simulate legacy rows persisted before extracted text was stored.
    with SessionLocal() as session:
        session.add(Document(project_id=project_id, filename="legacy.md", content=None))
        session.add(Document(project_id=project_id, filename="blank.txt", content="   "))
        session.commit()

    with SessionLocal() as session:
        with pytest.raises(ValueError) as excinfo:
            services.reindex_project_documents(session, project_id)
    message = str(excinfo.value)
    assert "legacy.md" in message and "blank.txt" in message  # affected docs named
    assert "good.txt" not in message  # the valid doc is not falsely flagged

    # Evaluation over an incomplete corpus fails clearly (422) instead of running
    # a silently-incomplete index; no successful run is produced.
    assert (
        client.post(
            f"/projects/{project_id}/test-cases",
            json={"question": "Which protocol?", "ground_truth_context": "albatross protocol"},
        ).status_code
        == 201
    )
    response = client.post(f"/projects/{project_id}/eval-runs", json={"run_name": "legacy"})
    assert response.status_code == 422
    assert "legacy.md" in response.json()["detail"]


def test_all_legacy_documents_fail_with_identifiers(client):
    project_id = _create_project(client, "All legacy corpus")
    with SessionLocal() as session:
        session.add(Document(project_id=project_id, filename="old1.md", content=None))
        session.add(Document(project_id=project_id, filename="old2.md", content=""))
        session.commit()
    with SessionLocal() as session:
        with pytest.raises(ValueError) as excinfo:
            services.build_project_pipeline(session, project_id)
    message = str(excinfo.value)
    assert "old1.md" in message and "old2.md" in message


def test_failed_indexing_after_document_change_rolls_back(client, monkeypatch):
    """If indexing fails during ingest, the DB reverts and the old corpus stays usable."""
    project_id = _create_project(client, "Atomic ingest")
    assert (
        client.post(
            f"/projects/{project_id}/documents",
            files={"file": ("a.txt", b"alpha original content")},
        ).status_code
        == 201
    )

    def _boom(db, project_id, model_name=None):
        raise RuntimeError("embedding backend unavailable")

    monkeypatch.setattr(services, "_build_project_index", _boom)
    with SessionLocal() as session:
        with pytest.raises(RuntimeError):
            services.ingest_document(session, project_id, "b.txt", b"beta new content")
    monkeypatch.undo()

    # The failed upload left no trace: only the original document is persisted.
    documents = client.get(f"/projects/{project_id}/documents").json()
    assert {doc["filename"] for doc in documents} == {"a.txt"}

    # The previous corpus is still fully rebuildable from persisted content.
    with SessionLocal() as session:
        chunk_count, _backend = services.reindex_project_documents(session, project_id)
    assert chunk_count >= 1
