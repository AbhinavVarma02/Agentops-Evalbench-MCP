"""Project ownership of run artifacts, the CI quality gate, and empty-run safety."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agentops_evalbench import services
from agentops_evalbench.api.main import app
from agentops_evalbench.cli.main import app as cli_app
from agentops_evalbench.database import SessionLocal
from agentops_evalbench.mcp_server import server as mcp_server

runner = CliRunner()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _seed_project_with_run(client, name: str) -> tuple[int, int]:
    """Create a project with the bundled corpus + test set and one offline run."""
    project_id = client.post("/projects", json={"name": name}).json()["id"]
    client.post(f"/projects/{project_id}/documents/load-sample")
    client.post(f"/projects/{project_id}/test-cases/import-sample")
    run = client.post(f"/projects/{project_id}/eval-runs", json={"run_name": "seed"}).json()
    return project_id, run["id"]


# --------------------------------------------------------------------------- #
# Finding 3 — project ownership of run artifacts (API + MCP)
# --------------------------------------------------------------------------- #
def test_cross_project_run_artifacts_are_blocked(client):
    project_a, run_id = _seed_project_with_run(client, "Owner A")
    project_b = client.post("/projects", json={"name": "Owner B"}).json()["id"]

    # The owning project can read every run artifact.
    for suffix in ("", "/results", "/failed-cases", "/traces", "/export"):
        assert client.get(f"/projects/{project_a}/eval-runs/{run_id}{suffix}").status_code == 200

    # A different project cannot read any of them (clear 404, no data leak).
    for suffix in ("", "/results", "/failed-cases", "/traces", "/export"):
        assert (
            client.get(f"/projects/{project_b}/eval-runs/{run_id}{suffix}").status_code == 404
        ), suffix


def test_mcp_tools_enforce_project_ownership(client):
    project_a, run_id = _seed_project_with_run(client, "MCP Owner A")
    project_b = client.post("/projects", json={"name": "MCP Owner B"}).json()["id"]

    # Correct owner: real results / report.
    owned = mcp_server.get_failed_cases(project_id=project_a, run_id=run_id)
    assert isinstance(owned, list)
    assert not (owned and "error" in owned[0])
    report = mcp_server.export_report(project_id=project_a, run_id=run_id)
    assert report.get("run_id") == run_id and "content" in report

    # Wrong owner: structured error, never another project's data.
    denied = mcp_server.get_failed_cases(project_id=project_b, run_id=run_id)
    assert denied and "error" in denied[0]
    denied_export = mcp_server.export_report(project_id=project_b, run_id=run_id)
    assert "error" in denied_export and "content" not in denied_export


# --------------------------------------------------------------------------- #
# Finding 7 — empty-run aggregates + None-safe rendering
# --------------------------------------------------------------------------- #
def test_empty_run_has_null_aggregates_and_none_safe_cost(client):
    project_id = client.post("/projects", json={"name": "Empty run"}).json()["id"]
    run = client.post(f"/projects/{project_id}/eval-runs", json={"run_name": "empty"}).json()
    assert run["status"] == "completed"
    # Semantically-absent values stay null (not coerced to 0).
    assert run["total_estimated_cost"] is None
    assert run["avg_groundedness"] is None

    detail = client.get(f"/projects/{project_id}/eval-runs/{run['id']}").json()
    assert detail["total_cases"] == 0

    from agentops_evalbench.dashboard.streamlit_app import _fmt_cost

    assert _fmt_cost(None) == "n/a"  # would previously raise on f"{None:.5f}"
    assert _fmt_cost(0.0) == "$0.00000"


# --------------------------------------------------------------------------- #
# Finding 6 — defensible CI quality gate
# --------------------------------------------------------------------------- #
def test_gate_passes_when_quality_meets_standards(client):
    project_id, _run_id = _seed_project_with_run(client, "Gate pass")
    result = runner.invoke(
        cli_app,
        ["gate", "--project-id", str(project_id), "--min-score", "0.80", "--min-pass-rate", "0.50"],
    )
    assert result.exit_code == 0, result.stdout
    assert "PASSED" in result.stdout


def test_gate_fails_below_pass_rate_floor(client):
    project_id, _run_id = _seed_project_with_run(client, "Gate pass-rate")
    result = runner.invoke(
        cli_app,
        ["gate", "--project-id", str(project_id), "--min-score", "0.80", "--min-pass-rate", "0.90"],
    )
    assert result.exit_code == 1
    assert "FAILED" in result.stdout


def test_gate_fails_when_answer_relevance_average_regresses(client):
    """Answer relevance participates: lowering only it flips a passing gate to fail."""
    project_id, run_id = _seed_project_with_run(client, "Gate relevance regress")
    with SessionLocal() as session:
        run = services.get_eval_run(session, run_id)
        run.avg_answer_relevance = 0.50  # below the default 0.70 threshold
        session.commit()
    result = runner.invoke(
        cli_app,
        ["gate", "--run-id", str(run_id), "--min-score", "0.80", "--min-pass-rate", "0.50"],
    )
    assert result.exit_code == 1
    assert "FAILED" in result.stdout
    assert "relevance" in result.stdout.lower()
