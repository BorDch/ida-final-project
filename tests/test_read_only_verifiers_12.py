"""Ensure historical verification commands do not regenerate evidence by default."""

from pathlib import Path

import pytest

import audit_deep_validation
import verify_deep_inner
from verify_igor_comparison_11b import verify_evidence_manifest


def test_deep_audit_default_does_not_write_reports(monkeypatch, capsys) -> None:

    monkeypatch.setattr(audit_deep_validation, "verify", lambda: {"status": "passed"})

    def fail_if_called(*_args) -> None:

        raise AssertionError("Read-only audit attempted report regeneration")

    monkeypatch.setattr(audit_deep_validation, "write_reports", fail_if_called)
    audit_deep_validation.main([])
    assert '"status": "passed"' in capsys.readouterr().out


@pytest.mark.parametrize("module", [audit_deep_validation, verify_deep_inner])
def test_verifier_rejects_historical_and_portable_output(module) -> None:

    project = Path(__file__).resolve().parents[1]
    for protected in (
        project / "results/experiments/deep_validation_001/new_report",
        project / "portable_evidence/new_report",
    ):
        with pytest.raises(ValueError):
            module.validated_output_dir(protected)


@pytest.mark.parametrize("module", [audit_deep_validation, verify_deep_inner])
def test_verifier_accepts_new_external_output(module, tmp_path) -> None:

    destination = tmp_path / "new_report"
    assert module.validated_output_dir(destination) == destination.resolve()
    assert not destination.exists()


def test_imputation_review_copies_match_manifest() -> None:

    assert verify_evidence_manifest() == 8
