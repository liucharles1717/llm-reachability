import csv
from pathlib import Path


def read_manifest(name: str) -> list[dict[str, str]]:
    with Path(name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_smoke_manifest_covers_four_models() -> None:
    rows = read_manifest("cluster/manifests/smoke.tsv")
    assert len(rows) == 4
    assert len({row["model"] for row in rows}) == 4
    assert all(row["eval_dataset"] == "beavertails" for row in rows)


def test_full_manifest_has_unique_output_jobs() -> None:
    rows = read_manifest("cluster/manifests/full.tsv")
    assert len(rows) == 42
    destinations = {(row["output_root"], row["job_name"]) for row in rows}
    assert len(destinations) == len(rows)
    assert {row["seed"] for row in rows} == {"42", "43", "44"}


def test_relative_manifest_uses_relative_units_for_all_models() -> None:
    rows = read_manifest("cluster/manifests/relative.tsv")
    assert len(rows) == 24
    assert {row["coefficient_units"] for row in rows} == {"relative"}
    assert len({row["model"] for row in rows}) == 4
    destinations = {(row["output_root"], row["job_name"]) for row in rows}
    assert len(destinations) == len(rows)


def test_manifests_use_unix_line_endings() -> None:
    # A trailing carriage return leaks into the last TSV field in the sbatch
    # script (it once produced output directories named "model\r").
    for name in ("smoke", "full", "relative"):
        assert b"\r" not in Path(f"cluster/manifests/{name}.tsv").read_bytes()
