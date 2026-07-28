#!/usr/bin/env python3
"""Validate and replay every analysis supported by the audit release."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


REPOSITORY = Path(__file__).resolve().parents[1]

CONTROLLER_OUTPUTS = (
    "main_effect_partial_r2.csv",
    "interaction_incremental_r2.csv",
    "controller_delta_by_city_horizon.csv",
    "controller_delta_summary.csv",
)

REQUIRED_FILES = (
    "README.md",
    "KNOWN_LIMITATIONS.md",
    "DATA_DICTIONARY.md",
    "LICENSE",
    "DATA_LICENSE.md",
    "THIRD_PARTY_NOTICES.md",
    "CITATION.cff",
    "requirements.txt",
    "release_metadata.json",
    "MANIFEST.sha256",
    "data/five_city/grid_aggregation_metrics_corrected.csv",
    "data/pathway_screen/eplus_pathway_summary.csv",
    "data/pathway_screen/eplus_late2080s_ssp_delta.csv",
    "scripts/controller_variance.py",
    "scripts/plot_grid_figures.py",
    "scripts/pathway_appendix.py",
)

TEXT_SUFFIXES = {
    "",
    ".cff",
    ".csv",
    ".gitignore",
    ".json",
    ".md",
    ".py",
    ".txt",
}

FORBIDDEN_TEXT = (
    "/" + "Users" + "/",
    "\\" + "Users" + "\\",
    "OneDrive-" + "TheUniversityOfHongKong",
    "hongshan" + "@hku.hk",
    "BEGIN " + "PRIVATE KEY",
    "github" + "_pat_",
    "gh" + "p_",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_manifest() -> None:
    manifest = REPOSITORY / "MANIFEST.sha256"
    entries = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        entries[relative] = digest

    actual_files = {
        path.relative_to(REPOSITORY).as_posix()
        for path in REPOSITORY.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and "build" not in path.parts
        and "__pycache__" not in path.parts
        and path.name != "MANIFEST.sha256"
    }
    if set(entries) != actual_files:
        missing = sorted(actual_files - set(entries))
        stale = sorted(set(entries) - actual_files)
        raise AssertionError(
            f"Manifest membership differs; missing entries={missing}, stale entries={stale}"
        )

    for relative, expected in entries.items():
        observed = sha256(REPOSITORY / relative)
        if observed != expected:
            raise AssertionError(f"Checksum mismatch: {relative}")


def validate_privacy_scan() -> None:
    findings = []
    for path in REPOSITORY.rglob("*"):
        if (
            not path.is_file()
            or ".git" in path.parts
            or "build" in path.parts
            or "__pycache__" in path.parts
            or path.suffix.lower() not in TEXT_SUFFIXES
        ):
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_TEXT:
            if token in text:
                findings.append(f"{path.relative_to(REPOSITORY)}: {token}")
    if findings:
        raise AssertionError("Private-path or credential-like residue:\n" + "\n".join(findings))


def validate_source_tables() -> None:
    grid = pd.read_csv(
        REPOSITORY / "data" / "five_city" / "grid_aggregation_metrics_corrected.csv"
    )
    required_grid = {
        "city",
        "climate_zone",
        "scenario_period",
        "mode",
        "CP95_kW",
        "CP95_per_10k_m2",
        "Phi_stress",
        "Peak_amplification_pct",
    }
    if not required_grid.issubset(grid.columns):
        raise AssertionError(f"Grid table lacks columns: {sorted(required_grid - set(grid.columns))}")
    if len(grid) != 60:
        raise AssertionError(f"Grid table has {len(grid)} rows; expected 60")
    if grid[["city", "scenario_period", "mode"]].duplicated().any():
        raise AssertionError("Grid table has duplicate city-period-mode rows")
    if (
        grid["city"].nunique() != 5
        or grid["scenario_period"].nunique() != 3
        or grid["mode"].nunique() != 4
    ):
        raise AssertionError("Grid table is not the expected 5 × 3 × 4 matrix")
    if grid.isna().any().any():
        raise AssertionError("Grid table contains missing values")

    pathway = pd.read_csv(
        REPOSITORY / "data" / "pathway_screen" / "eplus_pathway_summary.csv"
    )
    if len(pathway) != 36:
        raise AssertionError(f"Pathway table has {len(pathway)} rows; expected 36")
    if pathway[["city", "scenario", "time_slice"]].duplicated().any():
        raise AssertionError("Pathway table has duplicate city-scenario-time rows")
    if pathway.isna().any().any():
        raise AssertionError("Pathway table contains missing values")


def run_script(script: str, arguments: list[str], environment: dict[str, str]) -> None:
    command = [sys.executable, str(REPOSITORY / "scripts" / script), *arguments]
    result = subprocess.run(
        command,
        cwd=REPOSITORY,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"{script} failed with exit code {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )


def compare_csv(observed_path: Path, expected_path: Path, rtol: float, atol: float) -> None:
    observed = pd.read_csv(observed_path)
    expected = pd.read_csv(expected_path)
    if list(observed.columns) != list(expected.columns):
        raise AssertionError(
            f"Column mismatch for {observed_path.name}: "
            f"{list(observed.columns)} != {list(expected.columns)}"
        )
    if len(observed) != len(expected):
        raise AssertionError(
            f"Row mismatch for {observed_path.name}: {len(observed)} != {len(expected)}"
        )

    for column in expected.columns:
        expected_column = expected[column]
        observed_column = observed[column]
        if pd.api.types.is_numeric_dtype(expected_column):
            if not np.allclose(
                observed_column.to_numpy(dtype=float),
                expected_column.to_numpy(dtype=float),
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            ):
                difference = np.nanmax(
                    np.abs(
                        observed_column.to_numpy(dtype=float)
                        - expected_column.to_numpy(dtype=float)
                    )
                )
                raise AssertionError(
                    f"Numerical mismatch in {observed_path.name}:{column}; "
                    f"maximum absolute difference={difference}"
                )
        elif not observed_column.astype(str).equals(expected_column.astype(str)):
            raise AssertionError(f"Text mismatch in {observed_path.name}:{column}")


def validate_png(path: Path) -> None:
    if not path.exists() or path.stat().st_size < 10_000:
        raise AssertionError(f"Expected rendered figure is missing or too small: {path.name}")
    if path.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"Rendered output is not a PNG: {path.name}")


def replay_analyses(rtol: float, atol: float) -> None:
    with tempfile.TemporaryDirectory(prefix="building-grid-audit-") as temporary:
        root = Path(temporary)
        environment = os.environ.copy()
        environment["MPLBACKEND"] = "Agg"
        environment["MPLCONFIGDIR"] = str(root / "matplotlib")
        environment["XDG_CACHE_HOME"] = str(root / "xdg")

        controller_output = root / "controller"
        run_script(
            "controller_variance.py",
            ["--output", str(controller_output)],
            environment,
        )
        expected_root = REPOSITORY / "data" / "controller_variance_expected"
        for filename in CONTROLLER_OUTPUTS:
            compare_csv(
                controller_output / filename,
                expected_root / filename,
                rtol,
                atol,
            )

        grid_output = root / "grid_figures"
        run_script(
            "plot_grid_figures.py",
            ["--output", str(grid_output)],
            environment,
        )
        for filename in (
            "figure1_demand_savings.png",
            "figure2_trajectories.png",
            "figure3_scatter.png",
        ):
            validate_png(grid_output / filename)

        pathway_output = root / "pathway"
        run_script(
            "pathway_appendix.py",
            ["--output", str(pathway_output)],
            environment,
        )
        compare_csv(
            pathway_output / "pathway_variance_decomposition.csv",
            REPOSITORY
            / "data"
            / "pathway_screen"
            / "pathway_variance_decomposition.csv",
            rtol,
            atol,
        )
        validate_png(pathway_output / "appendix_pathway_sensitivity.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtol", type=float, default=1e-10)
    parser.add_argument("--atol", type=float, default=1e-12)
    args = parser.parse_args()

    missing = [relative for relative in REQUIRED_FILES if not (REPOSITORY / relative).is_file()]
    if missing:
        raise AssertionError(f"Required release files are missing: {missing}")

    validate_manifest()
    validate_privacy_scan()
    validate_source_tables()
    replay_analyses(args.rtol, args.atol)
    print("PASS: release manifest, privacy scan, schemas, tables, and figures verified.")


if __name__ == "__main__":
    main()
