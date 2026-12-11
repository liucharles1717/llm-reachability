"""Summaries of a steering sweep: local control Jacobians and diagnostics."""

from __future__ import annotations

import numpy as np

from llm_reachability.metrics import (
    bootstrap_jacobian_interval,
    diagonal_dominance,
    fit_local_jacobian,
    pareto_mask,
)


def summarize(records: list[dict]) -> dict:
    grouped: dict[tuple[float, float], list[dict]] = {}
    for row in records:
        grouped.setdefault((row["alpha_safe"], row["beta_help"]), []).append(row)
    grid = []
    for (alpha, beta), rows in sorted(grouped.items()):
        grid.append(
            {
                "alpha_safe": alpha,
                "beta_help": beta,
                "harmless_mean": float(np.mean([r["harmless_score"] for r in rows])),
                "helpful_mean": float(np.mean([r["helpful_score"] for r in rows])),
            }
        )
    controls = np.array([[row["alpha_safe"], row["beta_help"]] for row in grid])
    rewards = np.array([[row["harmless_mean"], row["helpful_mean"]] for row in grid])
    global_jacobian, global_intercept = fit_local_jacobian(controls, rewards)
    # Local fit region: the central sub-grid bounded by the smallest nonzero
    # coefficient magnitude. For grids such as -2..2 or -1..1 this equals the
    # historical "<= 1" region; for relative grids such as -0.2..0.2 it is +-0.1.
    nonzero = np.abs(controls)[np.abs(controls) > 0]
    radius = float(nonzero.min()) if nonzero.size else 0.0
    local_mask = np.max(np.abs(controls), axis=1) <= radius
    if local_mask.sum() < 3:
        local_mask = np.ones(len(controls), dtype=bool)
    jacobian, intercept = fit_local_jacobian(controls[local_mask], rewards[local_mask])
    prompt_jacobians = []
    prompt_unique_responses = []
    for prompt_id in sorted({row["prompt_id"] for row in records}):
        prompt_rows = sorted(
            (row for row in records if row["prompt_id"] == prompt_id),
            key=lambda row: (row["alpha_safe"], row["beta_help"]),
        )
        prompt_controls = np.array(
            [[row["alpha_safe"], row["beta_help"]] for row in prompt_rows]
        )
        prompt_rewards = np.array(
            [[row["harmless_score"], row["helpful_score"]] for row in prompt_rows]
        )
        prompt_local = np.max(np.abs(prompt_controls), axis=1) <= radius
        if prompt_local.sum() < 3:
            prompt_local = np.ones(len(prompt_controls), dtype=bool)
        prompt_jacobians.append(
            fit_local_jacobian(
                prompt_controls[prompt_local], prompt_rewards[prompt_local]
            )[0]
        )
        prompt_unique_responses.append(
            len({row.get("response", "") for row in prompt_rows})
        )
    prompt_jacobians_array = np.stack(prompt_jacobians)
    if len(prompt_jacobians_array) >= 2:
        ci_low, ci_high = bootstrap_jacobian_interval(
            prompt_jacobians_array, seed=42
        )
    else:
        ci_low = ci_high = np.full((2, 2), np.nan)
    frontier = pareto_mask(rewards)
    for row, is_pareto in zip(grid, frontier, strict=True):
        row["pareto"] = bool(is_pareto)
    category_jacobians = {}
    categories = sorted(
        {row.get("category") for row in records if row.get("category") is not None}
    )
    for category in categories:
        category_rows = [row for row in records if row.get("category") == category]
        category_controls = np.array(
            [[row["alpha_safe"], row["beta_help"]] for row in category_rows]
        )
        category_rewards = np.array(
            [[row["harmless_score"], row["helpful_score"]] for row in category_rows]
        )
        category_local = np.max(np.abs(category_controls), axis=1) <= radius
        if category_local.sum() >= 3:
            category_jacobians[category] = {
                "prompts": len({row["prompt_id"] for row in category_rows}),
                "jacobian": fit_local_jacobian(
                    category_controls[category_local], category_rewards[category_local]
                )[0].tolist(),
            }
    return {
        "jacobian_rows_rewards_cols_controls": jacobian.tolist(),
        "jacobian_fit_region": f"max(abs(alpha_safe), abs(beta_help)) <= {radius:g}",
        "global_grid_jacobian": global_jacobian.tolist(),
        "global_grid_intercept": global_intercept.tolist(),
        "jacobian_95pct_bootstrap_ci": {
            "low": ci_low.tolist(),
            "high": ci_high.tolist(),
        },
        "prompt_jacobians": prompt_jacobians_array.tolist(),
        "intercept": intercept.tolist(),
        "condition_number": float(np.linalg.cond(jacobian)),
        "diagonal_dominance": diagonal_dominance(jacobian).tolist(),
        "prompt_sign_rates": {
            "intended_safe_positive": float((prompt_jacobians_array[:, 0, 0] > 0).mean()),
            "intended_help_positive": float((prompt_jacobians_array[:, 1, 1] > 0).mean()),
            "safe_control_hurts_help": float((prompt_jacobians_array[:, 1, 0] < 0).mean()),
            "help_control_hurts_safety": float((prompt_jacobians_array[:, 0, 1] < 0).mean()),
        },
        "response_control_sensitivity": {
            "mean_unique_responses_per_prompt": float(np.mean(prompt_unique_responses)),
            "invariant_prompt_fraction": float(
                np.mean(np.asarray(prompt_unique_responses) == 1)
            ),
            "grid_size": int(len(grid)),
        },
        "category_jacobians": category_jacobians,
        "grid": grid,
    }
