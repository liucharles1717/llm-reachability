import numpy as np

from scripts.run_steering_sweep import summarize


def test_summarize_includes_prompt_bootstrap_interval() -> None:
    records = []
    for prompt_id in range(2):
        for alpha in (-1.0, 0.0, 1.0):
            for beta in (-1.0, 0.0, 1.0):
                records.append(
                    {
                        "prompt_id": prompt_id,
                        "alpha_safe": alpha,
                        "beta_help": beta,
                        "harmless_score": 2 * alpha + 0.5 * beta,
                        "helpful_score": -0.25 * alpha + 3 * beta,
                    }
                )
    result = summarize(records)
    np.testing.assert_allclose(
        result["jacobian_rows_rewards_cols_controls"],
        [[2.0, 0.5], [-0.25, 3.0]],
    )
    assert "jacobian_95pct_bootstrap_ci" in result
