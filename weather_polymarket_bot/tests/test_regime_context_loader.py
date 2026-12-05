from weather_polymarket_bot.services.regime_context_loader import load_regime_context


def test_load_regime_context_supports_walk_forward_format(tmp_path) -> None:
    path = tmp_path / "walk_forward.json"
    path.write_text(
        """
        {
          "by_station_lead_time_bucket": {
            "EDDM|12_24h": {
              "rows": 27,
              "unique_target_dates": 14,
              "rmse": 0.58,
              "mae": 0.44,
              "residual_std": 0.59,
              "below_threshold_rate": 0.30,
              "bucket_brier_score": 0.52,
              "bucket_log_loss": 0.88,
              "coverage_count_mean": 17.1,
              "coverage_count_median": 15.0
            }
          },
          "trust_summary": {
            "trusted_station_lead_regimes": [],
            "weak_station_lead_regimes": [
              {
                "group": "EDDM|12_24h",
                "rows": 27,
                "unique_target_dates": 14,
                "reason": "high_below_threshold_rate",
                "rows_needed_for_trust": 0,
                "unique_dates_needed_for_trust": 0
              }
            ]
          }
        }
        """,
        encoding="utf-8",
    )

    context = load_regime_context(str(path), "EDDM|12_24h")

    assert context is not None
    assert context["trust_status"] == "weak"
    assert context["trust_failure_reason"] == "high_below_threshold_rate"
    assert context["walk_forward_rows"] == 27
    assert context["mae"] == 0.44
