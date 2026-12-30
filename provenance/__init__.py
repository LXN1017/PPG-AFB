"""Shared feature order and provenance fields for cohort files and checkpoints."""

FEATURES = ("hypertension", "age_ge_75", "copd", "prior_tia_or_stroke", "heart_failure")
POINTS = (1, 1, 1, 2, 2)
SOURCE = "uniform_draw_from_hatch"


def feature_metadata(record):
    """Preserve the input source and its seed from training through export."""
    source = record.get("feature_source", "provided")
    seed = record.get("profile_seed")
    if source not in ("provided", SOURCE):
        raise ValueError("Unexpected clinical feature source")
    if source == SOURCE and type(seed) is not int:
        raise ValueError("HATCH profile draws require an integer profile_seed")
    return {"feature_source": source, "profile_seed": seed}
