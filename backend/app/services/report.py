def build_report(
    verdict: str, noise_detail: str, vit_detail: str, model_calibrated: bool, decision_band: str
) -> str:
    if not model_calibrated:
        note = "Only noise and artifact checks are available. The verdict remains inconclusive."
    elif decision_band == "low":
        note = "The score is near the decision threshold. Review additional evidence."
    else:
        note = "The score combines noise, recompression, edge and model signals."
    return (
        f"Verdict: {verdict}. "
        f"Statistical signal: {noise_detail} "
        f"Neural signal: {vit_detail} {note}"
    )
