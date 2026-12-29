"""Shared campaign and offline ranking. No model or GPU imports."""
import math

LEVELS = ("good", "verified", "strict_verified")


def strict_status(hit):
    """Return a reason code. Legacy full frequency labels alone are insufficient."""
    check = hit.get("strict_check")
    if not isinstance(check, dict):
        return "not_checked"
    verification = hit.get("verification", {})
    if verification.get("verified") is not True:
        return "unverified"
    if hit.get("frequency_scope", "full") != "full":
        return "incomplete_scope"
    if check.get("dimer_converged") is not True:
        return "missing_convergence"
    active, indices = check.get("active_indices"), check.get("frequency_indices")
    if (not isinstance(active, list) or not active or indices != active
            or any(type(i) is not int or i < 0 for i in active)
            or len(set(active)) != len(active)):
        return "incomplete_scope"
    freq, cutoff = check.get("imaginary_cm1"), check.get("threshold_cm1")
    if not isinstance(freq, list) or len(freq) != 1:
        return "not_first_order"
    if (any(type(v) not in (float, int) or not math.isfinite(v) for v in (cutoff, freq[0]))
            or cutoff < 0 or freq[0] >= -cutoff):
        return "invalid_frequency"
    if check.get("mode_quality") != "good":
        return "mode_rejected"
    if check.get("mass_assisted") and verification.get("bond_matched") is not True:
        return "bond_mismatch"
    if check.get("downhill_mode") != "full":
        return "missing_full_downhill"
    return "passed"


def grade(hit):
    verified = hit.get("verification", {}).get("verified") is True
    reason = strict_status(hit)
    strict = reason == "passed"
    return dict(quality="strict_verified" if strict else "verified" if verified else "good",
                verified=verified, strict_verified=strict, strict_status=reason)


def eligible(hit):
    return (hit.get("segment") is None and hit.get("complete_path", True)
            and math.isfinite(hit["ts_eV"]))


def rank(hits):
    """Pick whole elementary reactions independently at every confidence level."""
    candidates = [h for h in hits if eligible(h)]
    return {kind: min((h for h in candidates if kind == "good" or grade(h)[kind]),
                      key=lambda h: (h["ts_eV"], h["key"]), default=None)
            for kind in LEVELS}
