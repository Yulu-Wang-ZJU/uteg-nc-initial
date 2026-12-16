def margin_scores(pred_ma: Any) -> np.ndarray:
    x = np.asarray(pred_ma, dtype=np.float64)
    out = np.full(x.shape, np.inf, dtype=np.float64)
    ok = np.isfinite(x)
    out[ok] = -np.minimum(np.abs(x[ok] - 50.0), np.abs(x[ok] - 70.0)) / 10.0
    return out

def summary(score: np.ndarray, pred: np.ndarray, truth: np.ndarray, threshold: float, reason: str) -> dict[str, Any]:
    known = np.isin(truth, MA_CLASSES)
    valid = known & np.isin(pred, MA_CLASSES) & np.isfinite(score)
    release = valid & (score <= threshold) if np.isfinite(threshold) else np.zeros(len(score), dtype=bool)
    wrong = release & (pred != truth)
    abnormal = known & (truth != 0)
    afn = int(np.sum(release & abnormal & (pred == 0)))
    return {'threshold': float(threshold) if np.isfinite(threshold) else None, 'rule': 'score_leq_threshold_complete_ties' if np.isfinite(threshold) else 'all_withhold', 'reason': reason, 'known_reference': int(known.sum()), 'valid_ranking': int(valid.sum()), 'released': int(release.sum()), 'errors': int(wrong.sum()), 'risk': float(wrong.sum() / release.sum()) if release.any() else None, 'coverage': float(release.sum() / known.sum()) if known.any() else 0.0, 'abnormal_support': int(abnormal.sum()), 'abnormal_false_normal': afn, 'abnormal_false_normal_rate': float(afn / abnormal.sum()) if abnormal.any() else None}

def select_threshold(score: np.ndarray, pred: np.ndarray, truth: np.ndarray, max_risk: float) -> dict[str, Any]:
    known = np.isin(truth, MA_CLASSES) & np.isin(pred, MA_CLASSES) & np.isfinite(score)
    candidates = [summary(score, pred, truth, np.nan, 'all_withhold_candidate')]
    for threshold in np.unique(score[known]) if known.any() else np.asarray([]):
        candidates.append(summary(score, pred, truth, float(threshold), 'threshold_candidate'))
    eligible = [row for row in candidates[1:] if row['released'] >= 5 and row['coverage'] >= 0.2 and (row['risk'] is not None) and (row['risk'] <= max_risk + 1e-12)]
    if eligible:
        chosen = min(eligible, key=lambda row: (-float(row['coverage']), float(row['risk']), float(row['abnormal_false_normal_rate']) if row['abnormal_false_normal_rate'] is not None else np.inf, float(row['threshold'])))
        chosen = dict(chosen)
        chosen['eligible'] = True
    else:
        chosen = dict(candidates[0])
        chosen['eligible'] = False
        chosen['reason'] = 'no_eligible_threshold'
    chosen['qualification'] = {'min_released': 5, 'min_coverage': 0.2, 'max_risk': max_risk, 'candidate_count': len(candidates) - 1, 'eligible_count': len(eligible)}
    chosen['candidates'] = candidates
    return chosen
