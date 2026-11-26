
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import PATHS, SCORE_CALIBRATION

_CACHE: Dict[str, Any] = {'mtime': None, 'data': {}}

RELATIVE_WEIGHT = 0.7


def calibration_path() -> Path:
    return PATHS.REPORTS_DIR / 'score_calibration.json'


def load_calibration() -> Dict[str, Dict[str, float]]:
   
    path = calibration_path()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _CACHE['mtime'] == mtime:
        return _CACHE['data']
    data: Dict[str, Dict[str, float]] = {}
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            raw = json.load(handle)
        if isinstance(raw, dict):
            data = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    except Exception:
        data = {}
    _CACHE['data'] = data
    _CACHE['mtime'] = mtime
    return data


def method_key(mode: str, model: Optional[str] = None) -> str:
    if mode == 'text':
        return f'text:{model or "tfidf"}'
    if mode == 'image':
        return f'image:{model or "clip"}'
    return 'hybrid'


def bounds(key: str) -> Tuple[float, float]:
    entry = load_calibration().get(key) or {}
    floor = entry.get('floor')
    ceil = entry.get('ceil')
    if floor is None or ceil is None:
        floor, ceil = SCORE_CALIBRATION.DEFAULTS.get(key, SCORE_CALIBRATION.DEFAULTS['default'])
    floor, ceil = float(floor), float(ceil)
    if ceil <= floor:
        ceil = floor + 1e-6
    return floor, ceil


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def attach_match_scores(results: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    if not results:
        return results
    floor, ceil = bounds(key)
    rank_values = [float(r.get('rank_score', r.get('similarity', 0.0))) for r in results]
    top = max(rank_values) if rank_values else 0.0

    for item, rank_value in zip(results, rank_values):
        cosine = float(item.get('similarity', 0.0))
        abs_conf = _clamp((cosine - floor) / (ceil - floor))
        rel_conf = _clamp(rank_value / top) if top > 0 else 0.0
        item['cosine'] = cosine
        item['match_score'] = _clamp(RELATIVE_WEIGHT * rel_conf + (1.0 - RELATIVE_WEIGHT) * abs_conf)
    return results


def display_score(product: Dict[str, Any]) -> float:
    if 'match_score' in product:
        try:
            return _clamp(float(product['match_score']))
        except (TypeError, ValueError):
            pass
    try:
        return _clamp(float(product.get('similarity', 0.0)))
    except (TypeError, ValueError):
        return 0.0
