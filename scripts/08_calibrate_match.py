

from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR_TMP = Path(__file__).resolve().parent
PROJECT_ROOT_TMP = SCRIPT_DIR_TMP.parent
if str(PROJECT_ROOT_TMP) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_TMP))

import _bootstrap_env  # noqa: F401
import numpy as np

from config import PATHS

MAX_QUERIES = 60
TOP_POOL = 100


def _load_ground_truth() -> dict:
    with open(PATHS.DATA_PROCESSED_GROUND_TRUTH, 'rb') as handle:
        return pickle.load(handle)


def _query_ids(gt: dict) -> list:
    ids = [str(x) for x in gt.get('query_ids', [])]
    return ids[:MAX_QUERIES] if MAX_QUERIES else ids


def _relevant_map(gt: dict) -> dict:
    raw = gt.get('relevant_per_query', {}) or {}
    return {str(k): {str(v) for v in (vs or [])} for k, vs in raw.items()}


def _best_relevant_sims(retriever, embedding: str, query_ids, relevant, rows, id_to_row, get_query_vector) -> list:
    scores = []
    for qid in query_ids:
        targets = relevant.get(qid) or set()
        if not targets:
            continue
        try:
            vector = get_query_vector(qid)
        except Exception:
            continue
        if vector is None:
            continue
        try:
            indices, sims = retriever._cosine_scores(embedding, vector, None)
        except Exception:
            continue
        order = np.argsort(-np.asarray(sims))[:TOP_POOL]
        self_row = id_to_row.get(qid)
        best = 0.0
        for idx in order:
            idx = int(idx)
            if idx == self_row:
                continue
            if str(rows.iloc[idx]['id']) in targets:
                best = max(best, float(sims[idx]))
        if best > 0.0:
            scores.append(best)
    return scores


def _bounds(scores: list) -> dict:
    if not scores:
        return {}
    arr = np.asarray(scores, dtype=float)
    return {
        'floor': round(float(np.percentile(arr, 10)), 4),
        'ceil': round(float(np.percentile(arr, 90)), 4),
        'n_queries': int(arr.size),
        'median': round(float(np.median(arr)), 4),
    }


def main() -> int:
    PATHS.ensure_all()
    from src.retrieval import Retriever

    gt = _load_ground_truth()
    query_ids = _query_ids(gt)
    relevant = _relevant_map(gt)
    query_texts = gt.get('query_texts', {}) or {}

    retriever = Retriever(lazy=False, verbose=False)
    frame = retriever.load_metadata()
    rows = frame.reset_index(drop=True)
    rows['id'] = rows['id'].astype(str)
    id_to_row = {str(pid): i for i, pid in enumerate(rows['id'])}

    calibration: dict = {}

    for model, embedding in (('tfidf', 'tfidf'), ('sbert', 'sbert'), ('clip', 'clip_text')):
        def text_vector(qid, model=model):
            payload = query_texts.get(qid) or {}
            text = payload.get('short') or payload.get('full') or payload.get('text') or ''
            if not text:
                return None
            return retriever._text_query_vector(text, model)

        scores = _best_relevant_sims(retriever, embedding, query_ids, relevant, rows, id_to_row, text_vector)
        entry = _bounds(scores)
        if entry:
            calibration[f'text:{model}'] = entry
            print(f'  text:{model:<8s} floor={entry["floor"]:.4f} ceil={entry["ceil"]:.4f} (n={entry["n_queries"]})')

    for model, embedding in (('resnet', 'resnet50'), ('effnet', 'efficientnet_b0'), ('clip', 'clip_image')):
        def image_vector(qid, model=model):
            row = id_to_row.get(qid)
            if row is None:
                return None
            return retriever._image_query_vector(rows.iloc[row]['image_path'], model)

        scores = _best_relevant_sims(retriever, embedding, query_ids, relevant, rows, id_to_row, image_vector)
        entry = _bounds(scores)
        if entry:
            calibration[f'image:{model}'] = entry
            print(f'  image:{model:<7s} floor={entry["floor"]:.4f} ceil={entry["ceil"]:.4f} (n={entry["n_queries"]})')

    payload = {
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'method': 'p10..p90 of best relevant-item cosine over validation queries',
        'top_pool': TOP_POOL,
        'max_queries': MAX_QUERIES,
        **calibration,
    }
    out_path = PATHS.REPORTS_DIR / 'score_calibration.json'
    with open(out_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f'\n[OK] wrote {out_path.relative_to(PATHS.PROJECT_ROOT)} ({len(calibration)} methods)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
