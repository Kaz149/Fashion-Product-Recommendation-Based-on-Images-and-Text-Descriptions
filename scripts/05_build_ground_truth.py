import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import _bootstrap_env
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from config import PATHS, CATEGORIES, EVALUATION

def main() -> None:
    PATHS.ensure_all()
    df = pd.read_csv(PATHS.DATA_PROCESSED_METADATA).reset_index(drop=True)
    N = len(df)
    df['category'] = df['category'].apply(CATEGORIES.normalize)
    print(f'Dữ liệu: {N} sản phẩm, {df["category"].nunique()} nhóm.')
    rel_per_query: dict = {}
    query_ids: list = []
    strategy: str = ''
    if PATHS.DATA_CUSTOM_HUMAN_LABELS.exists():
        print(f'Nhãn thủ công: {PATHS.DATA_CUSTOM_HUMAN_LABELS}')
        hl = pd.read_csv(PATHS.DATA_CUSTOM_HUMAN_LABELS)
        expected_cols = ['query_id', 'relevant_id']
        if not all((c in hl.columns for c in expected_cols)):
            raise ValueError(f'File human_labeled.csv cần có columns: {expected_cols}. Columns hiện có: {list(hl.columns)}')
        for qid, grp in hl.groupby('query_id'):
            rel_per_query[qid] = grp['relevant_id'].astype(str).tolist()
        query_ids = sorted(rel_per_query.keys())
        strategy = 'human_labeled'
    else:
        stratify = df.category if df.category.nunique() > 1 else None
        query_set_idx, _ = train_test_split(np.arange(N), test_size=1 - EVALUATION.QUERY_SET_RATIO, random_state=EVALUATION.RANDOM_SEED, stratify=stratify)
        query_ids = df.iloc[query_set_idx]['id'].tolist()
        print(f'Chọn {len(query_ids)} truy vấn (seed={EVALUATION.RANDOM_SEED}).')
        print(f'Nhãn theo quy tắc: cùng loại và khớp ít nhất {EVALUATION.GT_MATCH_MIN_COUNT} '
              f'trong các thuộc tính {", ".join(EVALUATION.GT_ATTRIBUTES)}.')
        attributes = EVALUATION.GT_ATTRIBUTES
        for q_pos, query_idx in enumerate(query_set_idx):
            qrow = df.iloc[query_idx]
            q_cat = qrow.category
            relevant_ids = []
            for i, r in df.iterrows():
                if i == query_idx:
                    continue
                if r.category != q_cat:
                    continue
                matches = 0
                for attr in attributes:
                    qv = str(qrow.get(attr, '')).strip().lower()
                    rv = str(r.get(attr, '')).strip().lower()
                    if qv and rv and (qv == rv):
                        matches += 1
                if matches >= EVALUATION.GT_MATCH_MIN_COUNT:
                    relevant_ids.append(r.id)
            rel_per_query[qrow.id] = relevant_ids
            if (q_pos + 1) % 50 == 0:
                print(f'Đã đối chiếu {q_pos + 1}/{len(query_set_idx)} truy vấn.')
        strategy = f'rule_based_{EVALUATION.GT_MATCH_MIN_COUNT}of{len(EVALUATION.GT_ATTRIBUTES)}_plus_category'
    num_queries = len(query_ids)
    rel_lens = [len(v) for v in rel_per_query.values()]
    avg_relevant = float(np.mean(rel_lens)) if rel_lens else 0.0
    gt_data = {'query_ids': query_ids, 'relevant_per_query': rel_per_query, 'strategy': strategy, 'match_min_count': EVALUATION.GT_MATCH_MIN_COUNT, 'gt_attributes': list(EVALUATION.GT_ATTRIBUTES), 'num_products_total': N, 'num_queries': num_queries, 'avg_relevant_per_query': avg_relevant, 'created_at': datetime.now(timezone.utc).replace(tzinfo=None).isoformat()}
    with open(PATHS.DATA_PROCESSED_GROUND_TRUTH, 'wb') as f:
        pickle.dump(gt_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    zero_count = sum(n == 0 for n in rel_lens)
    print(f'{num_queries} truy vấn, trung bình {avg_relevant:.2f} sản phẩm phù hợp/truy vấn.')
    if zero_count:
        print(f'{zero_count} truy vấn không có sản phẩm phù hợp; script 06 bỏ qua khi tính điểm.')
    sparse = sum(n < 2 for n in rel_lens)
    if sparse > num_queries * 0.3 and EVALUATION.GT_MATCH_MIN_COUNT > 1:
        print(f'Lưu ý: {sparse}/{num_queries} truy vấn có ít hơn hai sản phẩm phù hợp.')
    print(f'Đã lưu: {PATHS.DATA_PROCESSED_GROUND_TRUTH}')


if __name__ == '__main__':
    main()
