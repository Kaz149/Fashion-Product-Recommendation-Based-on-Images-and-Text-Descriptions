
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import _bootstrap_env

import numpy as np
import pandas as pd

from config import EVALUATION, PATHS

ALPHA_GRID = tuple(round(x / 10, 1) for x in range(0, 11))


def _load_ground_truth(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f'Không tìm thấy {path}. Chạy scripts/04_build_ground_truth.py trước.'
        )
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def _draw(df: pd.DataFrame, out_png: Path) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f'⚠️  Bỏ qua biểu đồ: {exc}')
        return
    fig, ax = plt.subplots(figsize=(9, 5.5))
    markers = ['o', 's', '^', 'D']
    for i, (config, group) in enumerate(df.groupby('config')):
        group = group.sort_values('alpha')
        ax.plot(group['alpha'], group['mAP@10'], marker=markers[i % len(markers)],
                linewidth=2, label=config)
        best = group.loc[group['mAP@10'].idxmax()]
        ax.annotate(f"α={best['alpha']:.1f}", xy=(best['alpha'], best['mAP@10']),
                    xytext=(0, 8), textcoords='offset points', ha='center', fontsize=9)
    ax.set_xlabel('alpha (weight of text score)')
    ax.set_ylabel(f"mAP@{EVALUATION.MAIN_K} (val split)")
    ax.set_title('Fusion weight sweep on the validation split', fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120, bbox_inches='tight')
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description='Quét alpha cho hybrid retrieval trên tập val')
    parser.add_argument('--outdir', type=str, default=str(PATHS.REPORTS_DIR))
    parser.add_argument('--min-alpha', type=float, default=0.0)
    parser.add_argument('--max-alpha', type=float, default=1.0)
    parser.add_argument('--step', type=float, default=0.1)
    parser.add_argument('--query-type', choices=['full', 'short', 'short_vi'], default='full',
                        help='Loại query dùng để tune (mặc định full = mô tả đầy đủ)')
    args = parser.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    gt = _load_ground_truth(PATHS.DATA_PROCESSED_GROUND_TRUTH)
    splits = gt.get('splits') or {}
    query_texts_raw = gt.get('query_texts') or {}
    query_ids = [str(q) for q in gt['query_ids']]
    val_ids = [q for q in query_ids if splits.get(q) == 'val'] or list(query_ids)
    rel_per_q = {str(k): [str(x) for x in v] for k, v in gt['relevant_per_query'].items()}
    query_texts = {
        qid: (query_texts_raw.get(qid, {}).get(args.query_type) if isinstance(query_texts_raw.get(qid), dict) else None)
        for qid in val_ids
    }
    query_texts = {k: v for k, v in query_texts.items() if v}
    print(f'✓ Val queries: {len(val_ids)} (query-type={args.query_type})')
    print(f'✓ Strategy: {gt.get("strategy")}')

    from src import metrics as metrics_module
    from src.retrieval import Retriever

    retriever = Retriever(lazy=False, verbose=False)

    grid = []
    value = args.min_alpha
    while value <= args.max_alpha + 1e-9:
        grid.append(round(value, 3))
        value += args.step

    # attribute_boost=True matches what the storefront actually runs, so the
    # tuned alpha reflects the real ranking pipeline and not a stripped-down one.
    configs = [
        ('clip_multimodal', {'mode': 'multimodal'}),
        ('late_fusion:sbert+clip', {'mode': 'hybrid_late', 'text_model': 'sbert', 'image_model': 'clip', 'attribute_boost': True}),
        ('late_fusion:tfidf+clip', {'mode': 'hybrid_late', 'text_model': 'tfidf', 'image_model': 'clip', 'attribute_boost': True}),
        ('late_fusion:sbert+effnet', {'mode': 'hybrid_late', 'text_model': 'sbert', 'image_model': 'effnet', 'attribute_boost': True}),
    ]

    rows = []
    for config_name, base_cfg in configs:
        print()
        print(f'--- {config_name} ---')
        for alpha in grid:
            cfg = dict(base_cfg)
            cfg['alpha'] = alpha
            try:
                result = metrics_module.evaluate_method(
                    method_name=f'{config_name} (alpha={alpha})',
                    retriever=retriever,
                    query_ids=val_ids,
                    relevant_per_query=rel_per_q,
                    mode_config=cfg,
                    k_list=EVALUATION.K_LIST,
                    query_texts=query_texts or None,
                )
            except Exception as exc:  # pragma: no cover - defensive
                print(f'  ✗ alpha={alpha}: {exc}')
                continue
            row = {
                'config': config_name,
                'alpha': alpha,
                'n_valid_queries': result['n_valid_queries'],
                'Recall@10': round(result.get('Recall@10', 0.0), 4),
                'Precision@10': round(result.get('Precision@10', 0.0), 4),
                f"mAP@{EVALUATION.MAIN_K}": round(result.get(f"mAP@{EVALUATION.MAIN_K}", 0.0), 4),
                'NDCG@10': round(result.get('NDCG@10', 0.0), 4),
                'F1@5': round(result.get('F1@5', 0.0), 4),
            }
            rows.append(row)
            print(f"  α={alpha:<4} Recall@10={row['Recall@10']:.4f}  mAP@10={row[f'mAP@{EVALUATION.MAIN_K}']:.4f}")

    if not rows:
        print('✗ Không có kết quả nào được tạo.')
        return 1

    df = pd.DataFrame(rows)
    csv_path = outdir / 'alpha_sweep.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print()
    print(f'✓ Đã lưu CSV -> {csv_path}')

    plot_path = outdir / 'figures' / 'alpha_sweep.png'
    _draw(df, plot_path)
    if plot_path.exists():
        print(f'✓ Đã lưu biểu đồ -> {plot_path}')

    map_col = f'mAP@{EVALUATION.MAIN_K}'
    best_per_config = {}
    for config_name, group in df.groupby('config'):
        best = group.loc[group[map_col].idxmax()]
        best_per_config[config_name] = {
            'alpha': float(best['alpha']),
            'val_map@10': float(best[map_col]),
            'val_recall@10': float(best['Recall@10']),
            'val_ndcg@10': float(best['NDCG@10']),
        }

    recommended_name = max(best_per_config, key=lambda name: best_per_config[name]['val_map@10'])
    payload = {
        'query_type': args.query_type,
        'n_val_queries': len(val_ids),
        'grid': grid,
        'best_per_config': best_per_config,
        'recommended': {
            'config': recommended_name,
            **best_per_config[recommended_name],
        },
    }
    best_path = outdir / 'best_alpha.json'
    with open(best_path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f'✓ Đã lưu best alpha -> {best_path}')
    print()
    print('=' * 70)
    print('BEST ALPHA THEO TỪNG CẤU HÌNH (val)')
    print('=' * 70)
    for name, info in sorted(best_per_config.items(), key=lambda kv: -kv[1]['val_map@10']):
        print(f"  {name:<28} alpha={info['alpha']:.1f}  mAP@10={info['val_map@10']:.4f}  Recall@10={info['val_recall@10']:.4f}")
    print()
    print(f"→ Khuyến nghị: {recommended_name} với alpha={best_per_config[recommended_name]['alpha']:.1f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
