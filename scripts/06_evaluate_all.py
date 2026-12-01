import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import _bootstrap_env
import numpy as np
import pandas as pd
from config import PATHS, EVALUATION


def _draw_charts(metrics_df: pd.DataFrame, bar_path: Path, curve_path: Path) -> list[Path]:
    written = []
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        try:
            import seaborn as sns
            sns.set_style('whitegrid')
        except ImportError:
            pass
    except Exception as e:
        print(f'Không thể nạp thư viện vẽ biểu đồ: {e}', file=sys.stderr)
        return written
    try:
        k_list_sorted = sorted(EVALUATION.K_LIST)
        methods = metrics_df['method'].tolist()
        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        recall_5 = metrics_df['Recall@5'].tolist()
        recall_10 = metrics_df['Recall@10'].tolist()
        x = np.arange(len(methods))
        width = 0.35
        bars1 = ax1.bar(x - width / 2, recall_5, width, label='Recall@5', color='#4C72B0')
        bars2 = ax1.bar(x + width / 2, recall_10, width, label='Recall@10', color='#DD8452')
        ax1.set_xlabel('Mô hình', fontsize=11)
        ax1.set_ylabel('Giá trị', fontsize=11)
        ax1.set_title('Recall@K theo mô hình', fontsize=13, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(methods, rotation=30, ha='right', fontsize=9)
        ax1.legend()
        ax1.set_ylim(0, max(max(recall_5), max(recall_10)) * 1.25 if max(max(recall_5), max(recall_10)) > 0 else 1.0)
        ax1.grid(axis='y', alpha=0.3)
        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                ax1.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)
        map_10 = metrics_df[f'mAP@{EVALUATION.MAIN_K}'].tolist()
        f1_5 = metrics_df['F1@5'].tolist()
        bars3 = ax2.bar(x - width / 2, map_10, width, label=f'mAP@{EVALUATION.MAIN_K}', color='#55A868')
        bars4 = ax2.bar(x + width / 2, f1_5, width, label='F1@5', color='#C44E52')
        ax2.set_xlabel('Mô hình', fontsize=11)
        ax2.set_ylabel('Giá trị', fontsize=11)
        ax2.set_title(f'mAP@{EVALUATION.MAIN_K} và F1@5 theo mô hình', fontsize=13, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(methods, rotation=30, ha='right', fontsize=9)
        ax2.legend()
        ax2.set_ylim(0, max(max(map_10), max(f1_5)) * 1.25 if max(max(map_10), max(f1_5)) > 0 else 1.0)
        ax2.grid(axis='y', alpha=0.3)
        for bars in [bars3, bars4]:
            for bar in bars:
                h = bar.get_height()
                ax2.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)
        fig1.tight_layout()
        bar_path.parent.mkdir(parents=True, exist_ok=True)
        fig1.savefig(bar_path, dpi=120, bbox_inches='tight')
        written.append(bar_path)
        plt.close(fig1)
        fig2, ax3 = plt.subplots(figsize=(10, 6))
        colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860']
        markers = ['o', 's', '^', 'D', 'v', '*']
        for idx, method in enumerate(methods):
            row = metrics_df[metrics_df['method'] == method].iloc[0]
            recalls = [row[f'Recall@{k}'] for k in k_list_sorted]
            ax3.plot(k_list_sorted, recalls, label=method, color=colors[idx % len(colors)], marker=markers[idx % len(markers)], linewidth=2, markersize=7)
        ax3.set_xlabel('K', fontsize=11)
        ax3.set_ylabel('Recall@K', fontsize=11)
        ax3.set_title('Đường Recall@K theo mô hình', fontsize=13, fontweight='bold')
        ax3.set_xticks(k_list_sorted)
        ax3.set_ylim(0, 1.0)
        ax3.legend(loc='best', fontsize=9)
        ax3.grid(alpha=0.3)
        fig2.tight_layout()
        fig2.savefig(curve_path, dpi=120, bbox_inches='tight')
        written.append(curve_path)
        plt.close(fig2)
    except Exception as e:
        print(f'Không vẽ được biểu đồ: {e}', file=sys.stderr)
        try:
            plt.close('all')
        except Exception:
            pass

    return written


def _print_table(frame: pd.DataFrame) -> None:
    columns = ['method', 'n_queries', 'n_valid_queries', 'Recall@5', 'Recall@10',
               'Precision@5', 'Precision@10', f'mAP@{EVALUATION.MAIN_K}', 'F1@5']
    print(frame[[c for c in columns if c in frame]].to_string(index=False, float_format='{:.4f}'.format))


def main() -> None:
    parser = argparse.ArgumentParser(description='Đánh giá các cấu hình tìm kiếm sản phẩm.')
    parser.add_argument('--top-k-max', type=int, default=max(EVALUATION.K_LIST),
                        help='Tùy chọn tương thích. Các mốc K lấy từ EVALUATION.K_LIST.')
    parser.add_argument('--outdir', default=str(PATHS.REPORTS_DIR), help='Thư mục báo cáo')
    parser.add_argument('--skip-existing', action='store_true', help='Bỏ qua nếu đã có metrics.csv.')
    parser.add_argument('--show-saved', action='store_true',
                        help='Chỉ đọc metrics.csv trong thư mục báo cáo, không chạy mô hình.')
    parser.add_argument('--verbose', action='store_true',
                        help='In chi tiết chuẩn hóa truy vấn và bảng chỉ số.')
    args = parser.parse_args()
    outdir = Path(args.outdir).resolve()
    reports_figures_dir = outdir / 'figures'
    metrics_csv_path = outdir / 'metrics.csv'
    metrics_json_path = outdir / 'metrics_dict.json'
    bar_chart_path = reports_figures_dir / 'metrics_bar_chart.png'
    recall_curve_path = reports_figures_dir / 'recall_curve.png'
    if args.show_saved:
        if not metrics_csv_path.is_file():
            parser.exit(1, f'Không tìm thấy bảng kết quả: {metrics_csv_path}\n')
        print(f'Kết quả đã lưu: {metrics_csv_path} (không chạy lại mô hình)')
        _print_table(pd.read_csv(metrics_csv_path))
        return
    if args.skip_existing and metrics_csv_path.exists():
        print(f'Bỏ qua đánh giá vì đã có {metrics_csv_path}')
        return
    PATHS.ensure_all()
    reports_figures_dir.mkdir(parents=True, exist_ok=True)
    if not PATHS.DATA_PROCESSED_GROUND_TRUTH.exists():
        raise FileNotFoundError(f'Không tìm thấy ground_truth.pkl tại {PATHS.DATA_PROCESSED_GROUND_TRUTH}. Chạy scripts/05_build_ground_truth.py trước!')
    with open(PATHS.DATA_PROCESSED_GROUND_TRUTH, 'rb') as f:
        gt = pickle.load(f)
    query_ids = gt['query_ids']
    rel_per_q = {str(k): [str(x) for x in v] for k, v in gt['relevant_per_query'].items()}
    gt_strategy = gt.get('strategy', 'unknown')
    from src.retrieval import Retriever
    from src import metrics as metrics_module

    methods = [
        ('CLIP Multimodal (alpha=0.5)', {'mode': 'multimodal', 'alpha': 0.5}),
        ('CLIP Multimodal (alpha=0.7)', {'mode': 'multimodal', 'alpha': 0.7}),
        ('CLIP Image', {'mode': 'image', 'model': 'clip'}),
        ('ResNet50 ', {'mode': 'image', 'model': 'resnet'}),
        ('EfficientNet-B0', {'mode': 'image', 'model': 'effnet'}),
        ('TF-IDF', {'mode': 'text', 'model': 'tfidf'}),
        ('Sentence-BERT', {'mode': 'text', 'model': 'sbert'}),
    ]
    valid = sum(bool(rel_per_q.get(str(qid))) for qid in query_ids)
    print(f'Đánh giá {len(methods)} cấu hình. {valid}/{len(query_ids)} truy vấn có sản phẩm phù hợp.')
    print(f'Nhãn đối chiếu: {gt_strategy}.', flush=True)
    if args.top_k_max != max(EVALUATION.K_LIST):
        print(f'Các mốc K thực tế lấy từ cấu hình: {EVALUATION.K_LIST}.', file=sys.stderr)
    retriever = Retriever(lazy=False, verbose=True)
    main_k = EVALUATION.MAIN_K
    rows = []
    with warnings.catch_warnings():
        if not args.verbose:
            # Chuẩn hóa từ khóa là thông tin chi tiết; vẫn hiển thị các cảnh báo khác.
            warnings.filterwarnings('ignore', message='^Query autocorrected:',
                                    category=UserWarning, module=r'^src\.retrieval$')
        for idx, (name, cfg) in enumerate(methods, 1):
            if args.verbose:
                print(f'Đang chạy {name.strip()}...', flush=True)
            try:
                row = metrics_module.evaluate_method(
                    method_name=name, retriever=retriever, query_ids=query_ids,
                    relevant_per_query=rel_per_q, mode_config=cfg, k_list=EVALUATION.K_LIST,
                )
            except Exception as exc:
                message = f'{name.strip()}: {exc}. Dừng đánh giá, chưa ghi báo cáo mới.'
                if args.verbose:
                    raise RuntimeError(message) from exc
                parser.exit(1, message + '\n')
            rows.append(row)
            print(f'[{idx}/{len(methods)}] {name.strip()}  '
                  f'Recall@{main_k}={row[f"Recall@{main_k}"]:.4f}  '
                  f'mAP@{main_k}={row[f"mAP@{main_k}"]:.4f}', flush=True)

    metrics_df = pd.DataFrame(rows)
    float_cols = metrics_df.select_dtypes(include=[np.floating, float]).columns
    metrics_df[float_cols] = metrics_df[float_cols].round(4)
    metrics_df.to_csv(metrics_csv_path, index=False, encoding='utf-8')
    metrics_dict = {'gt_strategy': gt_strategy, 'k_list': list(EVALUATION.K_LIST), 'main_k': EVALUATION.MAIN_K, 'n_queries_total': len(query_ids), 'created_at': pd.Timestamp.utcnow().isoformat(), 'rows': metrics_df.to_dict(orient='records')}
    with open(metrics_json_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_dict, f, ensure_ascii=False, indent=2)
    charts = _draw_charts(metrics_df, bar_chart_path, recall_curve_path)
    if args.verbose:
        _print_table(metrics_df)
    print(f'Báo cáo: {metrics_csv_path} và {metrics_json_path.name}')
    if charts:
        print('Biểu đồ: ' + ', '.join(str(p.relative_to(outdir)) for p in charts))


if __name__ == '__main__':
    main()
