from __future__ import annotations
import sys
import pickle
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
import _bootstrap_env
import numpy as np
import pandas as pd
from config import PATHS, IMAGE_MODELS, TEXT_MODELS, RETRIEVAL, CATEGORIES, EVALUATION, ERROR_ANALYSIS, DEVICE
REPORTS_ERROR_CASES_DIR = PATHS.REPORTS_DIR / 'error_cases'
REPORTS_ERROR_ANALYSIS_MD = PATHS.ERROR_ANALYSIS_MD
ANALYSIS_TYPES = tuple(dict.fromkeys((*ERROR_ANALYSIS.TYPES, 'NEEDS_REVIEW')))

def recall_at_k(ranked_ids: List[Any], relevant_ids: List[Any], k: int) -> float:
    if not relevant_ids:
        return 0.0
    rel_set = set((str(r) for r in relevant_ids))
    top_k_ids = [str(x) for x in ranked_ids[:k]]
    hit = sum((1 for rid in top_k_ids if rid in rel_set))
    return hit / len(rel_set)

def precision_at_k(ranked_ids: List[Any], relevant_ids: List[Any], k: int) -> float:
    if k <= 0:
        return 0.0
    rel_set = set((str(r) for r in relevant_ids))
    top_k_ids = [str(x) for x in ranked_ids[:k]]
    hit = sum((1 for rid in top_k_ids if rid in rel_set))
    return hit / min(k, len(top_k_ids)) if top_k_ids else 0.0

def average_precision_at_k(ranked_ids: List[Any], relevant_ids: List[Any], k: int) -> float:
    if not relevant_ids:
        return 0.0
    rel_set = set((str(r) for r in relevant_ids))
    ranked_str = [str(x) for x in ranked_ids[:k]]
    hits = 0.0
    sum_prec = 0.0
    for i, rid in enumerate(ranked_str):
        if rid in rel_set:
            hits += 1.0
            sum_prec += hits / (i + 1.0)
    if hits == 0:
        return 0.0
    return sum_prec / min(len(rel_set), k)

def step0_load_data() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    PATHS.ensure_all()
    REPORTS_ERROR_CASES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PATHS.DATA_PROCESSED_METADATA).reset_index(drop=True)
    df['id'] = df['id'].astype(str)
    N = len(df)
    print(f'Danh mục: {N} sản phẩm.')
    if not PATHS.DATA_PROCESSED_GROUND_TRUTH.exists():
        print(f'Không có ground_truth.pkl; lần phân tích này dùng nhãn tạm.')
        gt = _build_gt_temp_fallback(df)
    else:
        with open(PATHS.DATA_PROCESSED_GROUND_TRUTH, 'rb') as f:
            gt = pickle.load(f)
    query_ids_raw = gt.get('query_ids', [])
    rel_map_raw = gt.get('relevant_per_query', {})
    query_ids = [str(q) for q in query_ids_raw]
    relevant_per_query: Dict[str, List[str]] = {}
    for q, rels in rel_map_raw.items():
        relevant_per_query[str(q)] = [str(r) for r in rels]
    gt['query_ids'] = query_ids
    gt['relevant_per_query'] = relevant_per_query
    print(f'Tập đối chiếu: {len(query_ids)} truy vấn.')
    return (df, gt)

def _build_gt_temp_fallback(df: pd.DataFrame) -> Dict[str, Any]:
    from sklearn.model_selection import train_test_split
    N = len(df)
    stratify = df.category if df.category.nunique() > 1 else None
    q_idx, _ = train_test_split(np.arange(N), test_size=1 - EVALUATION.QUERY_SET_RATIO, random_state=EVALUATION.RANDOM_SEED, stratify=stratify)
    query_ids = df.iloc[q_idx]['id'].tolist()
    attributes = EVALUATION.GT_ATTRIBUTES
    rel_per_query: Dict[str, List[str]] = {}
    for q_pos, qi in enumerate(q_idx):
        qrow = df.iloc[qi]
        q_cat = qrow.category
        rels = []
        for i, r in df.iterrows():
            if i == qi:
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
                rels.append(r.id)
        rel_per_query[str(qrow.id)] = [str(x) for x in rels]
    return {'query_ids': [str(x) for x in query_ids], 'relevant_per_query': rel_per_query, 'strategy': 'fallback_rule_based', 'num_products_total': N}

def _find_df_row(df: pd.DataFrame, qid: str) -> Optional[pd.Series]:
    mask = df['id'].astype(str) == str(qid)
    if mask.any():
        return df[mask].iloc[0]
    try:
        mask2 = df['id'] == int(qid)
        if mask2.any():
            return df[mask2].iloc[0]
    except Exception:
        pass
    return None

def step1_compute_ap_per_method(df: pd.DataFrame, gt: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    from src.retrieval import Retriever
    query_ids: List[str] = gt['query_ids']
    rel_per_query: Dict[str, List[str]] = gt['relevant_per_query']
    MAIN_K = EVALUATION.MAIN_K
    top_k_for_rank = max(2 * MAIN_K, 20)
    retriever = Retriever(lazy=True, verbose=False)
    retriever.load_metadata()
    retriever.load_index_mapping()
    methods = ['effnet', 'resnet', 'sbert', 'clip_multimodal']
    results: Dict[str, Dict[str, float]] = {m: {} for m in methods}
    print(f'Tính AP@{MAIN_K} theo từng truy vấn cho 4 phương pháp.')
    for qi, qid in enumerate(query_ids):
        if (qi + 1) % 20 == 0 or qi == len(query_ids) - 1:
            print(f'  Truy vấn {qi + 1}/{len(query_ids)}')
        qrow = _find_df_row(df, qid)
        if qrow is None:
            continue
        img_path = qrow.get('image_path', '')
        text_query = f"{qrow.get('product_name', '')} {qrow.get('description', '')}"
        relevant_ids = rel_per_query.get(qid, [])
        for method in methods:
            try:
                if method in ('effnet', 'resnet'):
                    ranked = retriever.search_by_image(img_path, model=method, top_k=top_k_for_rank)
                elif method == 'sbert':
                    ranked = retriever.search_by_text(text_query, model='sbert', top_k=top_k_for_rank)
                else:
                    ranked = retriever.search_multimodal(img_path=img_path, text=text_query, alpha=0.5, top_k=top_k_for_rank)
            except Exception as e:
                raise RuntimeError(f'Không thể đánh giá query {qid}, mô hình {method}: {e}') from e
            ranked_ids = []
            for r in ranked:
                rid = str(r.get('id', ''))
                if rid == str(qid):
                    continue
                ranked_ids.append(rid)
            ap = average_precision_at_k(ranked_ids, relevant_ids, MAIN_K)
            results[method][qid] = ap
    for m in methods:
        vals = list(results[m].values())
        print(f'  {m}: AP@{MAIN_K} trung bình = {np.mean(vals):.4f} ({len(vals)} truy vấn)')
    return results

def step2_select_error_cases(ap_per_method: Dict[str, Dict[str, float]], gt: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    query_ids: List[str] = gt['query_ids']
    methods = list(ap_per_method.keys())
    q_mean_ap: Dict[str, float] = {}
    for qid in query_ids:
        vals = []
        for m in methods:
            if qid in ap_per_method[m]:
                vals.append(ap_per_method[m][qid])
        q_mean_ap[qid] = float(np.mean(vals)) if vals else 0.0
    sorted_q = sorted(q_mean_ap.items(), key=lambda kv: kv[1])
    num_err = ERROR_ANALYSIS.NUM_CASES
    error_qids = [q for q, _ in sorted_q[:num_err]]
    success_qids = [q for q, _ in sorted_q[-5:]] if len(sorted_q) >= 5 else []
    print(f'Chọn {len(error_qids)} truy vấn có AP trung bình thấp nhất.')
    if error_qids:
        print(f'  Khoảng AP: {q_mean_ap[error_qids[0]]:.4f} – {q_mean_ap[error_qids[-1]]:.4f}.')
    print(f'  {len(success_qids)} truy vấn điểm cao dùng để đối chiếu.')
    return (error_qids, success_qids)

def step3_build_error_cases(df: pd.DataFrame, gt: Dict[str, Any], error_qids: List[str]) -> Tuple[List[Dict[str, Any]], Dict[str, List[float]]]:
    from src.retrieval import Retriever
    rel_per_query: Dict[str, List[str]] = gt['relevant_per_query']
    retriever = Retriever(lazy=True, verbose=False)
    retriever.load_metadata()
    retriever.load_index_mapping()
    alpha_values = list(ERROR_ANALYSIS.ALPHA_TUNE_VALUES)
    alpha_best_counts: Dict[str, List[float]] = {str(a): [] for a in alpha_values}
    error_cases: List[Dict[str, Any]] = []
    print(f'Xem chi tiết {len(error_qids)} truy vấn điểm thấp.')
    for ci, qid in enumerate(error_qids):
        if (ci + 1) % 5 == 0 or ci == len(error_qids) - 1:
            print(f'  Trường hợp {ci + 1}/{len(error_qids)}')
        qrow = _find_df_row(df, qid)
        if qrow is None:
            continue
        img_path = qrow.get('image_path', '')
        text_query = f"{qrow.get('product_name', '')} {qrow.get('description', '')}"
        relevant_ids = rel_per_query.get(qid, [])
        q_cat = str(qrow.get('category', 'other'))
        q_color = str(qrow.get('color', ''))
        q_material = str(qrow.get('material', ''))
        q_style = str(qrow.get('style', ''))
        ranking: Dict[str, List[Dict[str, Any]]] = {}
        ap_10: Dict[str, float] = {}
        for method in ('effnet', 'resnet', 'sbert'):
            try:
                if method in ('effnet', 'resnet'):
                    r = retriever.search_by_image(img_path, model=method, top_k=20)
                else:
                    r = retriever.search_by_text(text_query, model='sbert', top_k=20)
            except Exception as exc:
                raise RuntimeError(f'Không thể phân tích query {qid}, mô hình {method}: {exc}') from exc
            ranked_ids = []
            filtered = []
            for item in r:
                rid = str(item.get('id', ''))
                if rid == str(qid):
                    continue
                ranked_ids.append(rid)
                filtered.append(item)
                if len(filtered) >= 10:
                    break
            ranking[method] = filtered[:10]
            ap_10[method] = average_precision_at_k(ranked_ids, relevant_ids, 10)
        try:
            r_clip_05 = retriever.search_multimodal(img_path=img_path, text=text_query, alpha=0.5, top_k=20)
        except Exception as exc:
            raise RuntimeError(f'Không thể phân tích query {qid}, CLIP alpha=0.5: {exc}') from exc
        ranked_ids_05 = []
        filtered_05 = []
        for item in r_clip_05:
            rid = str(item.get('id', ''))
            if rid == str(qid):
                continue
            ranked_ids_05.append(rid)
            filtered_05.append(item)
            if len(filtered_05) >= 10:
                break
        ranking['clip_0.5'] = filtered_05[:10]
        ap_clip_05 = average_precision_at_k(ranked_ids_05, relevant_ids, 10)
        ap_10['clip_0.5'] = ap_clip_05
        alpha_ap_map: Dict[float, float] = {}
        alpha_rankings: Dict[float, List[Dict[str, Any]]] = {}
        for a in alpha_values:
            try:
                ra = retriever.search_multimodal(img_path=img_path, text=text_query, alpha=a, top_k=20)
            except Exception as exc:
                raise RuntimeError(f'Không thể phân tích query {qid}, CLIP alpha={a}: {exc}') from exc
            rids_a = []
            filt_a = []
            for item in ra:
                rid = str(item.get('id', ''))
                if rid == str(qid):
                    continue
                rids_a.append(rid)
                filt_a.append(item)
                if len(filt_a) >= 10:
                    break
            alpha_rankings[a] = filt_a[:10]
            ap_a = average_precision_at_k(rids_a, relevant_ids, 10)
            alpha_ap_map[a] = ap_a
        best_alpha = 0.5
        best_ap = -1.0
        for a, ap_val in alpha_ap_map.items():
            if ap_val > best_ap:
                best_ap = ap_val
                best_alpha = a
        delta_alpha_ap = best_ap - ap_clip_05
        alpha_best_counts[str(best_alpha)].append(best_ap)
        ap_res = ap_10.get('resnet', 0.0)
        ap_sb = ap_10.get('sbert', 0.0)
        N_total = len(df)
        rel_count = len(relevant_ids)
        failure_type, classification_reason = _classify_failure_type(relevant_ids=relevant_ids, resnet_top=ranking.get('resnet', [])[:3], clip_top=filtered_05[:3], qrow=qrow, ap_resnet=ap_res, ap_sbert=ap_sb, ap_clip_best=best_ap, ap_clip_05=ap_clip_05, N_total=N_total, gt=gt)
        top1_per_method: Dict[str, Tuple[Any, float, str]] = {}
        for m in ('effnet', 'resnet', 'sbert', 'clip_0.5'):
            rlist = ranking.get(m, [])
            if rlist:
                r0 = rlist[0]
                top1_per_method[m] = (r0.get('id', ''), float(r0.get('similarity', 0.0)), str(r0.get('category', '')))
            else:
                top1_per_method[m] = ('', 0.0, '')
        notes = _generate_case_notes(failure_type=failure_type, qrow=qrow, ap_10=ap_10, best_alpha=best_alpha, delta_alpha_ap=delta_alpha_ap, relevant_count=rel_count, classification_reason=classification_reason)
        case = {'case_id': ci, 'query_id': qid, 'query_category': q_cat, 'query_color': q_color, 'query_material': q_material, 'query_style': q_style, 'ap_scores_per_method': ap_10, 'best_alpha': best_alpha, 'delta_alpha_ap': delta_alpha_ap, 'failure_type': failure_type, 'ranking': ranking, 'top1_per_method': top1_per_method, 'relevant_sample_ids': list(relevant_ids)[:5], 'relevant_ids_full': list(relevant_ids), 'notes': notes, 'query_image_path': img_path, 'query_text': text_query}
        case['classification_reason'] = classification_reason
        error_cases.append(case)
    return (error_cases, alpha_best_counts)

def _count_matching_attrs(r: Dict[str, Any], qrow: pd.Series, attributes=None) -> int:
    """Use the ground-truth attribute rule; category is a separate condition."""
    if attributes is None:
        attributes = EVALUATION.GT_ATTRIBUTES
    cnt = 0
    for attr in dict.fromkeys(attributes):
        if attr == 'category':
            continue
        rv = str(r.get(attr, '')).strip().lower()
        qv = str(qrow.get(attr, '')).strip().lower()
        if qv and rv and (qv == rv):
            cnt += 1
    return cnt

def _classify_failure_type(relevant_ids: List[str], resnet_top: List[Dict[str, Any]], clip_top: List[Dict[str, Any]], qrow: pd.Series, ap_resnet: float, ap_sbert: float, ap_clip_best: float, ap_clip_05: float, N_total: int, gt: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """Return a suggested diagnosis and evidence, not a confirmed root cause."""
    rel_set = set((str(x) for x in relevant_ids))
    if not rel_set:
        return ('NEEDS_REVIEW', 'Ground truth không có relevant cho query này. AP=0 chưa đủ để kết luận mô hình hoặc nhãn sai.')

    # Human labels need independent inspection, not reclassification by a rule.
    gt_info = gt or {}
    strategy = str(gt_info.get('strategy', '')).lower()
    rule_based = strategy.startswith(('rule_based', 'fallback_rule_based'))
    if rule_based:
        attributes = tuple(gt_info.get('gt_attributes', EVALUATION.GT_ATTRIBUTES))
        threshold = int(gt_info.get('match_min_count', EVALUATION.GT_MATCH_MIN_COUNT))
        q_category = str(qrow.get('category', '')).strip().lower()
        q_id = str(qrow.get('id', ''))
        seen_ids = set()
        missing_ids = []
        for r in list(resnet_top[:3]) + list(clip_top[:3]):
            rid = str(r.get('id', '')).strip()
            if not rid or rid == q_id or rid in seen_ids:
                continue
            seen_ids.add(rid)
            same_category = bool(q_category) and str(r.get('category', '')).strip().lower() == q_category
            if same_category and _count_matching_attrs(r, qrow, attributes) >= threshold and rid not in rel_set:
                missing_ids.append(rid)
        if len(missing_ids) >= 2:
            reason = (f'Có {len(missing_ids)} ID khác nhau trong top-3 ResNet/CLIP cùng category, '
                      f'khớp ít nhất {threshold} thuộc tính theo quy tắc GT đã lưu, nhưng không nằm trong relevant: '
                      + ', '.join(missing_ids) + '. Cần đối chiếu phiên bản metadata và ground truth.')
            return ('GROUND_TRUTH_FLAW', reason)
        if missing_ids:
            return ('NEEDS_REVIEW', f'Có một ID thỏa quy tắc GT nhưng không nằm trong relevant: {missing_ids[0]}. Cần kiểm tra riêng; ID lặp giữa các mô hình chỉ được đếm một lần.')

    if len(rel_set) > max(N_total // 2, 10):
        return ('NEEDS_REVIEW', f'Tập relevant có {len(rel_set)}/{N_total} sản phẩm. Số lượng lớn cần kiểm tra nhưng tự nó không chứng minh ground truth sai.')
    if not all(np.isfinite(x) for x in (ap_resnet, ap_sbert, ap_clip_best, ap_clip_05)):
        return ('NEEDS_REVIEW', 'Có điểm AP không hợp lệ; cần kiểm tra quá trình đánh giá trước khi suy luận nguyên nhân.')
    if ap_resnet > 0.3 and ap_sbert < 0.15 and (ap_resnet - ap_sbert > 0.2):
        return ('TEXT_METADATA_FAILURE', f'AP ResNet={ap_resnet:.3f}, SBERT={ap_sbert:.3f}; chênh lệch >0.2 và SBERT<0.15. Đây là dấu hiệu cần kiểm tra nhánh văn bản, chưa xác nhận metadata sai.')
    if ap_sbert > 0.3 and ap_resnet < 0.15 and (ap_sbert - ap_resnet > 0.2):
        return ('IMAGE_EMBEDDING_FAILURE', f'AP SBERT={ap_sbert:.3f}, ResNet={ap_resnet:.3f}; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.')
    if ap_clip_best - ap_clip_05 > 0.1:
        return ('FUSION_ALPHA', f'Thay alpha làm AP tăng từ {ap_clip_05:.3f} lên {ap_clip_best:.3f} (>0.1) trên chính query này. Cần tập kiểm định riêng để chọn alpha chung.')
    return ('NEEDS_REVIEW', 'Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.')

def _generate_case_notes(failure_type: str, qrow: pd.Series, ap_10: Dict[str, float], best_alpha: float, delta_alpha_ap: float, relevant_count: int, classification_reason: str = '') -> List[str]:
    notes: List[str] = []
    ap_res = ap_10.get('resnet', 0.0)
    ap_sb = ap_10.get('sbert', 0.0)
    ap_c = ap_10.get('clip_0.5', 0.0)
    ap_s = ap_10.get('effnet', 0.0)
    notes.append(f'Số relevant theo ground truth: {relevant_count} item')
    notes.append(f'AP@10 - EfficientNet-B0: {ap_s:.3f}, ResNet: {ap_res:.3f}, SBERT: {ap_sb:.3f}, CLIP(0.5): {ap_c:.3f}')
    notes.append(f'Nhãn gợi ý: {failure_type}. Phân loại tự động cần được kiểm tra thủ công.')
    if classification_reason:
        notes.append(f'Lý do: {classification_reason}')
    notes.append(f'Alpha có AP cao nhất trong các giá trị đã thử: {best_alpha}; mức tăng so với 0.5: {delta_alpha_ap:+.3f}.')
    notes.append('Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.')
    notes.append(f"Query thuộc tính: cat={qrow.get('category', '')}, color={qrow.get('color', '')}, material={qrow.get('material', '')}, style={qrow.get('style', '')}")
    return notes

def _archive_previous_case_figures() -> None:
    """Keep old generated figures out of the current run, without deleting them."""
    previous = []
    suffixes = tuple('_' + name.lower() + '.png' for name in ANALYSIS_TYPES)
    for path in REPORTS_ERROR_CASES_DIR.glob('error_case_*.png'):
        tail = path.name[len('error_case_'):]
        number = tail.split('_', 1)[0]
        if path.is_file() and number.isdigit() and tail[len(number):] in suffixes:
            previous.append(path)
    if previous:
        archive = PATHS.REPORTS_DIR / 'error_cases_archive' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        archive.mkdir(parents=True, exist_ok=False)
        for path in previous:
            path.rename(archive / path.name)
        print(f'Đã chuyển {len(previous)} ảnh của lần trước vào {archive}.')

def step4_generate_error_figures(error_cases: List[Dict[str, Any]]) -> int:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    _archive_previous_case_figures()
    saved_count = 0
    print(f'Đang vẽ ảnh minh họa cho {len(error_cases)} truy vấn.')
    for case in error_cases:
        idx = case['case_id']
        ft = case['failure_type']
        fig_path = REPORTS_ERROR_CASES_DIR / f'error_case_{idx:02d}_{ft.lower()}.png'
        try:
            fig = plt.figure(figsize=(14, 9))
            gs = fig.add_gridspec(2, 6, hspace=0.35, wspace=0.25)
            qimg_path = case['query_image_path']
            rel_set = set((str(x) for x in case['relevant_ids_full']))
            ax_q = fig.add_subplot(gs[0, 0])
            try:
                im = Image.open(qimg_path).convert('RGB')
                ax_q.imshow(im)
            except Exception:
                ax_q.text(0.5, 0.5, 'Không thể đọc ảnh query', ha='center', va='center', fontsize=9)
            title_color = 'red'
            ax_q.set_title(f"Query #{idx}\nid={case['query_id']}", color=title_color, fontsize=9, fontweight='bold')
            ax_q.set_xlabel(f"cat={case['query_category']}, type={ft}", fontsize=8)
            ax_q.set_xticks([])
            ax_q.set_yticks([])
            resnet_ranking = case['ranking'].get('resnet', [])
            for i in range(5):
                ax = fig.add_subplot(gs[0, i + 1])
                if i < len(resnet_ranking):
                    r = resnet_ranking[i]
                    rid = str(r.get('id', ''))
                    is_rel = rid in rel_set
                    img_p = r.get('image_path', '')
                    try:
                        im2 = Image.open(img_p).convert('RGB')
                        ax.imshow(im2)
                    except Exception:
                        ax.text(0.5, 0.5, 'Ảnh lỗi', ha='center', va='center', fontsize=8)
                    color = 'green' if is_rel else 'red'
                    ax.set_title(f'ResNet #{i + 1} | id={rid}', color=color, fontsize=8)
                    sim = float(r.get('similarity', 0.0))
                    cat = str(r.get('category', ''))
                    ax.set_xlabel(f'sim={sim:.2f} {cat}', fontsize=7)
                ax.set_xticks([])
                ax.set_yticks([])
            ax_txt = fig.add_subplot(gs[1, 0])
            ax_txt.clear()
            ax_txt.set_frame_on(False)
            ax_txt.set_xticks([])
            ax_txt.set_yticks([])
            ap_map = case['ap_scores_per_method']
            summary_lines = [f'NHÃN GỢI Ý: {ft}', '', f"AP@10 effnet   : {ap_map.get('effnet', 0):.3f}", f"AP@10 resnet   : {ap_map.get('resnet', 0):.3f}", f"AP@10 sbert    : {ap_map.get('sbert', 0):.3f}", f"AP@10 clip 0.5 : {ap_map.get('clip_0.5', 0):.3f}", '', f"Best alpha : {case['best_alpha']}", f"ΔAP alpha  : {case['delta_alpha_ap']:+.3f}", '', f"Số relevant: {len(case['relevant_ids_full'])}", '', f"Màu query  : {case['query_color']}", f"Material*  : {case['query_material']}", f"Phong cách : {case['query_style']}", '', '*Theo metadata', 'Lý do: xem error_analysis.md']
            text_content = '\n'.join(summary_lines)
            ax_txt.text(0.02, 0.98, text_content, ha='left', va='top', fontsize=7.5, linespacing=1.35, family='DejaVu Sans', transform=ax_txt.transAxes)
            sbert_ranking = case['ranking'].get('sbert', [])
            for i in range(5):
                ax = fig.add_subplot(gs[1, i + 1])
                if i < len(sbert_ranking):
                    r = sbert_ranking[i]
                    rid = str(r.get('id', ''))
                    is_rel = rid in rel_set
                    img_p = r.get('image_path', '')
                    try:
                        im3 = Image.open(img_p).convert('RGB')
                        ax.imshow(im3)
                    except Exception:
                        ax.text(0.5, 0.5, 'Ảnh lỗi', ha='center', va='center', fontsize=8)
                    color = 'green' if is_rel else 'red'
                    ax.set_title(f'SBERT #{i + 1} | id={rid}', color=color, fontsize=8)
                    sim = float(r.get('similarity', 0.0))
                    cat = str(r.get('category', ''))
                    ax.set_xlabel(f'sim={sim:.2f} {cat}', fontsize=7)
                ax.set_xticks([])
                ax.set_yticks([])
            fig.suptitle(f'Trường hợp #{idx}: Nhãn gợi ý = {ft}', fontsize=13, fontweight='bold', y=0.995)
            fig.savefig(fig_path, dpi=100, bbox_inches='tight')
            plt.close('all')
            saved_count += 1
        except Exception as exc:
            print(f'Không tạo được ảnh cho truy vấn {case.get("query_id", "")}: {exc}')
            try:
                plt.close('all')
            except Exception:
                pass
            continue
    print(f'Đã lưu {saved_count}/{len(error_cases)} ảnh vào {REPORTS_ERROR_CASES_DIR}.')
    return saved_count

def step5_alpha_distribution_chart(alpha_best_counts: Dict[str, List[float]]) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    alpha_values = list(ERROR_ANALYSIS.ALPHA_TUNE_VALUES)
    counts = [len(alpha_best_counts.get(str(a), [])) for a in alpha_values]
    out_path = PATHS.REPORTS_FIGURES_DIR / 'alpha_tuning_distribution.png'
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([f'α={a:.1f}' for a in alpha_values], counts, color=['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2', '#B279A2', '#FF9DA6'], edgecolor='black', linewidth=0.6)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, str(c), ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_title('Phân bố alpha tốt nhất trên tập lỗi', fontsize=13, fontweight='bold')
    ax.set_xlabel('Giá trị alpha (0 = 100% ảnh, 1 = 100% text)', fontsize=10)
    ax.set_ylabel('Số lượng query', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'Biểu đồ hệ số alpha: {out_path}')

def step6_error_type_pie_chart(error_cases: List[Dict[str, Any]]) -> Dict[str, int]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    counts = Counter(c['failure_type'] for c in error_cases)
    for label in ANALYSIS_TYPES:
        counts.setdefault(label, 0)
    labels = [label for label, count in counts.items() if count > 0]
    colors = {'IMAGE_EMBEDDING_FAILURE': '#E45756', 'TEXT_METADATA_FAILURE': '#F58518',
              'FUSION_ALPHA': '#4C78A8', 'GROUND_TRUTH_FLAW': '#54A24B', 'NEEDS_REVIEW': '#999999'}
    fig, ax = plt.subplots(figsize=(8, 7))
    if labels:
        wedges, _, autotexts = ax.pie(
            [counts[label] for label in labels],
            colors=[colors.get(label, '#999999') for label in labels],
            autopct='%1.1f%%', startangle=90,
            wedgeprops={'linewidth': 1.2, 'edgecolor': 'white'})
        for text in autotexts:
            text.set_fontweight('bold')
            text.set_color('white')
        ax.legend(wedges, [f'{label}: {counts[label]}' for label in labels],
                  loc='lower center', bbox_to_anchor=(0.5, -0.13), fontsize=9)
    else:
        ax.text(0.5, 0.5, 'Không có trường hợp để phân loại', ha='center', transform=ax.transAxes)
    ax.set_title(f'Nhãn gợi ý cho {len(error_cases)} trường hợp cần kiểm tra', fontsize=12)
    ax.axis('equal')
    fig.tight_layout()
    out_path = PATHS.REPORTS_FIGURES_DIR / 'error_type_distribution.png'
    fig.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'Biểu đồ nhãn gợi ý: {out_path}')
    return dict(counts)

def step7_write_report(error_cases: List[Dict[str, Any]], type_counts: Dict[str, int], saved_figures: int) -> None:
    total = len(error_cases)
    descriptions = {
        'GROUND_TRUTH_FLAW': 'Dấu hiệu không nhất quán giữa quy tắc GT đã lưu và tập relevant: ít nhất hai ID khác nhau thỏa quy tắc nhưng bị bỏ ngoài tập relevant. Chỉ kiểm tra điều này với GT rule-based.',
        'IMAGE_EMBEDDING_FAILURE': 'ResNet AP<0.15, SBERT AP>0.3 và chênh lệch>0.2: gợi ý xem lại nhánh ảnh. Chênh lệch điểm không chứng minh nguyên nhân là ánh sáng, góc chụp hay mô hình.',
        'TEXT_METADATA_FAILURE': 'SBERT AP<0.15, ResNet AP>0.3 và chênh lệch>0.2: gợi ý xem lại nhánh văn bản. Cần kiểm tra truy vấn, xử lý từ và metadata để xác định nguyên nhân.',
        'FUSION_ALPHA': 'Trong các alpha đã thử, AP tốt nhất tăng hơn 0.1 so với alpha=0.5 trên query đang xét. Kết quả này chưa phải alpha tối ưu trên dữ liệu mới.',
        'NEEDS_REVIEW': 'Chưa đủ bằng chứng xác định nguyên nhân; gồm query không có relevant, tập relevant rất lớn, một ID có dấu hiệu bị GT bỏ sót, hoặc điểm chưa đạt điều kiện chẩn đoán.',
    }
    md = [
        '# Phân tích lỗi hệ thống gợi ý thời trang đa phương thức', '',
        '## 1. Tổng quan', '',
        f'- Số trường hợp có AP trung bình thấp được chọn: **{total}**.',
        f'- Số ảnh minh họa tạo được: **{saved_figures}/{total}**.',
        '- Đối chiếu EfficientNet-B0, ResNet50, SBERT và CLIP multimodal (alpha=0.5).',
        '- Nhãn bên dưới là gợi ý từ quy tắc tự động, cần người kiểm tra xác nhận nguyên nhân.',
        '- Ground truth rule-based dùng category làm điều kiện riêng; chỉ đếm các thuộc tính được lưu trong ground_truth.pkl (mặc định color, material, style). Một ID xuất hiện ở nhiều mô hình chỉ được đếm một lần khi kiểm tra GT bỏ sót.',
        '- Material được đọc từ metadata; các giá trị cũ có thể được sinh tự động và không phải chất liệu đã được xác minh.',
        '- Script 07 dùng tên và mô tả làm truy vấn; script 06 còn bổ sung thuộc tính. Script 07 hiện tính cả query có relevant rỗng với AP=0, còn script 06 bỏ qua. Vì vậy hai điểm trung bình không so trực tiếp với nhau.',
        '', '## 2. Phân bố nhãn gợi ý', '',
        '| Nhãn | Số lượng | Tỷ lệ |', '|---|---:|---:|',
    ]
    for label in ANALYSIS_TYPES:
        count = type_counts.get(label, 0)
        pct = 100 * count / total if total else 0.0
        md.append(f'| {label} | {count} | {pct:.1f}% |')
    md += ['', '![Phân bố nhãn](./figures/error_type_distribution.png)', '',
           '## 3. Cách đọc nhãn', '']
    for label in ANALYSIS_TYPES:
        md += [f'- **{label}**: {descriptions.get(label, "Nhãn tùy chỉnh; cần kiểm tra quy tắc tương ứng.")}']
    md += ['', 'Nếu đồng thời có nhiều dấu hiệu, chương trình kiểm tra GT trước, sau đó chênh lệch ảnh/văn bản, rồi alpha. Một nhãn không loại trừ các nguyên nhân khác.', '',
           '![Alpha thử nghiệm](./figures/alpha_tuning_distribution.png)', '',
           '## 4. Chi tiết từng query', '']
    for case in error_cases:
        label = case['failure_type']
        index = case['case_id']
        md += [f"### Trường hợp #{index} — query `{case['query_id']}`", '',
               f'**Nhãn gợi ý: {label}**', '']
        md += ['- ' + note for note in case['notes']]
        md += ['', 'ID trong top-5 để đối chiếu:', '']
        for method in ('effnet', 'resnet', 'sbert', 'clip_0.5'):
            ids = ', '.join(str(r.get('id', '')) for r in case['ranking'].get(method, [])[:5]) or '(không có kết quả)'
            md.append(f'- {method}: {ids}')
        filename = f'error_case_{index:02d}_{label.lower()}.png'
        if (REPORTS_ERROR_CASES_DIR / filename).is_file():
            md += ['', f'![Query {case["query_id"]}](./error_cases/{filename})']
        md.append('')
    md += ['## 5. Bước kiểm tra tiếp theo', '',
           '- Đối chiếu ảnh và ID của từng query với lý do được ghi ở trên.',
           '- Với GROUND_TRUTH_FLAW, kiểm tra phiên bản metadata và quy tắc trong ground_truth.pkl; với NEEDS_REVIEW, bổ sung nhận xét thủ công trước khi kết luận nguyên nhân.',
           '- Khi so sánh các mô hình, ghi rõ kết quả gồm cả quy tắc xếp hạng và tiêu chí tạo nhãn. Nhãn dựa trên thuộc tính không đánh giá đầy đủ độ giống nhau về hình dáng.',
           '- Chọn alpha chung trên tập kiểm định riêng; thử nhiều alpha trên các ca lỗi chỉ giúp phân tích độ nhạy.',
           '', 'Các ảnh của lần chạy trước được giữ trong reports/error_cases_archive/ để tránh nhầm với ảnh hiện tại.', '']
    REPORTS_ERROR_ANALYSIS_MD.write_text('\n'.join(md), encoding='utf-8')
    print(f'Báo cáo: {REPORTS_ERROR_ANALYSIS_MD}')

def main() -> None:
    print(f'Phân tích {ERROR_ANALYSIS.NUM_CASES} truy vấn có AP@{EVALUATION.MAIN_K} thấp. '
          f'Các giá trị alpha: {", ".join(map(str, ERROR_ANALYSIS.ALPHA_TUNE_VALUES))}.')
    df, gt = step0_load_data()
    ap_per_method = step1_compute_ap_per_method(df, gt)
    error_qids, success_qids = step2_select_error_cases(ap_per_method, gt)
    error_cases, alpha_best_counts = step3_build_error_cases(df, gt, error_qids)
    saved_figures = step4_generate_error_figures(error_cases)
    step5_alpha_distribution_chart(alpha_best_counts)
    type_counts = step6_error_type_pie_chart(error_cases)
    step7_write_report(error_cases, type_counts, saved_figures)
    print('Phân bố nhãn gợi ý: ' + ', '.join(f'{name}: {count}' for name, count in type_counts.items()))


if __name__ == '__main__':
    main()
