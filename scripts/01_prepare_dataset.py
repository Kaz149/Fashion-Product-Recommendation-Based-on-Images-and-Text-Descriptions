from __future__ import annotations
import argparse
import sys
from collections import Counter
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
import _bootstrap_env
from tqdm import tqdm
from config import PATHS
from src.dataset_adaptor import DatasetLoader, MetadataGenerator, sanitize_images, save_metadata, filter_fashion_only

def _final_summary(rows: list[dict]) -> None:
    n = len(rows)
    cats = Counter((r.get('category', 'other') for r in rows))
    k = len(cats)
    top5 = cats.most_common(5)
    top_str = ', '.join((f'{c}: {cnt}' for c, cnt in top5))
    print(f'Đã lưu {n} sản phẩm thuộc {k} nhóm vào {PATHS.DATA_PROCESSED_METADATA}.')
    print(f'Các nhóm nhiều sản phẩm nhất: {top_str}.')

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Prepare fashion dataset: load -> fill metadata -> sanitize images -> save metadata.csv')
    ap.add_argument('--dataset-format', '-f', choices=['A', 'B', 'C'], default='C', help='Dataset format: A=folder-per-category, B=CSV+images, C=flat folder (auto-predict category)')
    ap.add_argument('--dataset-path', '-p', type=str, default=str(PATHS.DATA_RAW_IMAGES), help=f'Path to raw dataset (default: {PATHS.DATA_RAW_IMAGES})')
    ap.add_argument('--seed', '-s', type=int, default=42, help='Random seed for deterministic metadata generation (default: 42)')
    return ap.parse_args()

def main() -> int:
    args = parse_args()
    fmt: str = args.dataset_format
    dataset_path = Path(args.dataset_path)
    seed: int = args.seed
    print(f'Chuẩn bị dữ liệu: {dataset_path} (định dạng {fmt}, seed={seed}).')
    PATHS.ensure_all()
    loader = DatasetLoader(format=fmt, dataset_path=dataset_path)
    rows = loader.load_rows()
    print(f'Đọc được {len(rows)} dòng.')
    if not rows:
        print('Không có dữ liệu để xử lý.')
        return 0
    gen = MetadataGenerator(seed=seed)
    new_rows: list[dict] = []
    for r in tqdm(rows, desc='Bổ sung thuộc tính', unit=' dòng', ncols=80):
        new_rows.append(gen.fill_defaults(r))
    rows = new_rows
    n_before = len(rows)
    rows = filter_fashion_only(rows)
    n_after = len(rows)
    n_dropped = n_before - n_after
    if n_dropped:
        print(f'Loại {n_dropped} sản phẩm ngoài phạm vi; còn {n_after}.')
    if not rows:
        print('Không còn sản phẩm sau khi lọc. Kiểm tra nhãn loại trong dữ liệu.')
        return 1
    raw_pairs: list[tuple] = []
    for r in rows:
        raw_path = r.get('_raw_image_path') or r.get('image_path')
        if raw_path:
            raw_pairs.append((r['id'], Path(raw_path)))
    print(f'Chuẩn hóa {len(raw_pairs)} ảnh về 60 × 80 px.')
    success, failed, low_res = sanitize_images(raw_paths_with_ids=raw_pairs, dst_dir=PATHS.DATA_PROCESSED_IMAGES, size=(60, 80), min_size=60, crop_to_fill=True)
    if low_res:
        small = {str(i): f'{w}x{h}' for i, (w, h) in low_res}
        print(f'{len(low_res)} ảnh nguồn có cạnh ngắn dưới 60 px; các ảnh này có thể bị mờ.')
        print('Ví dụ: ' + ', '.join(f'{i} ({size})' for i, size in list(small.items())[:5]))
    id_to_new_path = {item_id: new_path for item_id, new_path in success}
    failed_set = set(failed)
    keep_rows: list[dict] = []
    for r in tqdm(rows, desc='Cập nhật đường dẫn ảnh', unit=' dòng', ncols=80):
        rid = r['id']
        if rid in failed_set:
            continue
        if rid in id_to_new_path:
            r['image_path'] = str(id_to_new_path[rid])
        for k in list(r.keys()):
            if k.startswith('_'):
                r.pop(k, None)
        keep_rows.append(r)
    rows = keep_rows
    print(f'Ảnh đọc được: {len(success)}; ảnh lỗi: {len(failed)}.')
    if failed:
        print(f'ID ảnh lỗi (tối đa 10): {list(failed)[:10]}')
    if not rows:
        print('Không còn sản phẩm có ảnh hợp lệ.')
        return 1
    save_metadata(rows, PATHS.DATA_PROCESSED_METADATA)
    _final_summary(rows)
    return 0
if __name__ == '__main__':
    sys.exit(main())
