from __future__ import annotations
import argparse, pickle, sys
from pathlib import Path
SCRIPT_DIR_TMP = Path(__file__).resolve().parent
PROJECT_ROOT_TMP = SCRIPT_DIR_TMP.parent
if str(PROJECT_ROOT_TMP) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_TMP))
import _bootstrap_env
import numpy as np
import pandas as pd
from config import PATHS, DEVICE
from src.dataset_adaptor import MetadataGenerator, is_embedding_stale

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Trích xuất tất cả embeddings (ảnh + text) cho dataset')
    parser.add_argument('--type', type=str, choices=['image', 'text', 'all'], default='all', help='Loại embedding cần trích xuất (default: all)')
    parser.add_argument('--skip-existing', action='store_true', default=False, help='Bỏ qua nếu file npy đã tồn tại và không stale (default: False)')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size cho embedding (default: 32)')
    return parser.parse_args()

def _safe_str(val) -> str:
    if pd.isna(val) or val is None:
        return ''
    return str(val).strip()

def main() -> None:
    args = parse_args()
    PATHS.ensure_all()
    saved = skipped = 0
    print(f'Trích xuất vector: {args.type}, thiết bị {DEVICE}, batch {args.batch_size}.')
    meta_path = PATHS.DATA_PROCESSED_METADATA
    if not meta_path.exists():
        raise FileNotFoundError(f'Không tìm thấy metadata.csv tại {meta_path}. Vui lòng chạy scripts/01_prepare_dataset.py trước.')
    df = pd.read_csv(meta_path, dtype=str).fillna('')
    N = len(df)
    print(f'Danh mục: {N} sản phẩm.')
    image_paths = [Path(p) for p in df['image_path'].tolist()]
    product_ids = df['id'].tolist()
    try:
        rows = df.to_dict(orient='records')
        corpus = MetadataGenerator.build_corpus_list(rows)
    except Exception:
        corpus = []
        for _, r in df.iterrows():
            pn = _safe_str(r.get('product_name'))
            ds = _safe_str(r.get('description'))
            cl = _safe_str(r.get('color'))
            mt = _safe_str(r.get('material'))
            st = _safe_str(r.get('style'))
            attr = ' '.join((x for x in [cl, mt, st] if x)).strip()
            corpus.append(f'{pn} [SEP] {ds} [SEP] {attr}')
        print('Dùng văn bản ghép từ tên, mô tả và thuộc tính.')
    stale = is_embedding_stale(manifest_path=PATHS.EMB_MANIFEST, metadata_csv_path=PATHS.DATA_PROCESSED_METADATA, processed_images_dir=PATHS.DATA_PROCESSED_IMAGES)
    if stale:
        print('Dữ liệu hoặc manifest đã thay đổi; các vector được yêu cầu sẽ được tạo lại.')
    if args.type in {'image', 'all'}:
        image_embedders = [('resnet50', 'resnet', PATHS.EMB_RESNET50), ('efficientnet_b0', 'effnet', PATHS.EMB_EFFNET_B0), ('clip_image', 'clip', PATHS.EMB_CLIP_IMAGE)]
        for idx, (name, cls_name, path) in enumerate(image_embedders, 1):
            print(f'Ảnh [{idx}/{len(image_embedders)}] {name}', flush=True)
            if args.skip_existing and path.exists() and not stale:
                print(f'  Dùng lại {path.name}.')
                skipped += 1
                continue
            from src.image_embedder import get_image_embedder
            embedder = get_image_embedder(cls_name)
            arr = embedder.embed_batch(image_paths, batch_size=args.batch_size, verbose=True)
            arr = arr.astype(np.float32)
            np.save(path, arr)
            print(f'  {path.name}: {arr.shape[0]} sản phẩm, {arr.shape[1]} chiều.')
            saved += 1
    if args.type in {'text', 'all'}:
        text_embedders = [('tfidf', 'tfidf', PATHS.EMB_TFIDF), ('sbert', 'sbert', PATHS.EMB_SBERT), ('clip_text', 'clip', PATHS.EMB_CLIP_TEXT)]
        for idx, (name, cls_name, path) in enumerate(text_embedders, 1):
            print(f'Văn bản [{idx}/{len(text_embedders)}] {name}', flush=True)
            if args.skip_existing and path.exists() and not stale:
                print(f'  Dùng lại {path.name}.')
                skipped += 1
                continue
            from src.text_embedder import get_text_embedder, TFIDFEmbedder
            if cls_name == 'tfidf':
                tfidf = TFIDFEmbedder()
                tfidf.fit(corpus)
                arr = tfidf.embed_batch(corpus, batch_size=args.batch_size, verbose=True)
            else:
                embedder = get_text_embedder(cls_name)
                arr = embedder.embed_batch(corpus, batch_size=args.batch_size, verbose=True)
            arr = arr.astype(np.float32)
            np.save(path, arr)
            print(f'  {path.name}: {arr.shape[0]} sản phẩm, {arr.shape[1]} chiều.')
            saved += 1
    index_data = {'product_ids': product_ids, 'image_paths': [str(p) for p in image_paths], 'n_rows': N}
    with open(PATHS.EMB_INDEX_MAPPING, 'wb') as f:
        pickle.dump(index_data, f)
    print(f'Đã ghi {saved} bộ vector, dùng lại {skipped}. '
          f'{PATHS.EMB_INDEX_MAPPING.name} có {N} sản phẩm.')

if __name__ == '__main__':
    main()
