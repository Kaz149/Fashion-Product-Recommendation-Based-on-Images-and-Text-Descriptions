import hashlib, pickle, warnings
from io import BytesIO
from pathlib import Path, PureWindowsPath
from typing import Iterable, Literal, Any, Optional, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from config import PATHS, TEXT_MODELS, RETRIEVAL, CATEGORIES
from src.dataset_adaptor import is_embedding_stale, write_catalog_jpeg
from src.text_embedder import get_text_embedder, TFIDFEmbedder
from PIL import Image
from src.query_matching import (
    _autocorrect_query, _expand_vn_query, parse_query_attrs, _parse_query_article_type,
    _article_type_key, audience, compatible_audience, clean,
)

_COLOR_SIMILAR: dict[str, tuple[str, ...]] = {
    'white': ('silver', 'cream', 'beige', 'ivory', 'off-white'),
    'silver': ('white', 'gray', 'cream', 'charcoal'),
    'gray': ('silver', 'charcoal', 'greige'),
    'charcoal': ('black', 'gray', 'silver'),
    'black': ('charcoal',),
    'cream': ('white', 'beige', 'ivory', 'khaki'),
    'beige': ('cream', 'khaki', 'white', 'tan'),
    'khaki': ('beige', 'olive', 'cream'),
    'red': ('maroon', 'crimson', 'coral', 'burgundy'),
    'maroon': ('red', 'crimson', 'burgundy', 'brown'),
    'coral': ('red', 'pink', 'salmon', 'peach'),
    'pink': ('coral', 'lavender', 'salmon'),
    'orange': ('coral', 'mustard', 'gold', 'rust'),
    'mustard': ('gold', 'yellow', 'orange'),
    'gold': ('mustard', 'yellow', 'bronze'),
    'yellow': ('mustard', 'gold', 'cream'),
    'green': ('olive', 'mint', 'teal', 'sage'),
    'mint': ('green', 'teal', 'sage'),
    'olive': ('green', 'khaki', 'brown'),
    'teal': ('cyan', 'green', 'blue', 'turquoise'),
    'cyan': ('teal', 'blue', 'turquoise'),
    'blue': ('navy', 'cyan', 'teal', 'denim'),
    'navy': ('blue', 'black', 'denim'),
    'purple': ('lavender', 'plum', 'violet'),
    'lavender': ('purple', 'pink', 'lilac'),
    'brown': ('maroon', 'olive', 'tan', 'bronze'),
}

def _intent_tier(row, article, garment, category, color):
    # The catalog's explicit article label takes priority over an inferred garment.
    exact_category = bool(category) and CATEGORIES.normalize(str(row.get('category', ''))) == category
    exact_article = bool(article) and _article_type_key(row.get('article_type', '')) == article
    exact_garment = bool(garment) and clean(row.get('garment_type', '')) == garment
    shade = clean(row.get('color', ''))
    color_tier = 2 if color and shade == color else int(bool(color) and shade in _COLOR_SIMILAR.get(color, ()))
    return exact_category, exact_article, exact_garment, color_tier


def _resolve_catalog_image_path(image_path: str | Path) -> Path:
    stored_path = str(image_path).strip()
    # PureWindowsPath đọc được cả đường dẫn Windows lẫn tên dùng dấu '/'.
    filename = PureWindowsPath(stored_path).name
    local_path = PATHS.DATA_PROCESSED_IMAGES / filename
    if filename and local_path.is_file():
        return local_path.resolve()
    original_path = Path(stored_path)
    if not original_path.is_absolute():
        original_path = PATHS.PROJECT_ROOT / original_path
    return original_path


# Attribute boosting is reliable on short attribute-style queries ("áo sơ mi trắng")
# but actively harmful on long descriptive text, where it overrides a strong
# semantic match with a single coincidental colour hit. Gate it on query length.
BOOST_MAX_TOKENS = 10


def _boost_allowed(text: str, enabled: bool) -> bool:
    if not enabled:
        return False
    return len(str(text or '').split()) <= BOOST_MAX_TOKENS


def get_image_embedder(model):
    from src.image_embedder import get_image_embedder as load
    return load(model)


class Retriever:

    def __init__(self, lazy=True, verbose=False):
        self.verbose = verbose
        self.metadata: Optional[pd.DataFrame] = None
        self.product_ids: Optional[List[Any]] = None
        self.image_paths: Optional[List[Path]] = None
        self._stored_image_paths: List[str] = []
        self._image_key_cache = {}
        self.embeddings: Dict[str, np.ndarray] = {}
        self._img_embedders_cache: Dict = {}
        self._txt_embedders_cache: Dict = {}
        self._nn_index_cache: Dict[str, NearestNeighbors] = {}
        if not lazy:
            self.load_all()

    def load_all(self) -> None:
        self.load_metadata()
        self.load_index_mapping()
        for name in ['resnet50', 'efficientnet_b0', 'clip_image', 'tfidf', 'sbert', 'clip_text']:
            try:
                self.get_embedding(name)
            except FileNotFoundError:
                pass

    def load_metadata(self) -> pd.DataFrame:
        if self.metadata is None:
            self.metadata = pd.read_csv(PATHS.DATA_PROCESSED_METADATA).reset_index(drop=True)
            self.metadata['image_path'] = self.metadata['image_path'].map(
                lambda path: str(_resolve_catalog_image_path(path))
            )
            if 'garment_type' not in self.metadata.columns:
                from config import match_garment
                self.metadata['garment_type'] = self.metadata.apply(
                    lambda row: CATEGORIES.normalize_garment(
                        match_garment(f"{row.get('product_name', '')} {row.get('description', '')}"),
                        row.get('category', ''),
                    ), axis=1,
                )
            else:
                self.metadata['garment_type'] = self.metadata.apply(
                    lambda row: CATEGORIES.normalize_garment(row.get('garment_type', ''), row.get('category', '')),
                    axis=1,
                )
        return self.metadata

    def load_index_mapping(self):
        if self.product_ids is None:
            with open(PATHS.EMB_INDEX_MAPPING, 'rb') as f:
                m = pickle.load(f)
            self.product_ids = m['product_ids']
            self._stored_image_paths = [str(p) for p in m['image_paths']]
            self.image_paths = [_resolve_catalog_image_path(p) for p in m['image_paths']]
        return (self.product_ids, self.image_paths)

    @staticmethod
    def resolve_image_path(image_path: str | Path) -> Path:
        return _resolve_catalog_image_path(image_path)

    def _lazy_warn_stale(self):
        if is_embedding_stale(PATHS.EMB_MANIFEST, PATHS.DATA_PROCESSED_METADATA, PATHS.DATA_PROCESSED_IMAGES):
            if self.verbose:
                warnings.warn('Embeddings stale - dataset changed. Run rebuild_all.py', UserWarning)

    def get_embedding(self, name: Literal['resnet50', 'efficientnet_b0', 'clip_image', 'tfidf', 'sbert', 'clip_text']) -> np.ndarray:
        if name not in self.embeddings:
            attr_map = {'resnet50': 'EMB_RESNET50', 'efficientnet_b0': 'EMB_EFFNET_B0', 'clip_image': 'EMB_CLIP_IMAGE', 'tfidf': 'EMB_TFIDF', 'sbert': 'EMB_SBERT', 'clip_text': 'EMB_CLIP_TEXT'}
            path = getattr(PATHS, attr_map[name])
            if not path.exists():
                raise FileNotFoundError(f'{name} embeddings not found: {path}')
            if name != 'tfidf':
                self.embeddings[name] = np.load(path, mmap_mode='r').astype(np.float32)
            else:
                self.embeddings[name] = np.load(path).astype(np.float32)
            self._lazy_warn_stale()
        return self.embeddings[name]

    def _get_or_fit_nn(self, emb_name: str, emb_corpus: np.ndarray) -> NearestNeighbors:
        if emb_name not in self._nn_index_cache:
            nn = NearestNeighbors(n_neighbors=min(RETRIEVAL.DEFAULT_MAX_K, len(emb_corpus)), metric=RETRIEVAL.METRIC, algorithm=RETRIEVAL.ALGORITHM, n_jobs=1)
            nn.fit(emb_corpus)
            self._nn_index_cache[emb_name] = nn
        return self._nn_index_cache[emb_name]

    def _kneighbors(self, emb_name: str, corpus: np.ndarray, query_vec: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = np.atleast_2d(np.asarray(query_vec, dtype=np.float32))
        topk = max(1, min(int(top_k), len(corpus)))
        nn = self._get_or_fit_nn(emb_name, corpus)
        if topk > nn.n_neighbors:
            nn2 = NearestNeighbors(n_neighbors=topk, metric=RETRIEVAL.METRIC, algorithm=RETRIEVAL.ALGORITHM, n_jobs=1).fit(corpus)
            self._nn_index_cache[emb_name] = nn2
            nn = nn2
        dists, idxs = nn.kneighbors(q, n_neighbors=topk)
        return (dists[0], idxs[0])

    def filter_mask(self, filters: Optional[Dict[str, List[str]]]) -> Optional[np.ndarray]:
        if not filters:
            return None
        from src.filters import build_mask
        return build_mask(self.load_metadata(), filters)

    def _search_in_mask(self, emb_name: str, corpus: np.ndarray, query_vec: np.ndarray, top_k: int, mask: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if mask is None:
            return self._kneighbors(emb_name, corpus, query_vec, top_k)
        subset = np.flatnonzero(mask)
        if subset.size == 0:
            return (np.empty(0, dtype=int), np.empty(0, dtype=np.float32))
        builder = hashlib.blake2b(np.ascontiguousarray(mask).tobytes(), digest_size=8).hexdigest()
        key = f'{emb_name}::filtered::{builder}'
        k = max(1, min(int(top_k), int(subset.size)))
        nn = self._nn_index_cache.get(key)
        if nn is None or nn.n_neighbors < k:
            nn = NearestNeighbors(n_neighbors=k, metric=RETRIEVAL.METRIC, algorithm=RETRIEVAL.ALGORITHM, n_jobs=1).fit(corpus[subset])
            self._nn_index_cache[key] = nn
        dists, local = nn.kneighbors(np.atleast_2d(np.asarray(query_vec, dtype=np.float32)), n_neighbors=k)
        return (dists[0], subset[local[0]])

    def _build_result_row(self, idx: int, sim: float) -> Dict[str, Any]:
        md = self.load_metadata().iloc[idx]
        return {'index': int(idx), 'id': self.product_ids[idx] if self.product_ids else int(md.get('id', idx)), 'image_path': str(self.image_paths[idx]) if self.image_paths else str(md.image_path), 'product_name': str(md.get('product_name', '')), 'description': str(md.get('description', '')), 'category': str(md.get('category', 'other')), 'garment_type': str(md.get('garment_type', '')) or str(md.get('category', 'other')), 'color': str(md.get('color', '')), 'material': str(md.get('material', '')), 'style': str(md.get('style', '')), 'similarity': float(max(0.0, min(1.0, sim)))}

    def _image_content_key(self, image_path: str | Path) -> str:
        """Identify identical image pixels, even when product IDs differ."""
        # An external input can share a filename with a catalog image.
        # Prefer its actual bytes; relocate only paths that no longer exist.
        path = Path(image_path)
        if not path.is_file():
            path = _resolve_catalog_image_path(image_path)
        path_key = str(path.resolve())
        try:
            stat = path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            cached = self._image_key_cache.get(path_key)
            if cached is not None and cached[:2] == stamp:
                return cached[2]
            with Image.open(path) as image:
                rgb = image.convert('RGB')
                data = str(rgb.size).encode('ascii') + rgb.tobytes()
            key = 'pixels:' + hashlib.sha256(data).hexdigest()
            self._image_key_cache[path_key] = (*stamp, key)
            return key
        except (OSError, ValueError):
            # Keep distinct missing/unreadable paths distinct.
            return 'path:' + path_key

    def _query_image_keys(self, image_path):
        keys = {self._image_content_key(image_path)}
        # The upload can be the raw, uncropped JPG under any filename.
        try:
            with Image.open(image_path) as image, BytesIO() as buffer:
                write_catalog_jpeg(image, (224, 224), buffer)
                buffer.seek(0)
                with Image.open(buffer) as processed:
                    rgb = processed.convert('RGB')
                    keys.add('pixels:' + hashlib.sha256(str(rgb.size).encode('ascii') + rgb.tobytes()).hexdigest())
        except (OSError, ValueError):
            pass
        return keys

    def _unique_image_results(self, rows, top_k: int, query_path=None) -> List[Dict[str, Any]]:
        """Keep the first ranked result per image, then fill the remaining slots."""
        limit = max(0, int(top_k))
        if limit == 0:
            return []
        results = []
        seen = self._query_image_keys(query_path) if query_path is not None else set()
        for row in rows:
            key = self._image_content_key(row['image_path'])
            if key in seen:
                continue
            seen.add(key)
            results.append(row)
            if len(results) == limit:
                break
        return results

    def _path_to_index(self) -> Dict[str, int]:
        if getattr(self, '_path_to_index_cache', None) is None:
            mapping: Dict[str, int] = {}
            stored = getattr(self, '_stored_image_paths', None) or []
            for i, ip in enumerate(self.image_paths or []):
                # Index the path as stored in index_mapping and the one resolved
                # for this checkout, so callers using either form hit the map.
                if i < len(stored):
                    mapping[stored[i]] = i
                mapping[str(ip)] = i
                try:
                    mapping[str(Path(ip).resolve())] = i
                except Exception:
                    pass
            self._path_to_index_cache = mapping
        return self._path_to_index_cache

    def _lookup_image_embedding_in_corpus(self, img_path, emb_name: str, match_pixels: bool=False) -> Optional[np.ndarray]:
        if self.image_paths is None:
            return None
        keys = [str(img_path)]
        try:
            keys.append(str(Path(img_path).resolve()))
        except Exception:
            pass
        mapping = self._path_to_index()
        for key in keys:
            index = mapping.get(key)
            if index is not None:
                emb_all = self.get_embedding(emb_name)
                return np.asarray(emb_all[index], dtype=np.float32).copy()
        if match_pixels:
            query_keys = self._query_image_keys(img_path)
            for i, path in enumerate(self.image_paths):
                if self._image_content_key(path) in query_keys:
                    return np.asarray(self.get_embedding(emb_name)[i], dtype=np.float32).copy()
        return None

    def search_by_image(self, img_path: str | Path, model: Literal['resnet', 'effnet', 'clip']=RETRIEVAL.DEFAULT_IMAGE, top_k: int=RETRIEVAL.DEFAULT_TOP_K, filters: Optional[Dict[str, List[str]]]=None, exclude: Optional[Iterable[Any]]=None, unique_images: bool=False) -> List[Dict[str, Any]]:
        self.load_metadata()
        self.load_index_mapping()
        name_map = {'resnet': 'resnet50', 'effnet': 'efficientnet_b0', 'clip': 'clip_image'}
        emb_name = name_map[model]
        qvec = self._lookup_image_embedding_in_corpus(img_path, emb_name, match_pixels=unique_images)
        if qvec is None:
            if model not in self._img_embedders_cache:
                self._img_embedders_cache[model] = get_image_embedder(model)
            embedder = self._img_embedders_cache[model]
            qvec = embedder.embed(img_path)
        blocked = {str(item) for item in (exclude or ())}
        limit = max(1, min(int(top_k), RETRIEVAL.DEFAULT_MAX_K))
        # Over-fetch by the number of excluded ids so a blocked self-match does not
        # eat one of the requested slots.
        corpus = self.get_embedding(emb_name)
        request_k = len(corpus) if unique_images else limit + len(blocked)
        if not len(corpus) or int(top_k) <= 0:
            return []
        dists, idxs = self._search_in_mask(emb_name, corpus, qvec, request_k, self.filter_mask(filters))
        sims = 1.0 - dists
        rows = (self._build_result_row(int(i), float(score)) for i, score in zip(idxs, sims)
                if str(self.product_ids[i]) not in blocked)
        return self._unique_image_results(rows, limit, img_path) if unique_images else list(rows)[:limit]

    def search_by_text(self, text: str, model: Literal['tfidf', 'sbert', 'clip']=TEXT_MODELS.DEFAULT, top_k: int=RETRIEVAL.DEFAULT_TOP_K, filters: Optional[Dict[str, List[str]]]=None, attribute_boost: bool=True, unique_images: bool=False, exclude: Optional[Iterable[Any]]=None) -> List[Dict[str, Any]]:
        self.load_metadata()
        self.load_index_mapping()
        emb_name = {'tfidf': 'tfidf', 'sbert': 'sbert', 'clip': 'clip_text'}[model]
        if model not in self._txt_embedders_cache:
            if model == 'tfidf' and PATHS.TFIDF_VECTORIZER.exists():
                self._txt_embedders_cache[model] = TFIDFEmbedder.load_fitted()
            else:
                self._txt_embedders_cache[model] = get_text_embedder(model)
        embedder = self._txt_embedders_cache[model]
        corrected_text, fixes = _autocorrect_query(text)
        if fixes and getattr(self, 'verbose', False):
            warnings.warn(f'Query autocorrected: {"; ".join(fixes)}', UserWarning)
        self.last_query_original = text
        self.last_query_corrected = corrected_text
        self.last_query_fixes = fixes
        attribute_boost = _boost_allowed(text, attribute_boost)
        want_color, want_cat, want_gender, want_style, want_material = parse_query_attrs(corrected_text)
        article, article_category = _parse_query_article_type(text)
        article = _article_type_key(article) if article else None
        want_cat = article_category or want_cat
        want_garment = CATEGORIES.match_garment(text)
        if want_garment:
            garment_shelf = CATEGORIES.GARMENT_BY_CATEGORY.get(want_garment)
            if want_cat and garment_shelf and garment_shelf != want_cat:
                # "áo ... quần jean" style contradiction — keep the shelf, drop the subtype.
                want_garment = None
            else:
                want_cat = want_cat or garment_shelf
        text_for_expand = corrected_text
        if want_gender and want_gender not in _expand_vn_query(text_for_expand).lower():
            text_expanded = _expand_vn_query(text_for_expand) + f' {want_gender}'
        else:
            text_expanded = _expand_vn_query(text_for_expand)
        if want_garment:
            text_expanded = f"{text_expanded} {want_garment.replace('_', ' ')}"
        qvec = embedder.embed(text_expanded)
        corpus = self.get_embedding(emb_name)
        if model == 'tfidf':
            if qvec.shape[0] < corpus.shape[1]:
                qp = np.zeros(corpus.shape[1], dtype=np.float32)
                qp[:qvec.shape[0]] = qvec
                qvec = qp
            elif qvec.shape[0] > corpus.shape[1]:
                qvec = qvec[:corpus.shape[1]]
            n = np.linalg.norm(qvec) or 1.0
            qvec = qvec / n
        mask = self.filter_mask(filters)
        if mask is not None and not mask.any():
            return []
        if want_color or want_cat or want_garment:
            qn = qvec / (np.linalg.norm(qvec) or 1.0)
            candidate_idx = np.arange(len(corpus)) if mask is None else np.flatnonzero(mask)
            candidate_corpus = corpus[candidate_idx]
            cn = candidate_corpus / (np.linalg.norm(candidate_corpus, axis=1, keepdims=True) + 1e-09)
            idxs = candidate_idx
            sims = (cn @ qn.astype(np.float32)).astype(float)
        else:
            pool_size = len(corpus) if mask is None else int(mask.sum())
            pool_k = pool_size if unique_images else min(pool_size, max(top_k * 10, 200))
            dists, idxs = self._search_in_mask(emb_name, corpus, qvec, pool_k, mask)
            sims = 1.0 - dists
        md = self.load_metadata()
        has_gender_col = 'gender' in md.columns
        scored = []
        for i, s in zip(idxs, sims):
            boost = 0.0
            row = md.iloc[int(i)]
            row_color = str(row.get('color', '')).lower()
            col_exact = bool(want_color) and row_color == want_color
            col_near = bool(want_color) and (not col_exact) and row_color in _COLOR_SIMILAR.get(want_color, ())
            if col_exact:
                boost += 0.12
            elif col_near:
                boost += 0.06
            if want_cat and CATEGORIES.normalize(str(row.get('category', ''))) == want_cat:
                boost += 0.12
            if want_garment and str(row.get('garment_type', '')).lower() == want_garment:
                boost += 0.16
            if want_style and str(row.get('style', '')).lower() == want_style:
                boost += 0.06
            if want_material and str(row.get('material', '')).lower() == want_material:
                boost += 0.04
            if want_gender and has_gender_col and (str(row.get('gender', '')).lower() == want_gender):
                boost += 0.04
            scored.append((float(s) + boost if attribute_boost else float(s), int(i), float(s)))
        scored.sort(reverse=True)

        def _key(t):
            row = md.iloc[t[1]]
            return (*_intent_tier(row, article, want_garment, want_cat, want_color), t[0])
        if attribute_boost and (want_garment or want_cat or want_color or want_style or want_material or (want_gender and has_gender_col)):
            scored.sort(key=_key, reverse=True)
        blocked = {str(item) for item in (exclude or ())}
        def ranked_rows():
            for rank_score, i, sim in scored:
                if str(self.product_ids[i]) in blocked:
                    continue
                row = self._build_result_row(i, sim)
                row['rank_score'] = float(rank_score)
                yield row

        if unique_images:
            return self._unique_image_results(ranked_rows(), top_k)
        from itertools import islice
        return list(islice(ranked_rows(), max(0, int(top_k))))

    def search_multimodal(self, img_path: Optional[str | Path]=None, text: Optional[str]=None, alpha: float=RETRIEVAL.FUSION_ALPHA_DEFAULT, top_k: int=RETRIEVAL.DEFAULT_TOP_K, filters: Optional[Dict[str, List[str]]]=None, attribute_boost: bool=False) -> List[Dict[str, Any]]:
        self.load_metadata()
        self.load_index_mapping()
        components: List[Tuple[float, np.ndarray]] = []
        if img_path is not None:
            w_img = max(0.0, min(1.0, 1.0 - alpha))
            if w_img > 0:
                v = self._lookup_image_embedding_in_corpus(img_path, 'clip_image')
                if v is None:
                    if 'clip' not in self._img_embedders_cache:
                        self._img_embedders_cache['clip'] = get_image_embedder('clip')
                    v = self._img_embedders_cache['clip'].embed(img_path)
                components.append((w_img, v))
        if text and len(text.strip()) > 0:
            w_txt = max(0.0, min(1.0, alpha))
            if w_txt > 0:
                if 'clip' not in self._txt_embedders_cache:
                    self._txt_embedders_cache['clip'] = get_text_embedder('clip')
                v = self._txt_embedders_cache['clip'].embed(text)
                components.append((w_txt, v))
        if not components:
            raise ValueError('multimodal needs at least img_path OR text')
        dim = components[0][1].shape[0]
        q = np.zeros(dim, dtype=np.float32)
        total_w = 0.0
        for w, v in components:
            q += w * np.asarray(v, dtype=np.float32)
            total_w += w
        if total_w > 0:
            q = q / total_w
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        corpus = self.get_embedding('clip_image')
        attribute_boost = _boost_allowed(text or '', attribute_boost)
        # Over-fetch candidates so attribute boost can surface exact-color items
        # that are deeper in the ANN ranking (same fix as search_by_text).
        fetch_k = top_k
        if attribute_boost and text:
            fetch_k = min(len(corpus), max(top_k * 10, 200))
        dists, idxs = self._search_in_mask('clip_image', corpus, q, fetch_k, self.filter_mask(filters))
        sims = 1.0 - dists

        # Optional text-attribute boost (used by the storefront search; disabled
        # for benchmark model comparison so embeddings stay comparable).
        corrected_text = text or ''
        want_color = want_cat = want_style = want_material = want_gender = want_garment = None
        if attribute_boost and text:
            corrected_text, _ = _autocorrect_query(text)
            want_color, want_cat, want_gender, want_style, want_material = parse_query_attrs(corrected_text)
            want_garment = CATEGORIES.match_garment(text)
            if want_garment:
                garment_shelf = CATEGORIES.GARMENT_BY_CATEGORY.get(want_garment)
                if want_cat and garment_shelf and garment_shelf != want_cat:
                    want_garment = None
                else:
                    want_cat = want_cat or garment_shelf

        md = self.load_metadata()
        has_gender_col = 'gender' in md.columns
        if attribute_boost and text and (want_garment or want_color or want_cat or want_style or want_material or (want_gender and has_gender_col)):
            scored = []
            for i, s in zip(idxs, sims):
                boost = 0.0
                row = md.iloc[int(i)]
                row_color = str(row.get('color', '')).lower()
                col_exact = bool(want_color) and row_color == want_color
                col_near = bool(want_color) and (not col_exact) and row_color in _COLOR_SIMILAR.get(want_color, ())
                if col_exact:
                    boost += 0.12
                elif col_near:
                    boost += 0.06
                if want_cat and CATEGORIES.normalize(str(row.get('category', ''))) == want_cat:
                    boost += 0.12
                if want_garment and str(row.get('garment_type', '')).lower() == want_garment:
                    boost += 0.16
                if want_style and str(row.get('style', '')).lower() == want_style:
                    boost += 0.06
                if want_material and str(row.get('material', '')).lower() == want_material:
                    boost += 0.04
                if want_gender and has_gender_col and (str(row.get('gender', '')).lower() == want_gender):
                    boost += 0.04
                scored.append((float(s) + boost, int(i), float(s)))
            scored.sort(reverse=True)

            def _key(t):
                row = md.iloc[t[1]]
                row_color = str(row.get('color', '')).lower()
                col_exact = bool(want_color) and row_color == want_color
                col_near = bool(want_color) and (not col_exact) and row_color in _COLOR_SIMILAR.get(want_color, ())
                col_fam = col_exact or col_near
                garment_ok = bool(want_garment) and str(row.get('garment_type', '')).lower() == want_garment
                cat_ok = bool(want_cat) and CATEGORIES.normalize(str(row.get('category', ''))) == want_cat
                sty_ok = bool(want_style) and str(row.get('style', '')).lower() == want_style
                mat_ok = bool(want_material) and str(row.get('material', '')).lower() == want_material
                gen_ok = bool(want_gender) and has_gender_col and (str(row.get('gender', '')).lower() == want_gender)
                return (garment_ok, cat_ok, t[0])

            scored.sort(key=_key, reverse=True)
            results = []
            for rank_score, i, s in scored[:top_k]:
                r = self._build_result_row(i, s)
                r['similarity'] = float(max(0.0, min(1.0, s)))
                r['rank_score'] = float(rank_score)
                results.append(r)
            return results

        results = [self._build_result_row(int(i), float(s)) for i, s in zip(idxs, sims)]
        return sorted(results, key=lambda r: r['similarity'], reverse=True)

    @staticmethod
    def _text_emb_name(model: str) -> str:
        return {'tfidf': 'tfidf', 'sbert': 'sbert', 'clip': 'clip_text'}[model]

    @staticmethod
    def _image_emb_name(model: str) -> str:
        return {'resnet': 'resnet50', 'effnet': 'efficientnet_b0', 'clip': 'clip_image'}[model]

    def _text_query_vector(self, text: str, model: str) -> np.ndarray:
        if model not in self._txt_embedders_cache:
            if model == 'tfidf' and PATHS.TFIDF_VECTORIZER.exists():
                self._txt_embedders_cache[model] = TFIDFEmbedder.load_fitted()
            else:
                self._txt_embedders_cache[model] = get_text_embedder(model)
        embedder = self._txt_embedders_cache[model]
        corrected_text, fixes = _autocorrect_query(text)
        self.last_query_original, self.last_query_corrected, self.last_query_fixes = text, corrected_text, fixes
        _color, _cat, want_gender, _style, _material = parse_query_attrs(corrected_text)
        text_expanded = _expand_vn_query(corrected_text)
        if want_gender and want_gender not in text_expanded.lower():
            text_expanded = f'{text_expanded} {want_gender}'
        _garment = CATEGORIES.match_garment(text)
        if _garment:
            text_expanded = f"{text_expanded} {_garment.replace('_', ' ')}"
        qvec = np.asarray(embedder.embed(text_expanded), dtype=np.float32)
        corpus = self.get_embedding(self._text_emb_name(model))
        if model == 'tfidf':
            if qvec.shape[0] < corpus.shape[1]:
                padded = np.zeros(corpus.shape[1], dtype=np.float32)
                padded[:qvec.shape[0]] = qvec
                qvec = padded
            elif qvec.shape[0] > corpus.shape[1]:
                qvec = qvec[:corpus.shape[1]]
        norm = np.linalg.norm(qvec) or 1.0
        return (qvec / norm).astype(np.float32)

    def _image_query_vector(self, img_path: str | Path, model: str, match_pixels: bool=False) -> np.ndarray:
        vec = self._lookup_image_embedding_in_corpus(img_path, self._image_emb_name(model), match_pixels=match_pixels)
        if vec is None:
            if model not in self._img_embedders_cache:
                self._img_embedders_cache[model] = get_image_embedder(model)
            vec = self._img_embedders_cache[model].embed(img_path)
        v = np.asarray(vec, dtype=np.float32)
        norm = np.linalg.norm(v) or 1.0
        return (v / norm).astype(np.float32)

    def _cosine_scores(self, emb_name: str, query_vec: np.ndarray, mask: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        corpus = self.get_embedding(emb_name)
        norms = np.linalg.norm(corpus, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = corpus / norms
        idxs = np.arange(len(corpus)) if mask is None else np.flatnonzero(mask)
        sims = (normalized[idxs] @ query_vec).astype(np.float32)
        return (idxs, sims)

    def search_hybrid(self, text: Optional[str]=None, img_path: Optional[str | Path]=None, alpha: float=RETRIEVAL.FUSION_ALPHA_DEFAULT, text_model: str=RETRIEVAL.DEFAULT_TEXT, image_model: str='clip', top_k: int=RETRIEVAL.DEFAULT_TOP_K, filters: Optional[Dict[str, List[str]]]=None, exclude: Optional[Iterable[Any]]=None, attribute_boost: bool=False, unique_images: bool=False) -> List[Dict[str, Any]]:
   
        self.load_metadata()
        self.load_index_mapping()
        text = (text or '').strip()
        has_text = bool(text)
        has_img = img_path is not None
        if not has_text and not has_img:
            return []
        alpha = max(0.0, min(1.0, float(alpha)))
        if not has_img:
            alpha = 1.0
        if not has_text:
            alpha = 0.0
        mask = self.filter_mask(filters)
        n_rows = len(self.load_metadata())
        idxs = np.arange(n_rows) if mask is None else np.flatnonzero(mask)
        if idxs.size == 0:
            return []
        text_scores = np.zeros(n_rows, dtype=np.float32)
        image_scores = np.zeros(n_rows, dtype=np.float32)
        if has_text:
            q_text = self._text_query_vector(text, text_model)
            t_idx, t_sims = self._cosine_scores(self._text_emb_name(text_model), q_text, mask)
            text_scores[t_idx] = t_sims
        if has_img:
            q_img = self._image_query_vector(img_path, image_model, match_pixels=unique_images)
            i_idx, i_sims = self._cosine_scores(self._image_emb_name(image_model), q_img, mask)
            image_scores[i_idx] = i_sims

        def _minmax(values: np.ndarray) -> np.ndarray:
            pool = values[idxs]
            lo = float(pool.min())
            hi = float(pool.max())
            if hi - lo < 1e-09:
                return np.zeros(n_rows, dtype=np.float32)
            return ((values - lo) / (hi - lo)).astype(np.float32)

        text_norm = _minmax(text_scores) if has_text else np.zeros(n_rows, dtype=np.float32)
        image_norm = _minmax(image_scores) if has_img else np.zeros(n_rows, dtype=np.float32)
        combined = alpha * text_norm + (1.0 - alpha) * image_norm

        want_color = want_cat = want_style = want_material = want_gender = None
        md = self.load_metadata()
        has_gender_col = 'gender' in md.columns
        attribute_boost = _boost_allowed(text, attribute_boost)
        if attribute_boost and has_text:
            corrected_text, _fixes = _autocorrect_query(text)
            want_color, want_cat, want_gender, want_style, want_material = parse_query_attrs(corrected_text)
        article, shelf = _parse_query_article_type(text) if attribute_boost and has_text else (None, None)
        article = _article_type_key(article) if article else None
        garment = CATEGORIES.match_garment(text) if attribute_boost and has_text else None
        want_cat = shelf or want_cat or CATEGORIES.GARMENT_BY_CATEGORY.get(garment)
        boost_active = bool(attribute_boost and has_text and (want_color or want_cat or want_style or want_material or (want_gender and has_gender_col)))

        blocked = {str(item) for item in (exclude or ())}
        if boost_active:
            ranked = []
            for idx in idxs:
                row = md.iloc[int(idx)]
                row_color = str(row.get('color', '')).lower()
                boost = 0.0
                if want_color and row_color == want_color:
                    boost += 0.12
                elif want_color and row_color in _COLOR_SIMILAR.get(want_color, ()):
                    boost += 0.06
                cat_ok = bool(want_cat) and CATEGORIES.normalize(str(row.get('category', ''))) == want_cat
                if cat_ok:
                    boost += 0.12
                if want_style and str(row.get('style', '')).lower() == want_style:
                    boost += 0.06
                if want_material and str(row.get('material', '')).lower() == want_material:
                    boost += 0.04
                if want_gender and has_gender_col and (str(row.get('gender', '')).lower() == want_gender):
                    boost += 0.04
                tier = _intent_tier(row, article, garment, want_cat, want_color)
                ranked.append((tier, float(combined[idx]) + boost, int(idx)))
            ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
            order = [item[2] for item in ranked]
            final_scores = {item[2]: item[1] for item in ranked}
        else:
            order = [int(i) for i in idxs[np.argsort(-combined[idxs])]]
            final_scores = {}

        results: List[Dict[str, Any]] = []
        seen = self._query_image_keys(img_path) if unique_images and has_img else set()
        for idx in order:
            if len(results) >= max(0, int(top_k)):
                break
            row = self._build_result_row(int(idx), float(combined[idx]))
            if str(row['id']) in blocked:
                continue
            if unique_images:
                key = self._image_content_key(row['image_path'])
                if key in seen:
                    continue
                seen.add(key)
            row['similarity'] = float(max(0.0, min(1.0, combined[idx])))
            row['text_score'] = float(max(0.0, min(1.0, text_norm[idx])))
            row['image_score'] = float(max(0.0, min(1.0, image_norm[idx])))
            if boost_active:
                row['rank_score'] = float(final_scores.get(idx, combined[idx]))
            results.append(row)
        return results

    def outfit_match(self, product_id: Any, target_category: str, top_k: int=RETRIEVAL.DEFAULT_TOP_K, match_mode: str='tone_on_tone', filters: Optional[Dict[str, List[str]]]=None) -> List[Dict[str, Any]]:
        self.load_metadata()
        self.load_index_mapping()
        df = self.metadata
        src_mask = df.id.astype(str) == str(product_id)
        if not src_mask.any():
            try:
                src_mask = df.id == int(product_id)
            except:
                pass
        if not src_mask.any():
            raise ValueError(f'product_id {product_id} not found')
        src = df[src_mask].iloc[0]
        src_cat = CATEGORIES.normalize(src.get('category', 'other'))
        src_color = str(src.get('color', '')).strip()
        src_material = clean(src.get('material', ''))
        src_style = clean(src.get('style', ''))
        tgt_cat_norm = CATEGORIES.normalize(target_category)
        tgt_mask = df.id.astype(str) != str(product_id)
        if RETRIEVAL.OUTFIT_MATCH_FILTER_CATEGORY:
            tgt_mask &= df.category.apply(CATEGORIES.normalize) == tgt_cat_norm
        facet_mask = self.filter_mask(filters)
        if facet_mask is not None:
            tgt_mask &= facet_mask
        sub_df = df[tgt_mask]
        source_audience = audience(src)
        if not sub_df.empty:
            sub_df = sub_df[sub_df.apply(lambda row: compatible_audience(source_audience, row), axis=1)]
        sub_df = sub_df.reset_index()
        if len(sub_df) == 0:
            return []
        sub_indices_global = sub_df['index'].tolist()
        qtext = f'{src_color} {src_material} {src_style} clothing for {src_cat} and {tgt_cat_norm}'
        if 'sbert' not in self._txt_embedders_cache:
            self._txt_embedders_cache['sbert'] = get_text_embedder('sbert')
        emb = self._txt_embedders_cache['sbert']
        qvec = emb.embed(qtext)
        corpus_all = self.get_embedding('sbert')
        sub_corpus = np.asarray([corpus_all[i] for i in sub_indices_global], dtype=np.float32)
        k = len(sub_corpus)
        nn = NearestNeighbors(n_neighbors=k, metric=RETRIEVAL.METRIC, algorithm=RETRIEVAL.ALGORITHM, n_jobs=1).fit(sub_corpus)
        dists, sub_idxs = nn.kneighbors(np.atleast_2d(qvec), n_neighbors=k)
        dists = dists[0]
        sub_idxs = sub_idxs[0]
        src_color_low = (src_color or '').lower()
        # Fallback: metadata color missing -> sample dominant color from image.
        if not src_color_low or src_color_low in ('', 'other', 'unknown', 'none'):
            try:
                from src.dataset_adaptor import extract_color_from_image
                guess = extract_color_from_image(str(src.get('image_path', '')))
                if guess:
                    src_color = str(guess)
                    src_color_low = src_color.lower()
            except Exception:
                pass
        src_similar = set(_COLOR_SIMILAR.get(src_color_low, ()))
        _COMPLEMENTARY: Dict[str, tuple] = {
            'green': ('red', 'maroon', 'pink'), 'red': ('green', 'teal', 'mint'),
            'blue': ('orange', 'mustard', 'gold'), 'orange': ('blue', 'navy', 'teal'),
            'yellow': ('purple', 'navy', 'charcoal'), 'purple': ('yellow', 'mustard', 'gold'),
            'black': ('white', 'cream', 'beige'), 'white': ('black', 'navy', 'charcoal'),
            'navy': ('beige', 'cream', 'mustard'), 'beige': ('navy', 'brown', 'olive'),
            'pink': ('olive', 'green', 'navy'), 'brown': ('cream', 'beige', 'cyan'),
            'olive': ('maroon', 'burgundy', 'navy'), 'teal': ('coral', 'red', 'mustard'),
        }
        want_complement = set(_COMPLEMENTARY.get(src_color_low, ()))
        results: List[Dict[str, Any]] = []
        for d, si in zip(dists, sub_idxs):
            global_idx = sub_indices_global[si]
            sim = 1.0 - float(d)
            row = self._build_result_row(int(global_idx), sim)
            tgt_color = str(row.get('color', '') or '')
            tgt_low = tgt_color.lower()
            # Color-match boost: exact same color first, then same color family.
            # e.g. green shirt -> green shoes/pants rank top, olive/mint/teal next.
            color_boost = 0.0
            color_note = ''
            if src_color_low and tgt_low:
                if match_mode == 'contrast':
                    if tgt_low in want_complement:
                        color_boost = 0.5
                        color_note = f'Màu {tgt_color} tương phản {src_color} — phối nổi bật'
                    elif tgt_low == src_color_low:
                        color_boost = 0.15
                        color_note = f'Cùng màu {src_color} — phối ton-sur-ton'
                    elif tgt_low in src_similar:
                        color_boost = 0.05
                elif tgt_low == src_color_low:
                    color_boost = 0.5
                    color_note = f'Cùng màu {src_color} — phối ton-sur-ton'
                elif tgt_low in src_similar:
                    color_boost = 0.25
                    color_note = f'Màu {tgt_color} cùng tông {src_color}'
            sim = float(max(0.0, min(1.0, sim + color_boost)))
            row['similarity'] = sim
            # Tier for tiered ranking: 0 = exact color, 1 = same family /
            # complementary, 2 = no color relation. Tier dominates SBERT score
            # so same-color items always surface first.
            if match_mode == 'contrast':
                tier = 0 if (tgt_low and tgt_low in want_complement) else (1 if (tgt_low == src_color_low or tgt_low in src_similar) else 2)
            else:
                tier = 0 if (tgt_low and src_color_low and tgt_low == src_color_low) else (1 if tgt_low in src_similar else 2)
            row['_color_tier'] = tier
            reasons = []
            tgt_material = clean(row.get('material', ''))
            tgt_style = clean(row.get('style', ''))
            row['_style_match'] = bool(src_style and src_style == tgt_style)
            if color_note:
                reasons.append(color_note)
            if src_material and tgt_material and (src_material.lower() == tgt_material.lower()):
                reasons.append(f'Cùng chất liệu {src_material}')
            if src_style and tgt_style and (src_style.lower() == tgt_style.lower()):
                reasons.append(f'Phong cách {src_style} tương đồng')
            if src_style and not row['_style_match']:
                reasons.append(f'Gợi ý bổ sung: chưa khớp phong cách {src_style}')
            if not reasons:
                reasons.append('Gợi ý theo độ tương đồng văn bản')
            row['explanation'] = reasons
            results.append(row)
        results.sort(key=lambda row: (row['_color_tier'], not row['_style_match'], -row['similarity']))
        for row in results:
            del row['_color_tier'], row['_style_match']
        return self._unique_image_results(results, top_k)

