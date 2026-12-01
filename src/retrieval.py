import os, pickle, warnings
import hashlib
from pathlib import Path, PureWindowsPath
from typing import Literal, Any, Optional, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from PIL import Image
from config import PATHS, IMAGE_MODELS, TEXT_MODELS, RETRIEVAL, CATEGORIES, DEVICE, CLIP as CLIP_CFG
from src.dataset_adaptor import is_embedding_stale
from src.image_embedder import get_image_embedder
from src.text_embedder import get_text_embedder, TFIDFEmbedder
_VN2EN = {'ao thun': 't-shirt shirt', 'áo thun': 't-shirt shirt', 'ao so mi': 'shirt', 'áo sơ mi': 'shirt', 'quan jean': 'jeans trouser denim', 'quần jean': 'jeans trouser denim', 'quan': 'trouser pants', 'quần': 'trouser pants', 'vay': 'dress skirt', 'váy': 'dress skirt', 'dam': 'dress', 'đầm': 'dress', 'giay': 'shoes sneaker', 'giày': 'shoes sneaker', 'tui xach': 'handbag bag', 'túi xách': 'handbag bag', 'den': 'black', 'đen': 'black', 'trang': 'white', 'trắng': 'white', 'do': 'red', 'đỏ': 'red', 'xanh la': 'green', 'xanh lá': 'green', 'xanh duong': 'blue', 'xanh dương': 'blue', 'xanh navy': 'navy', 'xanh đen': 'navy', 'navy': 'navy', 'xanh': 'blue', 'vang': 'yellow', 'vàng': 'yellow', 'nau': 'brown', 'nâu': 'brown', 'hong': 'pink', 'hồng': 'pink', 'cam': 'orange', 'tim': 'purple', 'tím': 'purple', 'xam': 'gray', 'xám': 'gray', 'ghi': 'gray', 'oliue': 'olive', 'olive': 'olive', 'o liu': 'olive', 'xanh rêu': 'olive', 'xanh reu': 'olive', 'be': 'beige', 'kem': 'beige', 'cotton': 'cotton', 'jean': 'denim jeans', 'da': 'leather', 'nam': 'men', 'nu': 'women', 'nữ': 'women'}

def _strip_accents(s: str) -> str:
    import unicodedata
    return ''.join((c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn'))
_COLORS_EN = ('black', 'white', 'red', 'blue', 'navy', 'green', 'yellow', 'pink', 'brown', 'beige', 'gray', 'grey', 'olive', 'purple', 'orange', 'cream', 'khaki', 'maroon', 'teal', 'cyan', 'mustard', 'coral', 'lavender', 'silver', 'charcoal', 'gold', 'mint')
_STYLES_EN = ('casual', 'formal', 'sporty', 'office', 'vintage', 'minimalist', 'streetwear', 'elegant', 'classic', 'modern')
_MATERIALS_EN = ('cotton', 'polyester', 'leather', 'denim', 'linen', 'canvas', 'silk', 'wool', 'suede', 'nylon', 'rubber', 'satin')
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

def _autocorrect_query(text: str) -> tuple[str, list[str]]:
    """Normalize known spellings; never guess an attribute from an arbitrary word."""
    import re

    # Keep subtype words (shorts, jeans, sneakers, handbags, t-shirt, etc.)
    # so encoding and the displayed query retain their original meaning.
    # Remaining aliases preserve the category vocabulary without fuzzy
    # substitutions such as floral -> formal or short -> shirt.
    replacements = {
        'grey': 'gray',
        'shirts': 'shirt',
        'pant': 'trouser', 'pants': 'trouser', 'trousers': 'trouser',
        'shoe': 'shoes',
        'bags': 'bag',
        'dresses': 'dress', 'watches': 'watch',
        'sport': 'sporty', 'sports': 'sporty',
        # A small reviewed list of typing mistakes, not a similarity threshold.
        'cototn': 'cotton', 'coton': 'cotton',
        'whiet': 'white', 'whitte': 'white', 'blakc': 'black',
        'bule': 'blue', 'polyster': 'polyester', 'lether': 'leather',
        'shrit': 'shirt', 'shirtt': 'shirt',
    }
    pattern = re.compile(
        r'(?<!\w)(?:' + '|'.join(re.escape(k) for k in
                                  sorted(replacements, key=len, reverse=True))
        + r')(?!\w)', re.IGNORECASE)
    fixes: list[str] = []

    def replace(match):
        original = match.group(0)
        corrected = replacements[original.lower()]
        note = f'{original}->{corrected}'
        if note not in fixes:
            fixes.append(note)
        return corrected

    return pattern.sub(replace, text), fixes


_VN_COLOR_FIRST = ('xanh lá', 'xanh la', 'xanh dương', 'xanh duong', 'xanh navy', 'xanh đen', 'xanh den', 'xanh rêu', 'xanh reu', 'o liu')
_CAT_WORDS = {'shirt': ('thun', 'sơ mi', 'so mi', 'somi', 'áo', 'ao', 'shirt', 't-shirt', 'tee', 'blouse'), 'trouser': ('quần', 'quan', 'jean', 'trouser', 'pants', 'pant', 'denim'), 'dress': ('váy', 'vay', 'đầm', 'dam', 'dress', 'skirt', 'gown'), 'shoes': ('giày', 'giay', 'shoe', 'shoes', 'sneaker', 'boot', 'sandal'), 'bag': ('túi', 'tui', 'xách', 'xach', 'bag', 'handbag', 'backpack', 'tote'), 'watch': ('đồng hồ', 'dong ho', 'watch'), 'underwear': ('đồ lót', 'do lot', 'underwear', 'lingerie', 'bra')}
_GENDER_WORDS = {'men': ('nam', 'men', 'male', 'man', 'ông'), 'women': ('nữ', 'nu', 'women', 'female', 'woman', 'bà'), 'kids': ('trẻ em', 'tre em', 'kid', 'kids', 'child')}

def _expand_vn_query(text: str) -> str:
    """Expand Vietnamese phrases without translating isolated English words."""
    import re

    translations = dict(_VN2EN)
    translations.update({
        'thể thao': 'sporty', 'the thao': 'sporty',
        'công sở': 'formal office', 'cong so': 'formal office',
        'văn phòng': 'office', 'van phong': 'office',
        'dạo phố': 'casual', 'dao pho': 'casual',
        'thanh lịch': 'elegant', 'thanh lich': 'elegant',
        'cổ điển': 'classic', 'co dien': 'classic',
        'tối giản': 'minimalist', 'toi gian': 'minimalist',
        'da lộn': 'suede', 'da lon': 'suede',
        'xanh đen': 'navy', 'xanh den': 'navy',
        'ô liu': 'olive', 'o liu': 'olive',
    })

    def phrase_pattern(phrases):
        return re.compile(
            r'(?<!\w)(?:' + '|'.join(
                re.escape(k).replace(r'\ ', r'\s+')
                for k in sorted(phrases, key=len, reverse=True))
            + r')(?!\w)', re.IGNORECASE)

    # Short unaccented words can also occur in English product names:
    # "Tea Kwon Do" must not add "red". Expand these only in a Vietnamese
    # context, or when the entire query is that one word.
    ambiguous = {'do', 'be', 'cam', 'da', 'nam', 'nu'}
    vi_cues = (
        'áo', 'ao', 'quần', 'quan', 'váy', 'vay', 'đầm', 'dam',
        'giày', 'giay', 'túi', 'tui', 'xách', 'xach', 'màu', 'mau',
        'sơ mi', 'so mi', 'đồng hồ', 'dong ho', 'đồ lót', 'do lot',
        'đỏ', 'đen', 'den', 'trắng', 'trang', 'xanh', 'vàng', 'vang',
        'nâu', 'nau', 'hồng', 'hong', 'tím', 'tim', 'xám', 'xam',
        'nữ', 'thể thao', 'the thao', 'công sở', 'cong so',
        'văn phòng', 'van phong', 'dạo phố', 'dao pho',
    )
    has_vi_context = phrase_pattern(vi_cues).search(text) is not None
    whole_query = text.strip().lower()
    extra = []
    for match in phrase_pattern(translations).finditer(text):
        key = ' '.join(match.group(0).lower().split())
        if key in ambiguous and not has_vi_context and whole_query != key:
            continue
        expansion = translations[key]
        if expansion not in extra:
            extra.append(expansion)
    return text + ' ' + ' '.join(extra) if extra else text

def parse_query_attrs(text: str):
    """Read explicit catalog fields first, then whole attribute phrases."""
    import re

    expanded = _expand_vn_query(text).lower()

    def contains(phrase, source=expanded):
        pattern = re.escape(phrase).replace(r'\ ', r'\s+')
        return re.search(r'(?<!\w)' + pattern + r'(?!\w)', source) is not None

    def explicit_field(label):
        label_pattern = re.escape(label).replace(r'\ ', r'\s+')
        match = re.search(r'(?<!\w)' + label_pattern + r'\s*:\s*([^.;|\n]+)',
                          text, re.IGNORECASE)
        return match.group(1).strip().lower() if match else None

    def read_color(source):
        # Include colors already present in the catalog, without changing CSVs.
        colors = _COLORS_EN + ('steel', 'copper', 'magenta', 'multi', 'tan')
        aliases = {c: ('gray' if c == 'grey' else c) for c in colors}
        aliases.update({'navy blue': 'navy', 'olive green': 'olive'})
        pattern = re.compile(
            r'(?<!\w)(?:' + '|'.join(
                re.escape(k).replace(r'\ ', r'[\s-]+')
                for k in sorted(aliases, key=len, reverse=True))
            + r')(?!\w)', re.IGNORECASE)
        found = {aliases[re.sub(r'[\s-]+', ' ', m.group(0).lower())]
                 for m in pattern.finditer(source)}
        # Longest phrases consume their component words: navy blue is navy.
        # Preserve the previous preference for genuinely separate color words.
        return next((c for c in colors if c in found), None)

    field_color = explicit_field('color')
    if field_color is None:
        field_color = explicit_field('colour')
    color = read_color(field_color if field_color is not None else expanded)

    category_words = {category: tuple(words) for category, words in _CAT_WORDS.items()}
    extra_words = {
        'shirt': ('shirts', 'tshirt', 'tshirts', 't-shirts', 'tees',
                  'top', 'tops', 'tunic', 'tunics', 'jacket', 'jackets',
                  'sweater', 'sweaters', 'sweatshirt', 'sweatshirts',
                  'hoodie', 'hoodies', 'polo', 'blouses'),
        'trouser': ('trousers', 'jeans', 'shorts', 'capri', 'capris'),
        'dress': ('dresses', 'skirts', 'gowns'),
        'shoes': ('sneakers', 'boots', 'sandals', 'heel', 'heels',
                  'flat', 'flats', 'flip flop', 'flip flops',
                  'flip-flop', 'flip-flops', 'loafer', 'loafers'),
        'bag': ('bags', 'handbags', 'backpacks', 'totes'),
        'watch': ('watches',),
    }
    for category, words in extra_words.items():
        category_words[category] = category_words.get(category, ()) + words
    # Use the explicit article type when supplied, so words in the product
    # name do not override it. Otherwise read only original, unexpanded words.
    field_type = explicit_field('article type')
    raw = field_type if field_type is not None else text.lower()
    # "top 5 shoes" asks for a result count, not a top/shirt.
    if field_type is None:
        raw = re.sub(r'\btop\s*[- ]?\s*\d+\b', '', raw)
    fabric_words = {'denim', 'jean', 'thun'}
    named = [c for c, words in category_words.items()
             if any(contains(w, raw) for w in words if w not in fabric_words)]
    category = named[0] if len(named) == 1 else None
    style = next((s for s in _STYLES_EN if contains(s)), None)
    material = next((m for m in _MATERIALS_EN if contains(m)), None)
    gender = next((g for g, words in _GENDER_WORDS.items()
                   if any(contains(w) for w in words)), None)
    return color, category, gender, style, material

def _article_type_key(value) -> str:
    """Normalize catalog type labels and Vietnamese query phrases."""
    import re
    text = _strip_accents(str(value)).lower().replace('đ', 'd')
    return re.sub(r'[\s_-]+', ' ', text).strip()


def _parse_query_article_type(text: str):
    """Return one explicit subtype and its broad category, or (None, None)."""
    import re

    # These are source labels from styles.csv, not labels inferred from images.
    groups = {
        'shirt': ('Shirts', 'Tshirts', 'Tops', 'Tunics', 'Jackets',
                  'Sweaters', 'Sweatshirts'),
        'trouser': ('Trousers', 'Jeans', 'Shorts', 'Track Pants', 'Capris'),
        'shoes': ('Sports Shoes', 'Casual Shoes', 'Formal Shoes', 'Sandals',
                  'Sports Sandals', 'Flip Flops', 'Heels', 'Flats'),
        'bag': ('Handbags', 'Backpacks'),
        'dress': ('Dresses', 'Skirts'),
        'watch': ('Watches',),
        'other': ('Caps', 'Free Gifts', 'Tracksuits'),
    }
    catalog = {_article_type_key(label): (label, category)
               for category, labels in groups.items() for label in labels}
    field = re.search(r'(?<!\w)article[\s_]+type\s*:\s*([^.;|\n]+)',
                      text, re.IGNORECASE)
    if field:
        # An unknown explicit label must not be replaced by a guess from a name.
        return catalog.get(_article_type_key(field.group(1)), (None, None))

    aliases = {
        'Sports Shoes': ('sports shoes', 'sports shoe', 'sport shoes',
                         'sport shoe', 'sporty shoes', 'running shoes',
                         'running shoe', 'training shoes', 'training shoe',
                         'sneaker', 'sneakers', 'giay the thao', 'giay chay bo'),
        'Casual Shoes': ('casual shoes', 'casual shoe'),
        'Formal Shoes': ('formal shoes', 'formal shoe', 'dress shoes',
                         'dress shoe', 'giay tay', 'giay cong so'),
        'Sports Sandals': ('sports sandals', 'sports sandal', 'sport sandals',
                           'dep the thao', 'sandal the thao'),
        'Sandals': ('sandals', 'sandal', 'xang dan'),
        'Flip Flops': ('flip flops', 'flip flop', 'flipflops', 'flipflop',
                       'dep tong', 'dep xo ngon'),
        'Heels': ('heels', 'heel', 'high heels', 'high heel', 'giay cao got'),
        'Flats': ('flats', 'ballet flats', 'giay bet', 'giay bup be'),
        'Backpacks': ('backpack', 'backpacks', 'ba lo', 'balo'),
        'Handbags': ('handbag', 'handbags', 'tote', 'totes', 'tui xach'),
        'Shorts': ('shorts', 'short pants', 'quan short', 'quan shorts',
                   'quan ngan', 'quan dui'),
        'Jeans': ('jeans', 'quan jean', 'quan jeans', 'quan bo'),
        'Track Pants': ('track pants', 'track pant', 'joggers', 'jogger',
                        'quan the thao'),
        'Trousers': ('formal trousers', 'formal pants', 'quan tay', 'quan au'),
        'Capris': ('capris', 'capri'),
        'Tshirts': ('tshirts', 'tshirt', 't shirts', 't shirt', 'tee', 'tees',
                    'ao thun', 'ao phong'),
        # Plain "shirt", "pants", "shoes", "bag", "áo", "quần", etc.
        # remain broad requests. A fabric word alone is not an article type.
        'Shirts': ('dress shirt', 'dress shirts', 'formal shirt', 'formal shirts',
                   'button down shirt', 'button down shirts',
                   'button up shirt', 'button up shirts', 'ao so mi', 'so mi', 'somi'),
        'Tops': ('top', 'tops'),
        'Tunics': ('tunic', 'tunics'),
        'Jackets': ('jacket', 'jackets', 'ao khoac'),
        'Sweaters': ('sweater', 'sweaters', 'ao len'),
        'Sweatshirts': ('sweatshirt', 'sweatshirts'),
        'Dresses': ('dress', 'dresses', 'gown', 'gowns', 'dam', 'ao dam'),
        'Skirts': ('skirt', 'skirts', 'chan vay'),
        'Watches': ('watch', 'watches', 'dong ho'),
        'Caps': ('cap', 'caps', 'mu luoi trai', 'non luoi trai'),
        'Tracksuits': ('tracksuit', 'tracksuits', 'bo the thao'),
    }
    phrase_to_type = {phrase: label for label, phrases in aliases.items()
                      for phrase in phrases}
    raw = _article_type_key(text)
    raw = re.sub(r'\btop\s*\d+\b', '', raw)
    if re.search(r'\b(?:not|without|except|khong|tru)\b', raw):
        return None, None
    pattern = re.compile(
        r'(?<!\w)(?:' + '|'.join(re.escape(p).replace(r'\ ', r'\s+')
                                  for p in sorted(phrase_to_type, key=len, reverse=True))
        + r')(?!\w)')
    # Longest phrases consume nested words: "sports sandals" is not two types,
    # and "dress shirt" is not a dress. Conflicting types stay unclassified.
    found = {phrase_to_type[' '.join(match.group(0).split())]
             for match in pattern.finditer(raw)}
    if len(found) != 1:
        return None, None
    label = found.pop()
    result = catalog[_article_type_key(label)]
    # Do not turn a request for several product groups into one subtype.
    remainder = pattern.sub(' ', raw)
    for category, words in _CAT_WORDS.items():
        if category == result[1]:
            continue
        extra = {'shirt': ('shirts',), 'trouser': ('trousers',),
                 'shoes': ('shoes',), 'bag': ('bags',),
                 'watch': ('watches',)}.get(category, ())
        for word in (*words, *extra):
            if word in {'denim', 'jean', 'thun'}:
                continue
            phrase = re.escape(_article_type_key(word)).replace(r'\ ', r'\s+')
            if re.search(r'(?<!\w)' + phrase + r'(?!\w)', remainder):
                return None, None
    return result

def _resolve_catalog_image_path(image_path: str | Path) -> Path:
    """Tim anh danh muc trong thu muc du an hien tai khi chuyen may."""
    stored_path = str(image_path).strip()
    # PureWindowsPath doc duoc ca duong dan Windows va ten dung dau '/'.
    # Dung ten file de tim lai anh trong ban du an vua giai nen.
    filename = PureWindowsPath(stored_path).name
    local_path = PATHS.DATA_PROCESSED_IMAGES / filename
    if filename and local_path.is_file():
        return local_path.resolve()

    # Van ho tro anh o vi tri khac neu duong dan da luu con hop le.
    original_path = Path(stored_path)
    if not original_path.is_absolute():
        original_path = PATHS.PROJECT_ROOT / original_path
    return original_path


class Retriever:

    def __init__(self, lazy=True, verbose=False):
        self.verbose = verbose
        self.metadata: Optional[pd.DataFrame] = None
        self.product_ids: Optional[List[Any]] = None
        self.image_paths: Optional[List[Path]] = None
        self.embeddings: Dict[str, np.ndarray] = {}
        self._img_embedders_cache: Dict = {}
        self._txt_embedders_cache: Dict = {}
        self._nn_index_cache: Dict[str, NearestNeighbors] = {}
        self._image_key_cache: Dict = {}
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
        return self.metadata

    def load_index_mapping(self):
        if self.product_ids is None:
            with open(PATHS.EMB_INDEX_MAPPING, 'rb') as f:
                m = pickle.load(f)
            self.product_ids = m['product_ids']
            self.image_paths = [_resolve_catalog_image_path(p) for p in m['image_paths']]
        return (self.product_ids, self.image_paths)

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

    def _unique_image_results(self, rows, top_k: int) -> List[Dict[str, Any]]:
        """Keep the first ranked result per image, then fill the remaining slots."""
        limit = max(0, int(top_k))
        if limit == 0:
            return []
        results = []
        seen = set()
        for row in rows:
            key = self._image_content_key(row['image_path'])
            if key in seen:
                continue
            seen.add(key)
            results.append(row)
            if len(results) == limit:
                break
        return results

    def _get_or_fit_nn(self, emb_name: str, emb_corpus: np.ndarray) -> NearestNeighbors:
        if emb_name not in self._nn_index_cache:
            nn = NearestNeighbors(n_neighbors=min(RETRIEVAL.DEFAULT_MAX_K, len(emb_corpus)), metric=RETRIEVAL.METRIC, algorithm=RETRIEVAL.ALGORITHM, n_jobs=1)
            nn.fit(emb_corpus)
            self._nn_index_cache[emb_name] = nn
        return self._nn_index_cache[emb_name]

    def _kneighbors(self, emb_name: str, corpus: np.ndarray, query_vec: np.ndarray, top_k: int, extra_neighbors: int=0) -> Tuple[np.ndarray, np.ndarray]:
        if len(corpus) == 0:
            return (np.array([], dtype=np.float32), np.array([], dtype=np.int64))
        q = np.atleast_2d(np.asarray(query_vec, dtype=np.float32))
        topk = min(len(corpus), max(1, min(int(top_k), RETRIEVAL.DEFAULT_MAX_K)) + max(0, int(extra_neighbors)))
        nn = self._get_or_fit_nn(emb_name, corpus)
        if topk > nn.n_neighbors:
            nn2 = NearestNeighbors(n_neighbors=topk, metric=RETRIEVAL.METRIC, algorithm=RETRIEVAL.ALGORITHM, n_jobs=1).fit(corpus)
            self._nn_index_cache[emb_name] = nn2
            nn = nn2
        dists, idxs = nn.kneighbors(q, n_neighbors=topk)
        return (dists[0], idxs[0])

    def _build_result_row(self, idx: int, sim: float) -> Dict[str, Any]:
        md = self.load_metadata().iloc[idx]
        return {'index': int(idx), 'id': self.product_ids[idx] if self.product_ids else int(md.get('id', idx)), 'image_path': str(self.image_paths[idx]) if self.image_paths else str(md.image_path), 'product_name': str(md.get('product_name', '')), 'description': str(md.get('description', '')), 'category': str(md.get('category', 'other')), 'color': str(md.get('color', '')), 'material': str(md.get('material', '')), 'style': str(md.get('style', '')), 'similarity': float(max(0.0, min(1.0, sim)))}

    def _lookup_image_indices_in_corpus(self, img_path) -> List[int]:
        """Find the input and any exact-pixel copies, including uploaded files."""
        if self.image_paths is None:
            return []
        query_key = self._image_content_key(img_path)
        return [i for i, path in enumerate(self.image_paths)
                if self._image_content_key(path) == query_key]

    def _lookup_image_index_in_corpus(self, img_path) -> Optional[int]:
        indices = self._lookup_image_indices_in_corpus(img_path)
        return indices[0] if indices else None

    def _lookup_image_embedding_in_corpus(self, img_path, emb_name: str) -> Optional[np.ndarray]:
        idx = self._lookup_image_index_in_corpus(img_path)
        if idx is None:
            return None
        return np.asarray(self.get_embedding(emb_name)[idx], dtype=np.float32).copy()

    def search_by_image(self, img_path: str | Path, model: Literal['resnet', 'effnet', 'clip']=RETRIEVAL.DEFAULT_IMAGE, top_k: int=RETRIEVAL.DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        self.load_metadata()
        self.load_index_mapping()
        name_map = {'resnet': 'resnet50', 'effnet': 'efficientnet_b0', 'clip': 'clip_image'}
        emb_name = name_map[model]
        corpus = self.get_embedding(emb_name)
        query_indices = self._lookup_image_indices_in_corpus(img_path)
        excluded = set(query_indices)
        query_idx = query_indices[0] if query_indices else None
        if len(corpus) <= len(excluded):
            return []
        if query_idx is not None:
            qvec = np.asarray(corpus[query_idx], dtype=np.float32).copy()
        else:
            if model not in self._img_embedders_cache:
                self._img_embedders_cache[model] = get_image_embedder(model)
            embedder = self._img_embedders_cache[model]
            qvec = embedder.embed(img_path)
        limit = max(1, min(int(top_k), RETRIEVAL.DEFAULT_MAX_K))
        # Fetch replacements for the input and its exact-pixel copies.
        dists, idxs = self._kneighbors(emb_name, corpus, qvec, limit, extra_neighbors=len(excluded))
        sims = 1.0 - dists
        results = [self._build_result_row(int(i), float(s)) for i, s in zip(idxs, sims) if int(i) not in excluded]
        return sorted(results, key=lambda r: r['similarity'], reverse=True)[:limit]

    def search_by_text(self, text: str, model: Literal['tfidf', 'sbert', 'clip']=TEXT_MODELS.DEFAULT, top_k: int=RETRIEVAL.DEFAULT_TOP_K) -> List[Dict[str, Any]]:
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
        want_color, want_cat, want_gender, want_style, want_material = parse_query_attrs(corrected_text)
        want_article, article_category = _parse_query_article_type(text)
        if want_article is not None:
            want_cat = article_category
        text_for_expand = corrected_text
        if want_gender and want_gender not in _expand_vn_query(text_for_expand).lower():
            text_expanded = _expand_vn_query(text_for_expand) + f' {want_gender}'
        else:
            text_expanded = _expand_vn_query(text_for_expand)
        # Add the English catalog label for aliases such as "ba lô".
        if want_article and _article_type_key(want_article) not in _article_type_key(text_expanded):
            text_expanded += ' ' + want_article
        qvec = embedder.embed(text_expanded)
        corpus = self.get_embedding(emb_name)
        if model == 'tfidf':
            if qvec.shape[0] != corpus.shape[1]:
                raise ValueError('TF-IDF vectorizer và vector danh mục không khớp. Dừng ứng dụng rồi chạy: py -3.11 scripts/rebuild_tfidf.py')
            n = float(np.linalg.norm(qvec))
            if not np.isfinite(n) or n == 0.0:
                raise ValueError('Không có từ phù hợp trong bộ từ vựng TF-IDF. Hãy thử mô tả khác; nếu bộ từ vựng chưa được xây từ danh mục hiện tại, dừng ứng dụng rồi chạy: py -3.11 scripts/rebuild_tfidf.py')
            qvec = qvec / n
        if want_color or want_cat:
            qn = qvec / (np.linalg.norm(qvec) or 1.0)
            cn = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-09)
            sims_all = (cn @ qn.astype(np.float32)).astype(float)
            idxs = np.arange(len(corpus))
            sims = sims_all
        else:
            # Keep enough candidates to fill Top-K after removing duplicate images.
            dists, idxs = self._kneighbors(emb_name, corpus, qvec, top_k, extra_neighbors=len(corpus))
            sims = 1.0 - dists
        md = self.load_metadata()
        has_gender_col = 'gender' in md.columns
        want_article_key = _article_type_key(want_article) if want_article else None
        scored = []
        for i, s in zip(idxs, sims):
            boost = 0.0
            row = md.iloc[int(i)]
            row_color = str(row.get('color', '')).lower()
            col_exact = bool(want_color) and row_color == want_color
            col_near = bool(want_color) and (not col_exact) and row_color in _COLOR_SIMILAR.get(want_color, ())
            if col_exact:
                boost += 0.6
            elif col_near:
                boost += 0.35
            if want_cat and CATEGORIES.normalize(str(row.get('category', ''))) == want_cat:
                boost += 0.4
            if want_style and str(row.get('style', '')).lower() == want_style:
                boost += 0.25
            if want_material and str(row.get('material', '')).lower() == want_material:
                boost += 0.15
            if want_gender and has_gender_col and (str(row.get('gender', '')).lower() == want_gender):
                boost += 0.2
            scored.append((float(s) + boost, int(i), float(s)))
        scored.sort(reverse=True)

        def _key(t):
            row = md.iloc[t[1]]
            row_color = str(row.get('color', '')).lower()
            col_exact = bool(want_color) and row_color == want_color
            col_near = bool(want_color) and (not col_exact) and row_color in _COLOR_SIMILAR.get(want_color, ())
            col_fam = col_exact or col_near
            cat_ok = bool(want_cat) and CATEGORIES.normalize(str(row.get('category', ''))) == want_cat
            sty_ok = bool(want_style) and str(row.get('style', '')).lower() == want_style
            mat_ok = bool(want_material) and str(row.get('material', '')).lower() == want_material
            gen_ok = bool(want_gender) and has_gender_col and (str(row.get('gender', '')).lower() == want_gender)
            article_ok = bool(want_article_key) and _article_type_key(row.get('article_type', '')) == want_article_key
            return (cat_ok, article_ok, col_exact, col_fam, sty_ok, mat_ok, gen_ok, t[0])
        if want_cat or want_color or want_style or want_material or (want_gender and has_gender_col):
            scored.sort(key=_key, reverse=True)
        ranked_rows = (self._build_result_row(i, s) for _, i, s in scored)
        return self._unique_image_results(ranked_rows, top_k)

    def search_multimodal(self, img_path: Optional[str | Path]=None, text: Optional[str]=None, alpha: float=RETRIEVAL.FUSION_ALPHA_DEFAULT, top_k: int=RETRIEVAL.DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        self.load_metadata()
        self.load_index_mapping()
        query_indices = self._lookup_image_indices_in_corpus(img_path) if img_path is not None else []
        excluded = set(query_indices)
        components: List[Tuple[float, np.ndarray]] = []
        if img_path is not None:
            w_img = max(0.0, min(1.0, 1.0 - alpha))
            if w_img > 0:
                v = np.asarray(self.get_embedding('clip_image')[query_indices[0]], dtype=np.float32).copy() if query_indices else None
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
        if len(corpus) <= len(excluded):
            return []
        limit = max(1, min(int(top_k), RETRIEVAL.DEFAULT_MAX_K))
        dists, idxs = self._kneighbors('clip_image', corpus, q, limit, extra_neighbors=len(excluded))
        sims = 1.0 - dists
        results = [self._build_result_row(int(i), float(s)) for i, s in zip(idxs, sims) if int(i) not in excluded]
        return sorted(results, key=lambda r: r['similarity'], reverse=True)[:limit]

    def outfit_match(self, product_id: Any, target_category: str, top_k: int=RETRIEVAL.DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        """Suggest complementary items for a compatible audience and style."""
        import re

        self.load_metadata()
        self.load_index_mapping()
        df = self.metadata
        src_mask = df.id.astype(str) == str(product_id)
        if not src_mask.any():
            try:
                src_mask = df.id == int(product_id)
            except (TypeError, ValueError):
                pass
        if not src_mask.any():
            raise ValueError(f'product_id {product_id} not found')
        src = df[src_mask].iloc[0]
        limit = max(0, min(int(top_k), RETRIEVAL.DEFAULT_MAX_K))
        if limit == 0:
            return []

        def clean(value):
            value = str(value).strip().lower()
            return '' if value in ('', 'nan', 'none', 'null', 'unknown', 'n/a') else value

        def audience(item):
            # Kids can be labelled "unisex" or even "women" in the source CSV.
            # Read explicit age words from the product name, never from images.
            gender = clean(item.get('gender', ''))
            name = clean(item.get('product_name', ''))
            child = gender in ('boys', 'boy', 'girls', 'girl', 'kids', 'kid', 'children', 'child')
            child = child or bool(re.search(r'\b(?:kids?|children|child|boys?|girls?|bab(?:y|ies)|infants?|toddlers?)\b', name))
            if child:
                age = 'child'
                if gender in ('boys', 'boy') or re.search(r'\bboys?\b', name):
                    sex = 'male'
                elif gender in ('girls', 'girl') or re.search(r'\bgirls?\b', name):
                    sex = 'female'
                else:
                    sex = {'men': 'male', 'man': 'male', 'male': 'male',
                           'women': 'female', 'woman': 'female', 'female': 'female'}.get(gender, '')
                return age, sex
            sex = {'men': 'male', 'man': 'male', 'male': 'male',
                   'women': 'female', 'woman': 'female', 'female': 'female'}.get(gender, '')
            if not gender:
                if re.search(r'\b(?:men|man|male)\b', name):
                    sex = 'male'
                elif re.search(r'\b(?:women|woman|female)\b', name):
                    sex = 'female'
            age = 'adult' if sex or re.search(r'\b(?:men|women|adults?)\b', name) else ''
            return age, sex

        src_age, src_sex = audience(src)
        src_cat = CATEGORIES.normalize(src.get('category', 'other'))
        src_color = clean(src.get('color', ''))
        src_material = clean(src.get('material', ''))
        src_style = clean(src.get('style', ''))
        tgt_cat_norm = CATEGORIES.normalize(target_category)
        sub_indices_global = []
        for pos, (_, candidate) in enumerate(df.iterrows()):
            if str(candidate.id) == str(src.id):
                continue
            if RETRIEVAL.OUTFIT_MATCH_FILTER_CATEGORY and CATEGORIES.normalize(candidate.get('category', 'other')) != tgt_cat_norm:
                continue
            age, sex = audience(candidate)
            if src_age == 'adult' and age == 'child':
                continue
            if src_age == 'child' and age != 'child':
                continue
            if src_sex and sex and src_sex != sex:
                continue
            sub_indices_global.append(pos)
        if not sub_indices_global:
            return []

        # Keep the existing text representation and saved SBERT embeddings.
        qtext = f'{src_color} {src_material} {src_style} clothing for {src_cat} and {tgt_cat_norm}'
        if 'sbert' not in self._txt_embedders_cache:
            self._txt_embedders_cache['sbert'] = get_text_embedder('sbert')
        qvec = self._txt_embedders_cache['sbert'].embed(qtext)
        corpus_all = self.get_embedding('sbert')
        sub_corpus = np.asarray([corpus_all[i] for i in sub_indices_global], dtype=np.float32)
        # Rank all eligible items so style priority and duplicate removal can
        # fill Top-K without admitting an incompatible age/gender group.
        nn = NearestNeighbors(n_neighbors=len(sub_corpus), metric=RETRIEVAL.METRIC, algorithm=RETRIEVAL.ALGORITHM, n_jobs=1).fit(sub_corpus)
        dists, sub_idxs = nn.kneighbors(np.atleast_2d(qvec), n_neighbors=len(sub_corpus))
        scored = []
        for d, si in zip(dists[0], sub_idxs[0]):
            global_idx = sub_indices_global[int(si)]
            sim = 1.0 - float(d)
            row = self._build_result_row(global_idx, sim)
            tgt_color = clean(row.get('color', ''))
            tgt_material = clean(row.get('material', ''))
            tgt_style = clean(row.get('style', ''))
            style_match = bool(src_style) and src_style == tgt_style
            reasons = []
            if style_match:
                reasons.append(f'Phong cách {src_style} tương đồng')
            if src_color and src_color == tgt_color:
                reasons.append(f'Cùng màu {src_color}')
            if src_material and src_material == tgt_material:
                reasons.append(f'Cùng nhãn chất liệu {src_material} trong dữ liệu')
            if src_style and not style_match:
                reasons.append(f'Gợi ý bổ sung: chưa khớp phong cách {src_style}')
            if not reasons:
                reasons.append('Gợi ý theo điểm tương đồng văn bản')
            row['explanation'] = reasons
            scored.append((style_match, sim, row))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return self._unique_image_results((item[2] for item in scored), limit)


def tune_multimodal_alpha(retriever, query_items, alphas=(0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0), top_k=10):
    from src import metrics as M
    best = (0.5, -1.0)
    rows = []
    for a in alphas:
        aps = []
        for q in query_items:
            res = retriever.search_multimodal(img_path=q.get('img'), text=q.get('text'), alpha=a, top_k=top_k)
            pred = [x['id'] for x in res]
            aps.append(M.average_precision_at_k(pred, q.get('relevant', []), top_k))
        m = float(sum(aps) / max(1, len(aps)))
        rows.append({'alpha': a, 'map': m})
        if m > best[1]:
            best = (a, m)
    return {'best_alpha': best[0], 'best_map': best[1], 'rows': rows}
