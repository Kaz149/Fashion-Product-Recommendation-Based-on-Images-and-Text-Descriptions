from __future__ import annotations
import os
import re
import sys
import unicodedata

try:
    import _bootstrap_env  # noqa: F401
except ImportError:
    from pathlib import Path as _Path
    _root = str(_Path(__file__).resolve().parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)
    import _bootstrap_env  # noqa: F401
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple, Literal, Optional
PROJECT_ROOT: Path = Path(__file__).parent.resolve()

@dataclass
class PATHS:
    PROJECT_ROOT: Path = PROJECT_ROOT
    DATA_RAW_IMAGES: Path = PROJECT_ROOT / 'data' / 'raw' / 'images'
    DATA_CUSTOM_DIR: Path = PROJECT_ROOT / 'data' / 'custom'
    DATA_CUSTOM_METADATA: Path = PROJECT_ROOT / 'data' / 'custom' / 'metadata.csv'
    DATA_CUSTOM_HUMAN_LABELS: Path = PROJECT_ROOT / 'data' / 'custom' / 'human_labeled.csv'
    DATA_CUSTOM_FILENAME_MAP: Path = PROJECT_ROOT / 'data' / 'custom' / 'filename_to_category.json'
    DATA_CUSTOM_GARMENT_MAP: Path = PROJECT_ROOT / 'data' / 'custom' / 'filename_to_garment.json'
    DATA_PROCESSED_DIR: Path = PROJECT_ROOT / 'data' / 'processed'
    DATA_PROCESSED_IMAGES: Path = PROJECT_ROOT / 'data' / 'processed' / 'images'
    DATA_PROCESSED_METADATA: Path = PROJECT_ROOT / 'data' / 'processed' / 'metadata.csv'
    DATA_PROCESSED_GROUND_TRUTH: Path = PROJECT_ROOT / 'data' / 'processed' / 'ground_truth.pkl'
    DATA_EMBEDDINGS_DIR: Path = PROJECT_ROOT / 'data' / 'embeddings'
    EMB_RESNET50: Path = PROJECT_ROOT / 'data' / 'embeddings' / 'resnet50_embeddings.npy'
    EMB_EFFNET_B0: Path = PROJECT_ROOT / 'data' / 'embeddings' / 'efficientnet_b0_embeddings.npy'
    EMB_CLIP_IMAGE: Path = PROJECT_ROOT / 'data' / 'embeddings' / 'clip_image_embeddings.npy'
    EMB_TFIDF: Path = PROJECT_ROOT / 'data' / 'embeddings' / 'tfidf_embeddings.npy'
    EMB_SBERT: Path = PROJECT_ROOT / 'data' / 'embeddings' / 'sbert_embeddings.npy'
    EMB_CLIP_TEXT: Path = PROJECT_ROOT / 'data' / 'embeddings' / 'clip_text_embeddings.npy'
    EMB_INDEX_MAPPING: Path = PROJECT_ROOT / 'data' / 'embeddings' / 'index_mapping.pkl'
    EMB_MANIFEST: Path = PROJECT_ROOT / 'data' / 'embeddings' / 'embedding_manifest.json'
    DATA_RESULTS_DIR: Path = PROJECT_ROOT / 'data' / 'results'
    MODELS_DIR: Path = PROJECT_ROOT / 'models'
    TFIDF_VECTORIZER: Path = PROJECT_ROOT / 'models' / 'tfidf_vectorizer.pkl'
    REPORTS_DIR: Path = PROJECT_ROOT / 'reports'
    REPORTS_FIGURES_DIR: Path = PROJECT_ROOT / 'reports' / 'figures'
    ERROR_ANALYSIS_MD: Path = PROJECT_ROOT / 'reports' / 'error_analysis.md'
    TESTS_DIR: Path = PROJECT_ROOT / 'tests'
    USER_STATE_DIR: Path = PROJECT_ROOT / 'data' / 'user_state'

    def ensure_all(self) -> None:
        for p in [self.DATA_RAW_IMAGES, self.DATA_CUSTOM_DIR, self.DATA_PROCESSED_DIR, self.DATA_PROCESSED_IMAGES, self.DATA_EMBEDDINGS_DIR, self.DATA_RESULTS_DIR, self.MODELS_DIR, self.REPORTS_DIR, self.REPORTS_FIGURES_DIR, self.TESTS_DIR]:
            p.mkdir(parents=True, exist_ok=True)

    def ensure_user_state(self) -> None:
        self.USER_STATE_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class IMAGE_MODELS:
    AVAILABLE: Tuple[str, ...] = ('resnet', 'effnet', 'clip')
    DEFAULT: str = 'resnet'
    DIMS: Dict[str, int] = field(default_factory=lambda: {'resnet': 2048, 'effnet': 1280, 'clip': 512})

@dataclass
class TEXT_MODELS:
    AVAILABLE: Tuple[str, ...] = ('tfidf', 'sbert', 'clip')
    DEFAULT: str = 'sbert'
    DIMS: Dict[str, int] = field(default_factory=lambda: {'tfidf': 5000, 'sbert': 384, 'clip': 512})
    SBERT_NAME: str = 'paraphrase-multilingual-MiniLM-L12-v2'
    TFIDF_MAX_FEATURES: int = 5000
    TFIDF_NGRAM: Tuple[int, int] = (1, 2)
    TFIDF_MIN_DF: int = 1
    STOP_WORDS = None

@dataclass
class CLIP:
    MODEL_NAME: str = 'ViT-B-32'
    PRETRAINED: str = 'laion2b_s34b_b79k'

@dataclass
class TRAINING:
    RANDOM_SEED: int = 42
    BATCH_SIZE: int = 32

@dataclass
class RETRIEVAL:
    DEFAULT_TOP_K: int = 10
    # The cap used to be 20, which made "show me every white shirt" impossible
    # even when the catalog had more matches. Brute-force cosine over a few
    # thousand rows is cheap, so allow a full page of matches.
    DEFAULT_MAX_K: int = 100
    DEFAULT_IMAGE: Literal['resnet', 'effnet', 'clip'] = 'resnet'
    DEFAULT_TEXT: Literal['tfidf', 'sbert', 'clip'] = 'sbert'
    METRIC: Literal['cosine'] = 'cosine'
    ALGORITHM: Literal['brute', 'ball_tree', 'kd_tree', 'auto'] = 'brute'
    FUSION_ALPHA_DEFAULT: float = 0.5
    OUTFIT_MATCH_FILTER_CATEGORY: bool = True

@dataclass
class SCORE_CALIBRATION:
    # Raw cosine is not comparable across models or query lengths: a two-word
    # TF-IDF query peaks around 0.4 while CLIP text sits near 0.85, so printing
    # cosine*100 as "match %" showed 1% for perfectly sensible results.
    # Each tuple is the p10..p90 range of "best relevant item" similarity,
    # measured on the 115 short validation queries (scripts/08_calibrate_match.py).
    DEFAULTS: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        'text:tfidf': (0.29, 0.59),
        'text:sbert': (0.58, 0.79),
        'text:clip': (0.79, 0.92),
        'image:resnet': (0.55, 0.82),
        'image:effnet': (0.67, 0.90),
        'image:clip': (0.64, 0.92),
        'hybrid': (0.25, 0.85),
        'default': (0.0, 1.0),
    })



def fold_text(value: object) -> str:
    
    text = unicodedata.normalize('NFD', str('' if value is None else value))
    text = ''.join(ch for ch in text if unicodedata.category(ch) != 'Mn')
    return text.replace('đ', 'd').replace('Đ', 'd').strip().lower()

# (trigger phrase, garment_type) — phrases are already folded (no diacritics) and
# are matched longest-first so 'quan jean' beats 'quan', 't-shirt' beats 'shirt'.
GARMENT_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ('dress shirt', 'dress_shirt'), ('office shirt', 'dress_shirt'), ('formal shirt', 'dress_shirt'),
    ('ao so mi', 'dress_shirt'), ('so mi', 'dress_shirt'), ('somi', 'dress_shirt'), ('shirt', 'dress_shirt'),
    ('t-shirt', 't_shirt'), ('t shirt', 't_shirt'), ('tshirt', 't_shirt'), ('tee', 't_shirt'),
    ('ao thun', 't_shirt'), ('thun', 't_shirt'),
    ('polo shirt', 'polo_shirt'), ('ao polo', 'polo_shirt'), ('polo', 'polo_shirt'),
    ('blouse', 'blouse'), ('ao kieu', 'blouse'),
    ('hoodie', 'hoodie'), ('ao hoodie', 'hoodie'),
    ('sweatshirt', 'sweatshirt'), ('ao ni', 'sweatshirt'),
    ('sweater', 'sweater'), ('ao len', 'sweater'),
    ('jacket', 'jacket'), ('ao khoac', 'jacket'), ('khoac', 'jacket'),
    ('trench coat', 'coat'), ('coat', 'coat'), ('mang to', 'coat'),
    ('vest', 'vest'), ('gilet', 'vest'),
    ('jeans', 'jeans'), ('jean', 'jeans'), ('denim pants', 'jeans'), ('quan jean', 'jeans'), ('quan bo', 'jeans'),
    ('short pants', 'shorts'), ('shorts', 'shorts'), ('short', 'shorts'), ('quan short', 'shorts'), ('quan dua', 'shorts'),
    ('joggers', 'joggers'), ('jogger', 'joggers'), ('quan jogger', 'joggers'),
    ('leggings', 'leggings'), ('legging', 'leggings'),
    ('chinos', 'chinos'), ('chino', 'chinos'), ('quan chino', 'chinos'),
    ('trousers', 'trousers'), ('trouser', 'trousers'), ('pants', 'trousers'), ('pant', 'trousers'),
    ('quan tay', 'trousers'), ('quan au', 'trousers'), ('quan dai', 'trousers'),
    ('maxi skirt', 'skirt'), ('skirt', 'skirt'), ('chan vay', 'skirt'),
    ('evening gown', 'gown'), ('gown', 'gown'), ('dam da hoi', 'gown'),
    ('dress', 'dress'), ('vay lien', 'dress'), ('dam', 'dress'), ('vay', 'dress'), ('dams', 'dress'),
    ('running shoe', 'sneakers'), ('sneakers', 'sneakers'), ('sneaker', 'sneakers'),
    ('giay the thao', 'sneakers'),
    ('boots', 'boots'), ('boot', 'boots'), ('bot', 'boots'),
    ('sandals', 'sandals'), ('sandal', 'sandals'), ('xang dan', 'sandals'),
    ('loafers', 'loafers'), ('loafer', 'loafers'), ('giay luoi', 'loafers'),
    ('high heels', 'heels'), ('heels', 'heels'), ('cao got', 'heels'),
    ('slippers', 'slippers'), ('slipper', 'slippers'), ('dep', 'slippers'),
    ('backpack', 'backpack'), ('ba lo', 'backpack'),
    ('tote bag', 'tote_bag'), ('tote', 'tote_bag'),
    ('clutch', 'clutch'),
    ('wallet', 'wallet'), ('vi da', 'wallet'),
    ('handbag', 'handbag'), ('purse', 'handbag'), ('tui xach', 'handbag'), ('tui deo', 'handbag'),
    ('bra', 'bra'), ('ao nguc', 'bra'),
    ('lingerie', 'lingerie'), ('do lot nu', 'lingerie'),
    ('briefs', 'briefs'), ('quan lot', 'briefs'),
)

_GARMENT_KEYWORDS_SORTED: Tuple[Tuple[str, str], ...] = tuple(
    sorted(GARMENT_KEYWORDS, key=lambda item: len(item[0]), reverse=True)
)

def match_garment(value: object, default: Optional[str] = None) -> Optional[str]:
    
    haystack = ' ' + re.sub(r'[^a-z0-9]+', ' ', fold_text(value)) + ' '
    for phrase, garment in _GARMENT_KEYWORDS_SORTED:
        if f' {phrase} ' in haystack:
            return garment
    return default


@dataclass
class CATEGORIES:
    FASHION: Tuple[str, ...] = ('shirt', 't-shirt', 'tshirt', 'tee', 'top', 'blouse', 'polo', 'sweater', 'hoodie', 'jacket', 'coat', 'trouser', 'pant', 'pants', 'jeans', 'jean', 'short', 'shorts', 'skirt', 'shoes', 'shoe', 'sneaker', 'sneakers', 'boot', 'boots', 'sandal', 'sandals', 'footwear', 'loafer', 'bag', 'purse', 'handbag', 'backpack', 'tote', 'clutch', 'wallet', 'watch', 'wristwatch', 'dress', 'gown', 'underwear', 'underpant', 'brief', 'bra', 'panties', 'lingerie')
    ALIAS: Dict[str, str] = field(default_factory=lambda: {'t-shirt': 'shirt', 'tshirt': 'shirt', 'tee': 'shirt', 'top': 'shirt', 'blouse': 'shirt', 'polo': 'shirt', 'sweater': 'shirt', 'hoodie': 'shirt', 'jacket': 'shirt', 'coat': 'shirt', 'pant': 'trouser', 'pants': 'trouser', 'jeans': 'trouser', 'jean': 'trouser', 'short': 'trouser', 'shorts': 'trouser', 'skirt': 'dress', 'shoe': 'shoes', 'sneaker': 'shoes', 'sneakers': 'shoes', 'boot': 'shoes', 'boots': 'shoes', 'sandal': 'shoes', 'sandals': 'shoes', 'footwear': 'shoes', 'loafer': 'shoes', 'purse': 'bag', 'handbag': 'bag', 'backpack': 'bag', 'tote': 'bag', 'clutch': 'bag', 'wallet': 'bag', 'wristwatch': 'watch', 'gown': 'dress', 'underpant': 'underwear', 'brief': 'underwear', 'bra': 'underwear', 'panties': 'underwear', 'lingerie': 'underwear'})
    VALID_FASHION: Tuple[str, ...] = ('shirt', 'trouser', 'shoes', 'bag', 'watch', 'dress', 'underwear')
    OUTFIT_MAP: Dict[str, Tuple[str, ...]] = field(default_factory=lambda: {'shirt': ('trouser', 'shoes'), 'trouser': ('shirt', 'shoes'), 'shoes': ('trouser', 'shirt'), 'dress': ('shoes', 'bag'), 'bag': ('dress', 'shirt', 'trouser')})
    COLORS: Tuple[str, ...] = ('white', 'black', 'blue', 'navy', 'gray', 'pink', 'red', 'olive', 'brown', 'beige', 'green', 'yellow', 'purple', 'orange', 'cream', 'khaki', 'maroon', 'teal', 'cyan', 'mustard', 'coral', 'lavender', 'silver', 'charcoal', 'gold', 'mint')
    MATERIALS: Tuple[str, ...] = ('cotton', 'polyester', 'leather', 'denim', 'linen', 'canvas', 'silk', 'wool', 'suede', 'nylon', 'rubber', 'satin')
    STYLES: Tuple[str, ...] = ('casual', 'formal', 'sporty', 'office', 'vintage', 'minimalist', 'streetwear', 'elegant', 'classic', 'modern')
    # garment_type -> the coarse `category` it belongs to. The scan may only pick
    # a subtype inside the shelf an item already sits on, so a shoes photo can
    # never be labelled "jeans".
    SUB_GARMENTS: Dict[str, Tuple[str, ...]] = field(default_factory=lambda: {
        'shirt': ('dress_shirt', 't_shirt', 'polo_shirt', 'blouse', 'hoodie', 'sweatshirt', 'sweater', 'jacket', 'coat', 'vest'),
        'trouser': ('jeans', 'shorts', 'trousers', 'chinos', 'joggers', 'leggings'),
        'dress': ('dress', 'skirt', 'gown'),
        'shoes': ('sneakers', 'boots', 'sandals', 'loafers', 'heels', 'slippers'),
        'bag': ('handbag', 'backpack', 'tote_bag', 'clutch', 'wallet'),
        'watch': ('wristwatch',),
        'underwear': ('briefs', 'bra', 'lingerie'),
    })
    # Vietnamese label shown in the UI chips / facet panel.
    GARMENT_LABELS: Dict[str, str] = field(default_factory=lambda: {
        'dress_shirt': 'Áo sơ mi', 't_shirt': 'Áo thun', 'polo_shirt': 'Áo polo', 'blouse': 'Áo blouse',
        'hoodie': 'Áo hoodie', 'sweatshirt': 'Áo nỉ', 'sweater': 'Áo len', 'jacket': 'Áo khoác',
        'coat': 'Áo măng tô', 'vest': 'Áo vest',
        'jeans': 'Quần jean', 'shorts': 'Quần short', 'trousers': 'Quần tây', 'chinos': 'Quần chinos',
        'joggers': 'Quần jogger', 'leggings': 'Quần legging',
        'dress': 'Váy liền', 'skirt': 'Chân váy', 'gown': 'Đầm dạ hội',
        'sneakers': 'Giày sneaker', 'boots': 'Bốt', 'sandals': 'Sandal', 'loafers': 'Giày lười',
        'heels': 'Giày cao gót', 'slippers': 'Dép',
        'handbag': 'Túi xách', 'backpack': 'Ba lô', 'tote_bag': 'Túi tote', 'clutch': 'Túi clutch', 'wallet': 'Ví',
        'wristwatch': 'Đồng hồ đeo tay',
        'briefs': 'Quần lót', 'bra': 'Áo ngực', 'lingerie': 'Đồ lót nữ',
    })
    # gt -> category, so legacy alias tables (t-shirt -> shirt, jeans -> trouser)
    # keep working and queries can infer the shelf from the subtype.
    GARMENT_BY_CATEGORY: Dict[str, str] = field(default_factory=lambda: {
        garment: category
        for category, garments in {
            'shirt': ('dress_shirt', 't_shirt', 'polo_shirt', 'blouse', 'hoodie', 'sweatshirt', 'sweater', 'jacket', 'coat', 'vest'),
            'trouser': ('jeans', 'shorts', 'trousers', 'chinos', 'joggers', 'leggings'),
            'dress': ('dress', 'skirt', 'gown'),
            'shoes': ('sneakers', 'boots', 'sandals', 'loafers', 'heels', 'slippers'),
            'bag': ('handbag', 'backpack', 'tote_bag', 'clutch', 'wallet'),
            'watch': ('wristwatch',),
            'underwear': ('briefs', 'bra', 'lingerie'),
        }.items()
        for garment in garments
    })

    def normalize(self, cat: str) -> str:
        if not cat:
            return 'other'
        c = cat.strip().lower()
        if c in self.ALIAS:
            return self.ALIAS[c]
        if c in self.FASHION:
            return c
        # A garment subtype is a valid answer too: 'jeans' lives on the trouser shelf.
        if c in self.GARMENT_BY_CATEGORY:
            return self.GARMENT_BY_CATEGORY[c]
        return 'other'

    def normalize_garment(self, garment: str, category: Optional[str] = None) -> str:
        
        shelf = self.normalize(category) if category else 'other'
        raw = fold_text(garment)
        if raw:
            token = re.sub(r'[^a-z0-9]+', '_', raw).strip('_')
            if token in self.GARMENT_BY_CATEGORY:
                return token if not category or self.GARMENT_BY_CATEGORY[token] == shelf else (shelf if shelf != 'other' else token)
            found = match_garment(garment)
            if found:
                return found if not category or self.GARMENT_BY_CATEGORY[found] == shelf else (shelf if shelf != 'other' else found)
        return shelf if shelf != 'other' else 'other'

    def match_garment(self, value: object) -> Optional[str]:
        return match_garment(value)

    def garment_label(self, garment: str) -> str:
        key = str(garment or '').strip().lower()
        return self.GARMENT_LABELS.get(key, key)

    def garments_for(self, category: str) -> Tuple[str, ...]:
        return self.SUB_GARMENTS.get(self.normalize(category), ())

@dataclass
class EVALUATION:
    RANDOM_SEED: int = 42
    QUERY_SET_RATIO: float = 0.15
    GT_MATCH_MIN_COUNT: int = 2
    GT_ATTRIBUTES: Tuple[str, ...] = ('color', 'material', 'style')
    K_LIST: Tuple[int, ...] = (1, 5, 10, 20)
    MAIN_K: int = 10

@dataclass
class ERROR_ANALYSIS:
    NUM_CASES: int = 25
    TYPES: Tuple[str, ...] = ('IMAGE_EMBEDDING_FAILURE', 'TEXT_METADATA_FAILURE', 'FUSION_ALPHA', 'GROUND_TRUTH_FLAW')
    ALPHA_TUNE_VALUES: Tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)

def _get_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return 'cuda'
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
    except Exception:
        pass
    return 'cpu'
DEVICE: str = os.environ.get('REC_DEVICE', _get_device())
PATHS = PATHS()
IMAGE_MODELS = IMAGE_MODELS()
TEXT_MODELS = TEXT_MODELS()
CLIP = CLIP()
TRAINING = TRAINING()
RETRIEVAL = RETRIEVAL()
CATEGORIES = CATEGORIES()
EVALUATION = EVALUATION()
ERROR_ANALYSIS = ERROR_ANALYSIS()
SCORE_CALIBRATION = SCORE_CALIBRATION()
__all__ = ['PROJECT_ROOT', 'DEVICE', 'PATHS', 'IMAGE_MODELS', 'TEXT_MODELS', 'CLIP', 'TRAINING', 'RETRIEVAL', 'CATEGORIES', 'EVALUATION', 'ERROR_ANALYSIS']
