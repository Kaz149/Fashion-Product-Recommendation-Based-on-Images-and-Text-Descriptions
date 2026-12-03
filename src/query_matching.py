"""Match words in search requests to the catalog’s published attributes."""
from functools import lru_cache
import re

_VN2EN = {'ao thun': 't-shirt shirt', 'áo thun': 't-shirt shirt', 'ao so mi': 'shirt', 'áo sơ mi': 'shirt', 'quan jean': 'jeans trouser denim', 'quần jean': 'jeans trouser denim', 'quan': 'trouser pants', 'quần': 'trouser pants', 'vay': 'dress skirt', 'váy': 'dress skirt', 'dam': 'dress', 'đầm': 'dress', 'giay': 'shoes sneaker', 'giày': 'shoes sneaker', 'tui xach': 'handbag bag', 'túi xách': 'handbag bag', 'den': 'black', 'đen': 'black', 'trang': 'white', 'trắng': 'white', 'do': 'red', 'đỏ': 'red', 'xanh la': 'green', 'xanh lá': 'green', 'xanh duong': 'blue', 'xanh dương': 'blue', 'xanh navy': 'navy', 'xanh đen': 'navy', 'navy': 'navy', 'xanh': 'blue', 'vang': 'yellow', 'vàng': 'yellow', 'nau': 'brown', 'nâu': 'brown', 'hong': 'pink', 'hồng': 'pink', 'cam': 'orange', 'tim': 'purple', 'tím': 'purple', 'xam': 'gray', 'xám': 'gray', 'ghi': 'gray', 'oliue': 'olive', 'olive': 'olive', 'o liu': 'olive', 'xanh rêu': 'olive', 'xanh reu': 'olive', 'be': 'beige', 'kem': 'beige', 'cotton': 'cotton', 'jean': 'denim jeans', 'da': 'leather', 'nam': 'men', 'nu': 'women', 'nữ': 'women'}

_VN2EN.update({
    'van phong': 'office', 'văn phòng': 'office',
    'cong so': 'formal office', 'công sở': 'formal office',
    'dao pho': 'casual', 'dạo phố': 'casual',
    'the thao': 'sporty', 'thể thao': 'sporty',
    'du tiec': 'elegant', 'dự tiệc': 'elegant',
    'thanh lich': 'elegant', 'thanh lịch': 'elegant',
    'toi gian': 'minimalist', 'tối giản': 'minimalist',
    'co dien': 'classic', 'cổ điển': 'classic',
    'hien dai': 'modern', 'hiện đại': 'modern',
    'kaki': 'khaki',
    'do dam': 'maroon', 'đỏ đậm': 'maroon',
    'xanh ngoc': 'teal', 'xanh ngọc': 'teal',
    'xanh cyan': 'cyan',
    'vang mu tat': 'mustard', 'vàng mù tạt': 'mustard',
    'san ho': 'coral', 'san hô': 'coral',
    'tim nhat': 'lavender', 'tím nhạt': 'lavender',
    'bac': 'silver', 'bạc': 'silver',
    'xam den': 'charcoal', 'xám đen': 'charcoal',
    'vang dong': 'gold', 'vàng đồng': 'gold',
    'xanh bac ha': 'mint', 'xanh bạc hà': 'mint',
})


def _strip_accents(s: str) -> str:
    import unicodedata
    return ''.join((c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn'))

_COLORS_EN = ('black', 'white', 'red', 'blue', 'navy', 'green', 'yellow', 'pink', 'brown', 'beige', 'gray', 'grey', 'olive', 'purple', 'orange', 'cream', 'khaki', 'maroon', 'teal', 'cyan', 'mustard', 'coral', 'lavender', 'silver', 'charcoal', 'gold', 'mint')
_STYLES_EN = ('casual', 'formal', 'sporty', 'office', 'vintage', 'minimalist', 'streetwear', 'elegant', 'classic', 'modern')
_MATERIALS_EN = ('cotton', 'polyester', 'leather', 'denim', 'linen', 'canvas', 'silk', 'wool', 'suede', 'nylon', 'rubber', 'satin')

_CAT_WORDS = {'shirt': ('thun', 'sơ mi', 'so mi', 'somi', 'áo', 'ao', 'shirt', 't-shirt', 'tee', 'blouse'), 'trouser': ('quần', 'quan', 'jean', 'trouser', 'pants', 'pant', 'denim'), 'dress': ('váy', 'vay', 'đầm', 'dam', 'dress', 'skirt', 'gown'), 'shoes': ('giày', 'giay', 'shoe', 'shoes', 'sneaker', 'boot', 'sandal'), 'bag': ('túi', 'tui', 'xách', 'xach', 'bag', 'handbag', 'backpack', 'tote'), 'watch': ('đồng hồ', 'dong ho', 'watch'), 'underwear': ('đồ lót', 'do lot', 'underwear', 'lingerie', 'bra')}
_GENDER_WORDS = {'men': ('nam', 'men', 'male', 'man', 'ông'), 'women': ('nữ', 'nu', 'women', 'female', 'woman', 'bà'), 'kids': ('trẻ em', 'tre em', 'kid', 'kids', 'child')}

def _autocorrect_query(text: str) -> tuple[str, list[str]]:
    """Normalize known spellings; never guess an attribute from an arbitrary word."""
    import re

    # Keep subtype words (shorts, jeans, sneakers, handbags, t-shirt, etc.)
    # so encoding and the displayed query retain their original meaning.
    # Remaining aliases preserve the category vocabulary without fuzzy
    # substitutions such as floral -> formal or short -> shirt.
    replacements = {
        'grey': 'gray', 'oliue': 'olive',
        'shirts': 'shirt',
        'pant': 'trouser', 'pants': 'trouser', 'trousers': 'trouser',
        'shoe': 'shoes',
        'bags': 'bag',
        'dresses': 'dress', 'watches': 'watch',
        'sport': 'sporty',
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

    corrected = pattern.sub(replace, text)
    # Keep familiar Vietnamese labels on screen without translating English brands.
    accents = {
        'ao so mi': 'áo sơ mi', 'ao thun': 'áo thun', 'giay the thao': 'giày thể thao',
        'quan jean': 'quần jean', 'tui xach': 'túi xách', 'xanh duong': 'xanh dương',
        'xanh la': 'xanh lá', 'xanh reu': 'xanh rêu', 'van phong': 'văn phòng',
        'cong so': 'công sở', 'the thao': 'thể thao', 'du tiec': 'dự tiệc', 'dao pho': 'dạo phố',
    }
    for plain, accented in accents.items():
        corrected = re.sub(r'(?<!\w)' + plain + r'(?!\w)', accented, corrected, flags=re.I)
    return corrected, fixes

@lru_cache(maxsize=512)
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
        'da lộn': 'suede', 'da lon': 'suede', 'áo': 'shirt', 'ao': 'shirt',
        'túi': 'bag', 'tui': 'bag', 'đồng hồ': 'watch', 'dong ho': 'watch',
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
        match = re.search(r'(?<!\w)' + label_pattern + r'\s*[:=]\s*([^.;|\n]+)',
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
    if style is None and contains('sports'):
        style = 'sporty'
    return color, category, gender, style, material

def _article_type_key(value) -> str:
    """Normalize catalog type labels and Vietnamese query phrases."""
    import re
    text = _strip_accents(str(value)).lower().replace('đ', 'd')
    return re.sub(r'[\s_-]+', ' ', text).strip()

@lru_cache(maxsize=512)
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
    field = re.search(r'(?<!\w)article[\s_]+type\s*[:=]\s*([^.;|\n]+)',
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


def clean(value):
    value = str(value).strip().lower()
    return '' if value in ('', 'nan', 'none', 'null', 'unknown', 'n/a', '<na>') else value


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

def compatible_audience(source, candidate):
    age, sex = source
    other_age, other_sex = audience(candidate)
    if age == 'adult' and other_age == 'child':
        return False
    if age == 'child' and other_age != 'child':
        return False
    return not (sex and other_sex and sex != other_sex)
