import os
from functools import lru_cache
import cv2 as cv
import numpy as np
from .letters import normalize, unit
from .preprocess import CELL, ink, printed_lines
from .sheet_reader import cell_pictures, decide

# (letter, group, dots_count, position)
LETTERS = [
    ("ا", "alef", 0, None),     ("ب", "beh", 1, "below"),   ("ت", "beh", 2, "above"),
    ("ث", "beh", 3, "above"),   ("ج", "jeem", 1, "below"),  ("ح", "jeem", 0, None),
    ("خ", "jeem", 1, "above"),  ("د", "dal", 0, None),      ("ذ", "dal", 1, "above"),
    ("ر", "reh", 0, None),      ("ز", "reh", 1, "above"),   ("س", "seen", 0, None),
    ("ش", "seen", 3, "above"),  ("ص", "sad", 0, None),      ("ض", "sad", 1, "above"),
    ("ط", "tah", 0, None),      ("ظ", "tah", 1, "above"),   ("ع", "ain", 0, None),
    ("غ", "ain", 1, "above"),   ("ف", "feh", 1, "above"),   ("ق", "feh", 2, "above"),
    ("ك", "kaf", 0, None),      ("ل", "lam", 0, None),      ("م", "meem", 0, None),
    ("ن", "beh", 1, "above"),   ("ه", "heh", 0, None),      ("و", "waw", 0, None),
    ("ي", "beh", 2, "below"),
]
#هون اخدنا شكل الحرف لحالو لانو احيانا عم نحتاج نتعامل مع الاحرف لحالها من دون اضافات
ALPHABET = [l[0] for l in LETTERS]
#هون عم نعمل غروبات للحروف مشان لما نحلل شكل الحرف نعرف لانو مجموعة ينتمي
GROUPS = list(dict.fromkeys(l[1] for l in LETTERS))
# 504 body + 504 full + 2 x 504 grayscale = 2016.
GRAY_SIGMAS = (1., 3.)
DOT_WEIGHT = 0.1      
# other spellings of the same letter in a word list -> one of the 28 letters
SAME = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه"}

def is_arabic(words):
    return any("\u0600" <= ch <= "\u06ff" for w in words for ch in w)
#عم نوحد اشكال لحروف وعم نشيل التشكيل والتطويل مشان نا ياثرو
def clean(word):
    out = "".join(SAME.get(ch, ch) for ch in word)
    return "".join(ch for ch in out if not ("\u064b" <= ch <= "\u065f" or ch in "\u0670\u0640"))

def pieces(mask):
    n, labels, st, cen = cv.connectedComponentsWithStats(mask)         
    return _parts(labels, st, cen, np.arange(1, n))


def _parts(labels, st, cen, ids):
    # نستفيد من المكونات المحسوبة سابقاً بعد استبعاد عناصر الحواف.
    if not len(ids):
        return None, [], None
    order = ids[np.argsort(-st[ids, cv.CC_STAT_AREA])]
    b = order[0]
    bx, by, bw, bh, barea = st[b]
    dots, keep = [], [b]
    for i in order[1:]:
        x, y, w, h, area = st[i]
        if not 0.01 * barea <= area <= 0.6 * barea:
            continue
        cx, cy = cen[i]
        if bx - 0.3 * bw <= cx <= bx + 1.3 * bw and by - bh <= cy <= by + 2 * bh:
            dots.append((float(cx), float(cy), int(area)))
            keep.append(i)
    body = cv.compare(labels, int(b), cv.CMP_EQ)
    if not dots:
        return body, dots, body
    lookup = np.zeros(len(st), np.uint8)
    lookup[keep] = 255
    return body, dots, lookup[labels]

def dot_side(dots, body):
    if not dots:
        return None
    _, top, _, height = cv.boundingRect(body)
    middle = top + (height - 1) / 2
    y = sum(d[1] * d[2] for d in dots) / sum(d[2] for d in dots)
    return "above" if y < middle else "below"

def noise_of(cell):
    """مقدار ضجيج الكاميرا داخل الخلية (الانحراف المعياري بالدرجات الرمادية).
    منقارن كل بكسل مع بكسل بعيد عنه 3 أعمدة: على الورقة البيضا الفرق بيناتهم ضجيج فقط.
    والوسيط ما بيتأثر بالبكسلات القليلة الواقعة على حواف الحرف."""
    diff = np.abs(cell[::2, 3:].astype(np.float32) - cell[::2, :-3])
    return float(np.median(diff)) / 0.6745 / 1.41

def sharpen(cell):
    """شحذ الحواف (Unsharp Masking): منضيف على الصورة الفرق بينها وبين نسختها المنعمة،
    فبترجع النقاط المتلاصقة بصور الكاميرا تنفصل عن بعضها. متوسط الحروف الصحيحة بخطوط ما
    شافها القارئ ارتفع من 94.9 إلى 96.0 بالمية، وعلى إطارات الفيديو الحقيقية حوالي نقطة.
    ما منستخدمه لما يكون في ضجيج، لأنه بيكبّره."""
    return cv.addWeighted(cell, 2, cv.GaussianBlur(cell, (0, 0), 3), -1, 0)  # [L2/3 · cell 20]

#هي الدالة بتستقبل الخلية من الشبكة (و noise هو ضجيجها إذا كان محسوب من قبل)
def segment(cell, noise=None):
    # نقص 3 بكسلات من كل طرف عند حجم خلية 48
    m = CELL // 14  
    noise = noise_of(cell[m:-m, m:-m]) if noise is None else noise
    # كبرنا المنطقة المتبقية ثلاث مرات بكل اتجاه باستخدام Bicubic Interpolation
    roi = cv.resize(cell[m:-m, m:-m], None, fx=3, fy=3, interpolation=cv.INTER_CUBIC) 
    # تنعيم خفيف قبل التحويل، لأن حبيبات الضجيج كانت تنقرا كأنها نقاط
    roi = cv.GaussianBlur(roi, (0, 0), 2)
     # تحويل الصورة إلى Binary Image
    binary = cv.adaptiveThreshold(roi, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 31, 5)
    # شرط تاني: الحبر لازم يكون أغمق من الورقة بشكل واضح، وبفرق أكبر من ضجيج هالخلية نفسها
    # (العتبة المتكيفة لحالها بتعتبر أي تغير صغير على الورقة البيضا حبراً)
    values = np.sort(roi[::4, ::4], axis=None)
    darkest, paper = float(values[len(values) // 100]), float(values[len(values) * 85 // 100])
    limit = paper - max(0.18 * (paper - darkest), 2 * noise)
    binary[roi >= limit] = 0
        # هون استخدمنا Connected Components
    # الفكرة أننا بدنا نتأكد أولاً من وجود مكون مناسب قريب من مركز الخلية، قبل ما نكمل عملية التعرف.
    n, labels, st, cen = cv.connectedComponentsWithStats(binary)      
    mid = binary.shape[0] / 2
    keep = [i for i in range(1, n) if st[i, cv.CC_STAT_AREA] > 40
            and np.abs(cen[i] - mid).max() < 0.33 * binary.shape[0]]
    if not keep:
        return None
  #     هون استخدمنا Border Component Filtering.
# الفكرة أن المكونات الملامسة لحدود الصورة ممكن تكون أجزاءً من حروف مجاورة أو خطوط الشبكة.
# لذلك منستبعدها، ولكن مع استثناء المكونات المركزية التي حددناها بالمرحلة السابقة
    H, W = binary.shape
    x, y, w, h = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
    inside = (x > 0) & (y > 0) & (x + w < W) & (y + h < H)
    inside[keep] = True
    inside[0] = False
    #فصل الجسم عن النقاط
    body, dots, full = _parts(labels, st, cen, np.flatnonzero(inside))
    return None if body is None else (body, dots, full)

TEMPLATE_FILE = os.path.join(os.path.dirname(__file__), "arabic_templates.npz")
if os.path.exists(TEMPLATE_FILE):
    with np.load(TEMPLATE_FILE) as data:
        GLYPH, GLYPH_W = data["glyph"], data["glyph_width"]


@lru_cache(maxsize=1)
def _banks():
    # نحتفظ بالقوالب الأصلية على القرص ونولّد النسخ الإضافية في الذاكرة مرة واحدة.
    with np.load(TEMPLATE_FILE) as data:
        ids, bodies, fulls = data["index"], data["body"], data["full"]
    if len(ids) != 252 or not np.array_equal(ids, np.tile(np.arange(len(LETTERS)), 9)):
        raise ValueError("Use the original arabic_templates.npz with 252 pairs.")
    extra_body, extra_full = [], []
    for template in fulls:
        small = cv.resize(template, (12, 12), interpolation=cv.INTER_AREA)
        large = cv.resize(small, (96, 96), interpolation=cv.INTER_CUBIC)
        _, mask = cv.threshold(large, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        body, _, full = pieces(mask)
        extra_body.append(normalize(body))
        extra_full.append(normalize(full))
    ids = np.tile(ids, 2)
    bodies = np.vstack((bodies, np.stack(extra_body)))
    fulls = np.vstack((fulls, np.stack(extra_full)))
    gray = [_normalize_gray(cv.GaussianBlur(t, (0, 0), sigma))
            for sigma in GRAY_SIGMAS for t in fulls]
    groups = np.array([GROUPS.index(row[1]) for row in LETTERS])
    return (np.stack([unit(t) for t in bodies]), np.stack([unit(t) for t in fulls]),
            np.stack(gray), ids, groups)


def dot_penalty(i, dots, side):
    _, _, n, where = LETTERS[i]
    if (n > 0) != (len(dots) > 0):
        return DOT_WEIGHT                     
    p = 0.0
    if n and where != side:
        p += DOT_WEIGHT                      
    if len(dots) > n:
        p += DOT_WEIGHT  # زيادة العدد دليل ضد الحروف ذات النقاط الأقل
    return p

def _normalize_gray(ink):
    ink = ink.astype(np.float32)
    mask = np.uint8(ink > 0.18 * ink.max())
    x, y, w, h = cv.boundingRect(mask)
    if not w or not h:
        return np.zeros(1024, np.float32)
    crop = ink[y:y+h, x:x+w]
    return unit(cv.resize(crop, (32, 32), interpolation=cv.INTER_AREA))


def _best(features, bank, indices, count):
    # كل صف خلية، وكل عمود قالب. نحتفظ بأعلى درجة لكل مجموعة أو حرف.
    scores = np.stack(features) @ bank.T
    # القوالب مرتبة حسب الأبجدية في كل خط وكل مستوى تنعيم.
    n = len(LETTERS)
    by_letter = scores.reshape(len(features), -1, n).max(axis=1)
    if count == n:
        return by_letter
    best = np.full((len(features), count), -np.inf, np.float32)
    for letter, group in enumerate(indices[:n]):
        np.maximum(best[:, group], by_letter[:, letter], out=best[:, group])
    return best


def _scores(cells):
    """(أرقام الخلايا اللي فيها حرف، درجات الحروف الـ28 لكل وحدة منها)"""
    bodies, fulls, gray, penalties, positions = [], [], [], [], []
    for i, img in enumerate(cells):
        m = CELL // 14
        noise = noise_of(img[m:-m, m:-m])
        if noise < 4:
            img = sharpen(img)
        parts = segment(img, noise)
        if parts is None:
            continue
        body, dots, full = parts
        side = dot_side(dots, body)
        positions.append(i)
        bodies.append(unit(normalize(body)))
        fulls.append(unit(normalize(full)))
        roi = img[m:-m, m:-m].astype(np.float32)
        # منشيل الضجيج من الصورة الرمادية، وإلا بيكبر الصندوق المحيط بالحرف وبتنزاح المقارنة
        dark = cv.GaussianBlur(np.maximum(0, np.median(roi) - roi), (0, 0), .6 if noise < 4 else 1.2)
        gray.append(_normalize_gray(dark if noise < 4 else np.maximum(0, dark - 1.2 * noise)))
        penalties.append([dot_penalty(j, dots, side) for j in range(len(LETTERS))])
    if not positions:
        return positions, np.zeros((0, len(LETTERS)), np.float32)

    B, F, G, ids, groups = _banks()
    # نحدد درجة كل مجموعة من الجسم ثم نرتب الأحرف باستخدام القالب الكامل والنقاط.
    group = _best(bodies, B, groups[ids], len(GROUPS))
    binary = _best(fulls, F, ids, len(LETTERS))
    grayscale = _best(gray, G, np.tile(ids, len(GRAY_SIGMAS)), len(LETTERS))
    return positions, (.25 * group[:, groups] + .20 * binary + .55 * grayscale
                       - .25 * np.asarray(penalties, np.float32))


def _top3(count, positions, scores):
    """أفضل 3 حروف لكل خلية، و "?" للخلية اللي ما فيها حرف."""
    answers = [[("?", 0.0)] * 3 for _ in range(count)]
    for i, row in zip(positions, scores):
        answers[i] = [(ALPHABET[j], float(row[j])) for j in np.argsort(-row, kind="stable")[:3]]
    return answers


def read_cells(cells):
    return _top3(len(cells), *_scores(cells))


def read_cell(cell):
    return read_cells([cell])[0]


SURE_TURN = .75      # متوسط درجات الاتجاه الصحيح على إطارات الفيديو .77-.89، والاتجاه الغلط لحد .68


def turns(warped):
    """اتجاهات الورقة (0-3 أرباع دورة) اللي بتستاهل القراءة. قراءة الورقة كاملة بالاتجاهات
    الأربعة بتاخد 3 ثواني، لهيك منقرا 32 خلية فقط من كل اتجاه: الحروف المقلوبة ما بتشبه القوالب."""
    score = []
    for k in range(4):
        turned = np.rot90(warped, -k)
        cells = [turned[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL].copy()
                 for r in range(turned.shape[0] // CELL) for c in range(turned.shape[1] // CELL)
                 if (r + c) % 8 == 0]
        _, best = _scores(cells)
        score.append(float(best.max(axis=1).mean()) if len(best) else 0.0)
        if score[k] > SURE_TURN:
            yield k
            return
    yield int(np.argmax(score))


def read_sheet(warped, wanted=None):
    """(درجات الحروف الـ28 لكل خلية: rows x cols x 28، صور الخلايا) من إطار واحد.
    wanted: مصفوفة True للخلايا المطلوبة فقط، لأن الخلايا اللي خلص التصويت عليها ما في داعي
    نعيد قراءتها. الخلية اللي ما انقرت أو ما فيها حرف درجاتها أصفار."""
    rows, cols = warped.shape[0] // CELL, warped.shape[1] // CELL
    pictures = cell_pictures(warped)
    # قطع من إطار الشبكة كانت تدخل على خلايا الأطراف وتنقرا كأنها جزء من الحرف:
    # منمسحها ومنعبي مكانها من لون الورقة حواليها
    lines = printed_lines(ink(warped))
    if lines is not None:
        warped = cv.inpaint(warped, lines, 3, cv.INPAINT_TELEA)
    places = np.argwhere(np.ones((rows, cols)) if wanted is None else wanted)
    found, best = _scores([warped[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL] for r, c in places])
    scores = np.zeros((rows, cols, len(LETTERS)), np.float32)
    if found:
        r, c = places[found].T
        scores[r, c] = best
    return scores, pictures


def read_grid(warped):
    """أفضل 3 مرشحين (حرف، درجة) لكل خلية. الحروف المشكوك فيها منقارنها من جديد بالحروف الواضحة
    من نفس الورقة، لأنها بنفس الخط تماماً (sheet_reader.use_own_letters)."""
    return decide(*read_sheet(warped), ALPHABET)


FORMS_FILE = os.path.join(os.path.dirname(__file__), "arabic_forms.npz")
ALONE_AFTER = set("ادذرزو") | {"لا"}        # حروف ما بتتصل باللي بعدها


@lru_cache(maxsize=1)
def _forms():
    """صور أشكال الحروف حسب موقعها: لحالو، بأول الكلمة، بنصها، بآخرها (evaluate/make_arabic_forms.py)."""
    with np.load(FORMS_FILE) as data:
        return data["pictures"], data["advance"], int(data["pen"])


@lru_cache(maxsize=256)
def word_image(word, height=24):
    """صورة كلمة عربية بحروف متصلة (أبيض على أسود)، لأن putText ما بتعرف تكتب عربي."""
    names, tokens = ALPHABET + ["لا"], []
    for ch in clean(word):
        if ch == "ا" and tokens and tokens[-1] == "ل":
            tokens[-1] = "لا"                      # اللام والألف بيصيروا شكل واحد
        elif ch in names:
            tokens.append(ch)
    if not tokens:
        return np.zeros((height, 1), np.uint8)
    pictures, advance, pen = _forms()
    shapes = []
    for i, name in enumerate(tokens):
        before = i > 0 and tokens[i - 1] not in ALONE_AFTER
        after = i + 1 < len(tokens) and name not in ALONE_AFTER
        # 0 لحالو، 1 بأول الكلمة، 2 بنصها، 3 بآخرها
        shapes.append((names.index(name), 2 if before and after else 3 if before else 1 if after else 0))
    x = sum(advance[s] for s in shapes)
    row = np.zeros((pictures.shape[2], x + pictures.shape[3]), np.uint8)
    for s in shapes:                               # من اليمين لليسار
        x -= advance[s]
        part = row[:, x:x + pictures.shape[3]]
        np.maximum(part, pictures[s], out=part)
    xs = np.flatnonzero(row.any(axis=0))
    row = row[:, xs[0]:xs[-1] + 1]
    return cv.resize(row, (max(1, row.shape[1] * height // row.shape[0]), height),  # [L1 · cell 18]
                     interpolation=cv.INTER_AREA)


def warm_up():
    """Build the Arabic banks once in the camera worker."""
    cv.setNumThreads(1)
    return tuple(len(bank) for bank in _banks()[:3])
