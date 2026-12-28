"""
B2: البحث عن الكلمات ذات المسارات المنعطفة.

يعتمد على:
- Trie: لمعرفة ما إذا كان تسلسل الحروف الحالي
  يمكن أن يكون بداية لكلمة مطلوبة
- Backtracking: لتجربة المسارات الممكنة بين
  الخلايا الثمانية المجاورة دون تكرار أي خلية

البحث لازم يخلص بزمن إطار واحد، بس عدد المسارات بينفجر إذا كانت حروف الورقة
قليلة التنوع (بشبكة 16×16 كلها A كان البحث يضل شغال أكتر من 25 ثانية). لهيك:
- الكلمة اللي حروفها مو موجودة بالعدد الكافي على الورقة ما منبحث عنها أصلاً
- منحفظ MAX_PATHS مسار لكل كلمة على الأكثر
- من كل خلية بداية منعمل MAX_STEPS خطوة على الأكثر
"""
from collections import Counter

# الحركات الثمانية الممكنة بين الخلايا المجاورة
NEIGHBOR_DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

# مفتاح خاص يدل على أن الكلمة انتهت عند هذه العقدة
WORD_END = "*"

MAX_PATHS = 100   # ما حدا رح يقلّب بالمفتاح n أكتر من هيك
MAX_STEPS = 200   # على الورقتين الحقيقيتين 16×16 أصعب خلية بداية احتاجت 28 خطوة


def build_trie(words):
    """
    بناء شجرة Trie من قائمة الكلمات

    كل حرف يمثل عقدة وتخزن نهاية الكلمة
    باستخدام WORD_END
    """
    trie = {}
    for word in words:
        node = trie
        for letter in word:
            node = node.setdefault(letter, {})
        # نحتفظ بالكلمة نفسها عند نهاية مسارها
        node[WORD_END] = word
    return trie


def get_cell_letter(cell):
    """أفضل حرف للخلية (إنكليزي أو عربي)، أو None إذا ما انقرت."""
    return cell[0][0] if cell and cell[0][0] != "?" else None


def get_neighbors(row, col, rows, cols):
    """
    إرجاع مواقع الجيران الثمانية للخلية الحالية
    مع استبعاد المواقع الواقعة خارج حدود الشبكة
    """
    return [(row + dr, col + dc) for dr, dc in NEIGHBOR_DIRECTIONS
            if 0 <= row + dr < rows and 0 <= col + dc < cols]


def count_turns(path):
    """كم مرة بيغير المسار اتجاهه (0 = خط مستقيم)."""
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    return sum(a != b for a, b in zip(steps, steps[1:]))


def find_all_paths(cells, words):
    """
    البحث عن جميع المسارات الممكنة للكلمات المطلوبة
    باستخدام Trie و Backtracking. المسار الأكثر استقامة أولاً.
    """
    rows, cols = len(cells), len(cells[0])

    # استخراج حرف كل خلية مرة وحدة قبل بدء البحث، وكذلك جيرانها
    letters = {(r, c): get_cell_letter(cells[r][c]) for r in range(rows) for c in range(cols)}
    neighbors = {(r, c): get_neighbors(r, c, rows, cols) for r, c in letters}

    # تخزين جميع المسارات المكتشفة لكل كلمة
    words = list(dict.fromkeys(w.strip().upper() for w in words if w.strip()))
    found = {word: [] for word in words}

    # الكلمة ممكنة فقط إذا كان على الورقة عدد كافي من كل حرف من حروفها
    available = Counter(letters.values())
    trie = build_trie(w for w in words if not Counter(w) - available)

    # منع تخزين نفس المسار أكثر من مرة (الكلمة اللي بتنقرا متل بعضها من الطرفين
    # بتطلع مرتين على نفس الخلايا: من أولها ومن آخرها)
    recorded = set()
    path = []        # خلايا المسار الحالي بالترتيب، وكل خلية بتنستخدم مرة وحدة فقط
    steps = 0

    def backtrack(cell, node):
        nonlocal steps
        steps += 1
        path.append(cell)

        # إذا وصلنا لنهاية كلمة منسجل المسار
        word = node.get(WORD_END)
        if word and len(found[word]) < MAX_PATHS:
            key = min(tuple(path), tuple(reversed(path)))
            if key not in recorded:
                recorded.add(key)
                found[word].append(list(path))

        # منجرب بس الجيران اللي حرفهم بيكمل بداية كلمة مطلوبة
        for neighbor in neighbors[cell]:
            following = node.get(letters[neighbor])
            if following is not None and neighbor not in path and steps < MAX_STEPS:
                backtrack(neighbor, following)

        # التراجع حتى نقدر نجرب مسارات تانية
        path.pop()

    # تجربة بدء البحث من كل خلية حرفها بداية كلمة مطلوبة
    for cell, letter in letters.items():
        if letter in trie:
            steps = 0
            backtrack(cell, trie[letter])

    return {word: sorted(paths, key=count_turns) for word, paths in found.items()}
