
import time
import unittest

from ar_wordsearch.free_path import MAX_PATHS, count_turns, find_all_paths
from ar_wordsearch.search import right_way_up

class TestFreePathSearch(unittest.TestCase):

    def test_finds_turning_word(self):
        """التأكد من إيجاد كلمة تحتاج إلى تغيير اتجاه الحركة."""

        cells = [
            [[("C", 0.99)] , [("A", 0.99)], [("X", 0.99)]],
            [[("X", 0.99)] , [("T", 0.99)], [("X", 0.99)]],
            [[("X", 0.99)] , [("X", 0.99)], [("X", 0.99)]]
        ]

        results = find_all_paths(cells, ["CAT"])

        self.assertEqual(len(results["CAT"]), 1)
        self.assertEqual(
            results["CAT"][0],
            [(0, 0), (0, 1), (1, 1)]
        )

    def test_does_not_reuse_same_cell(self):
        """التأكد من عدم استخدام الخلية نفسها مرتين."""

        cells = [
            [[("A", 0.99)], [("B", 0.99)]]
        ]

        results = find_all_paths(cells, ["ABA"])

        self.assertEqual(results["ABA"], [])

    def test_finds_multiple_paths(self):
        """التأكد من اكتشاف أكثر من مسار للكلمة نفسها."""

        cells = [
            [[("C", 0.99)], [("A", 0.99)], [("T", 0.99)]],
            [[("X", 0.99)], [("X", 0.99)], [("X", 0.99)]],
            [[("C", 0.99)], [("A", 0.99)], [("T", 0.99)]]
        ]

        results = find_all_paths(cells, ["CAT"])

        self.assertEqual(len(results["CAT"]), 2)


    def test_16x16_grid_with_10_words(self):
        """اختبار البحث عن 10 كلمات ضمن شبكة 16×16 وقياس الزمن."""

        words = [
            "CAT",
            "DOG",
            "BIRD",
            "HOUSE",
            "CAMERA",
            "PIXEL",
            "TRACK",
            "IMAGE",
            "FOCUS",
            "SENSOR"
        ]

        # إنشاء شبكة 16×16 مملوءة بحرف Z
        cells = [
            [[("Z", 0.99)] for _ in range(16)]
            for _ in range(16)
        ]

        # وضع كل كلمة في صف مستقل.
        for row, word in enumerate(words):
            for col, letter in enumerate(word):
                cells[row][col] = [(letter, 0.99)]

        # قياس زمن تنفيذ البحث
        start_time = time.perf_counter()

        results = find_all_paths(cells, words)

        elapsed_time = time.perf_counter() - start_time

        # التأكد من اكتشاف الكلمات العشر
        for word in words:
            self.assertTrue(
                results[word],
                f"Word {word} was not found"
            )

        print("\n16x16 Performance Test:")
        print("Grid size: 16x16")
        print(f"Number of words: {len(words)}")
        print(f"Found words: {sum(bool(results[w]) for w in words)}")
        print(f"Execution time: {elapsed_time * 1000:.3f} ms")


    def test_16x16_turning_paths(self):
        """اختبار اكتشاف كلمات منعطفة ضمن شبكة 16×16."""

        words = ["CAT", "DOG", "SUN"]

        # إنشاء شبكة 16×16
        cells = [
            [[("Z", 0.99)] for _ in range(16)]
            for _ in range(16)
        ]

        # CAT: حركة أفقية ثم عمودية
        cells[1][1] = [("C", 0.99)]
        cells[1][2] = [("A", 0.99)]
        cells[2][2] = [("T", 0.99)]

        # DOG: حركة عمودية ثم قطرية
        cells[5][5] = [("D", 0.99)]
        cells[6][5] = [("O", 0.99)]
        cells[7][6] = [("G", 0.99)]

        # SUN: حركة قطرية ثم أفقية
        cells[10][10] = [("S", 0.99)]
        cells[11][11] = [("U", 0.99)]
        cells[11][12] = [("N", 0.99)]

        start_time = time.perf_counter()

        results = find_all_paths(cells, words)

        elapsed_time = time.perf_counter() - start_time

        # التأكد من اكتشاف الكلمات الثلاث
        for word in words:
            self.assertTrue(
                results[word],
                f"Turning word {word} was not found"
            )

        print("\n16x16 Turning Paths Test:")
        print(f"Found words: {sum(bool(results[w]) for w in words)}")
        print(f"Execution time: {elapsed_time * 1000:.3f} ms")

    def test_time_is_bounded_on_a_sheet_with_few_letters(self):
        """شبكة كلها A تقريباً: عدد المسارات هائل، بس البحث لازم يخلص بسرعة."""
        cells = [[[("A", 0.99)] for _ in range(16)] for _ in range(16)]
        cells[8][8] = [("B", 0.99)]
        start = time.perf_counter()
        results = find_all_paths(cells, ["AAAAAAAAB", "AAAA", "ABBA"])
        self.assertLess(time.perf_counter() - start, 1.0)      # كان أكتر من 25 ثانية
        self.assertEqual(len(results["AAAA"]), MAX_PATHS)
        self.assertTrue(results["AAAAAAAAB"])
        self.assertEqual(results["ABBA"], [])                  # في حرف B واحد فقط

    def test_straightest_path_first_and_palindrome_once(self):
        cells = [[[(ch, 0.99)] for ch in row] for row in ("LEVEL", "XXTXX", "CAXXX", "XXTXX")]
        self.assertEqual(len(find_all_paths(cells, ["LEVEL"])["LEVEL"]), 1)
        turns = [count_turns(p) for p in find_all_paths(cells, ["CAT"])["CAT"]]
        self.assertEqual(turns, sorted(turns))

    def test_arabic_letters(self):
        cells = [[[(ch, 0.9)] for ch in row] for row in ("بكض", "ضلس")]
        self.assertEqual(find_all_paths(cells, ["بكلس"])["بكلس"], [[(0, 0), (0, 1), (1, 1), (1, 2)]])

    def test_one_bent_word_does_not_prove_the_rotation(self):
        """كلمة وحدة بمسار حر ممكن تطلع بالصدفة، أما المستقيمة الطويلة فلا."""
        hits = {"CAMERA": [([(0, 0)], 0)], "PIXEL": [], "KERNEL": [], "BLUR": []}
        self.assertTrue(right_way_up(hits))
        self.assertFalse(right_way_up(hits, free_path=True))


if __name__ == "__main__":
    unittest.main()
