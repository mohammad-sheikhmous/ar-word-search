"""The application (studio/): the steps of the lab, the game, new sheets, sources and the windows."""
import glob
import os
import re
import sys
import tempfile
import time
import unittest
from unittest import mock

import cv2 as cv
import numpy as np

try:
    from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt
    from PySide6.QtGui import QEnterEvent, QFocusEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QAbstractButton, QApplication
except ImportError:
    raise unittest.SkipTest("PySide6 is not installed: the windows are optional")

from ar_wordsearch.overlay import palette, project
from ar_wordsearch.search import find_all, load_words, search_free_paths
from studio import examples, maker, sheet_print, sounds, texts, theme
from studio.board import Board
from studio.cover import CoverSheet
from studio.engine import around
from studio.game import MACHINE, PLAYER, Game, line_between
from studio.media import Media, TRIAL, kind_of, read_picture, write_picture
from studio.notes import Note, written
from studio.pipeline import GREEN, RED, Pipeline, shares
from studio.report_page import save_report
from studio.solver import Solved, nearest_cell, spots
from tests.synth import bent_sheet, sheet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "ROBOT"]


def application():
    app = QApplication.instance() or QApplication([])
    theme.load_fonts()
    return app


class TestPipeline(unittest.TestCase):
    """The lab must show what the program does, not something similar."""

    @classmethod
    def setUpClass(cls):
        cls.app = application()                  # Qt draws the letters of the boards

    def compare(self, frame, words, free_path=False):
        pipeline = Pipeline(frame, words, free_path)
        steps = list(pipeline.run())
        solved = Solved(frame, words, free_path)
        self.assertEqual((len(pipeline.cells), len(pipeline.cells[0])), (len(solved.matrix), len(solved.matrix[0])))
        self.assertEqual(["".join(c[0][0] for c in row) for row in pipeline.cells], solved.matrix)
        self.assertEqual(pipeline.hits, solved.hits)
        self.assertEqual(steps[-1].name, "project")
        return pipeline, [s.name for s in steps]

    def test_same_result_as_the_program(self):
        for name, words in (("example_2.jpg", "words.txt"), ("Low-light Examples/3.jpg", "words.txt"),
                            ("Arabic Examples/arabic_13.png", "Arabic Examples/arabic_13.txt")):
            with self.subTest(picture=name):
                picture, words = read_picture(os.path.join(EXAMPLES, name)), load_words(os.path.join(EXAMPLES, words))
                pipeline, _ = self.compare(picture, words)
                for cell in (cell for row in pipeline.cells for cell in row):              # as the lab shows them
                    scores = [score for _, score in shares(cell)]
                    self.assertEqual(scores, sorted(scores, reverse=True))
                    self.assertTrue(0 <= min(scores) and max(scores) <= 1, scores)

    def test_free_path(self):
        folder = os.path.join(EXAMPLES, "Other Tests", "test_images")
        self.compare(read_picture(os.path.join(folder, "16.jpg")), load_words(os.path.join(folder, "words_16.txt")), True)

    def test_bent_paper_takes_the_other_way(self):
        _, names = self.compare(bent_sheet(10, 3, WORDS[:4]), WORDS[:4])
        self.assertIn("mesh", names)
        self.assertNotIn("corners", names)

    def test_without_a_grid_it_stops_and_says_so(self):
        steps = list(Pipeline(np.full((480, 640, 3), 200, np.uint8), WORDS).run())
        self.assertEqual((steps[-1].name, steps[-1].status), ("mesh", "fail"))

    def test_a_click_finds_its_cell_in_every_picture(self):
        pipeline = Pipeline(sheet(12, 10, 0, 0, WORDS), WORDS)
        for step in pipeline.run():
            for view in step.views if pipeline.cells is not None else ():
                if view.space:
                    x, y = np.mean(pipeline.place_in(view, 2, 3), axis=0)
                    self.assertEqual(tuple(pipeline.cell_at(view, x, y)), (2, 3), (step.name, view.name))

    def test_report(self):
        pipeline = Pipeline(sheet(12, 0, 0, 0, WORDS), WORDS)
        steps = list(pipeline.run())
        with tempfile.TemporaryDirectory() as folder:
            page = save_report(pipeline, steps, "ورقة <1>", folder)
            with open(page, encoding="utf-8") as f:
                html = f.read()
            self.assertNotIn("<1>", html)
            for name in re.findall(r'src="([^"]+)"', html):
                self.assertTrue(os.path.isfile(os.path.join(os.path.dirname(page), name)), name)

    def test_the_numbers_over_a_picture_are_also_in_its_file(self):
        picture = np.zeros((200, 300, 3), np.uint8)
        out = written(picture, [Note("1", 60, 50, GREEN), Note("12×12", 200, 120, RED)])
        self.assertEqual(picture.max(), 0)                                         # the lab writes them itself
        for x, y, tone in ((60, 50, GREEN), (200, 120, RED)):
            near = out[y - 11:y + 12, x - 11:x + 12].reshape(-1, 3).astype(int)
            self.assertGreater((np.abs(near - tone).max(axis=1) < 12).mean(), .3)
        self.assertEqual(out[150:, :150].max(), 0)


class TestBoard(unittest.TestCase):
    """The machine view: a tile lies on every letter, and those of a found word have its ink."""

    def check(self, frame, words):
        application()
        solved, colors, board, view = Solved(frame, words), palette(len(words), ink=True), Board(), frame.copy()
        self.assertTrue(all(solved.hits[w] for w in words))
        board.update(solved, solved.hits, words, colors)
        project(view, board, solved.quad, solved.rows, solved.cols)
        black = [int(theme.BLACK[i:i + 2], 16) for i in (5, 3, 1)]
        ink = {cell: color for word, color in reversed([*zip(words, colors)]) for path, _ in solved.hits[word] for cell in path}
        places = spots(solved)
        corners = places - .33 * (np.gradient(places, axis=0) + np.gradient(places, axis=1))   # no letter reaches so far
        for cell in np.ndindex(places.shape[:2]):
            x, y = np.int32(np.round(corners[cell]))
            np.testing.assert_allclose(view[y, x], ink.get(cell, black), atol=12, err_msg=str(cell))

    def test_flat_paper(self):
        self.check(sheet(12, 10, 0, 0, WORDS), WORDS)

    def test_bent_paper(self):
        self.check(bent_sheet(10, 3, WORDS[:4]), WORDS[:4])

    def test_a_sheet_that_lies_on_its_side(self):
        self.check(np.ascontiguousarray(np.rot90(sheet(12, 0, 0, 0, WORDS))), WORDS)

    def test_the_view_goes_near_to_the_grid(self):
        size, room, points = (1280, 720), (960, 540), np.float32([[400, 300], [560, 310], [555, 470], [390, 455]])
        x, y, wide, high = around(points, size, room)
        self.assertTrue((points >= (x, y)).all() and (points <= (x + wide, y + high)).all())
        self.assertAlmostEqual(wide / high, room[0] / room[1], places=4)
        self.assertLess(high, 200)
        for shift in ((-390, -300), (700, 240)):                                   # never beyond the picture
            x, y, wide, high = around(points + shift, size, room)
            self.assertTrue(min(x, y) >= 0 and x + wide <= size[0] and y + high <= size[1])


class TestGame(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.places = {"CAT": [[(0, 0), (0, 1), (0, 2)]], "HORSE": [[(1, 0), (2, 1), (3, 2), (4, 3), (5, 4)]], "OWL": []}

    def game(self, mode="time", level="medium"):
        game = Game(["CAT", "HORSE", "OWL"], self.places, mode, level, clock=lambda: self.now)
        game.start()
        return game

    def test_find_and_win(self):
        game = self.game()
        self.assertEqual(game.find([(0, 2), (0, 1), (0, 0)]), ("found", "CAT"))        # from its end
        self.assertEqual(game.find([(0, 0), (0, 1), (0, 2)]), ("again", "CAT"))
        self.assertEqual(game.find([(0, 0), (0, 1)])[0], "wrong")
        self.assertFalse(game.not_there("HORSE"))
        self.assertTrue(game.not_there("OWL"))
        game.find(self.places["HORSE"][0])
        self.assertTrue(game.over and game.won)
        self.assertEqual(game.misses, 2)

    def test_the_clock_stands_still_in_a_pause(self):
        game = self.game()
        self.now = 5
        game.pause()
        self.now = 50
        self.assertEqual(game.elapsed, 5)
        game.start()
        self.now = 52
        self.assertEqual(game.elapsed, 7)

    def test_machine_takes_words_in_time(self):
        game = self.game("machine", "hard")
        claimed = []
        for self.now in range(0, 60):
            word = game.tick()
            if word:
                claimed.append((word, self.now))
        self.assertEqual(claimed, [("HORSE", 8), ("CAT", 16), ("OWL", 24)])           # the absent one last
        self.assertEqual((game.count(MACHINE), game.won, game.stars), (3, False, 0))

    def test_giving_up_is_no_win(self):
        game = self.game()
        game.give_up()
        self.assertTrue(game.over)
        self.assertFalse(game.won)
        self.assertEqual(game.count(PLAYER), 0)

    def test_a_hint_stays_with_its_word(self):
        game = self.game()
        self.assertEqual(game.hint(), game.hint())
        self.assertEqual(game.hints, 1)

    def test_line_snaps_to_eight_directions(self):
        self.assertEqual(line_between((0, 0), (1, 5), 8, 8), [(0, c) for c in range(6)])
        self.assertEqual(line_between((4, 4), (1, 1), 8, 8), [(4, 4), (3, 3), (2, 2), (1, 1)])
        self.assertEqual(line_between((0, 0), (9, 9), 4, 4), [(i, i) for i in range(4)])


class TestMaker(unittest.TestCase):
    def test_every_word_stands_once_and_the_decoy_never(self):
        for language in ("ar", "en"):
            words = maker.THEMES[language]["vision"]
            for seed in range(6):
                for winding in (False, True):
                    with self.subTest(language=language, seed=seed, winding=winding):
                        out = maker.make(words[:8], 12, "hard", words[8:9], winding, seed)
                        for word, path in out.places.items():
                            self.assertEqual("".join(out.letters[r][c] for r, c in path), word)
                        for word in out.decoys:
                            self.assertFalse(find_all(word, out.cells()) if not winding else
                                             search_free_paths(out.cells(), [word])[word])

    def test_easy_words_run_in_reading_direction(self):
        for language, along in (("en", (0, 1)), ("ar", (0, -1))):
            out = maker.make(maker.THEMES[language]["nature"][:6], 12, "easy", seed=2)
            for path in out.places.values():
                self.assertIn((path[1][0] - path[0][0], path[1][1] - path[0][1]), (along, (1, 0)))

    def test_too_many_words(self):
        with self.assertRaises(maker.NoRoom):
            maker.make(["ABCDEFGHIJ"], 8)

    def test_the_program_reads_the_printed_sheet(self):
        application()
        for language in ("ar", "en"):
            for size in (8, 12, 16):
                with self.subTest(language=language, size=size):
                    words = [w for w in maker.THEMES[language]["nature"] if len(w) <= 6][:6]
                    out = maker.make(words, size, seed=size, title="TITLE")
                    for listed in (True, False):                     # the whole page, and the one for playing
                        solved = Solved(sheet_print.to_picture(out, words=listed), out.words)
                        self.assertEqual(solved.matrix, ["".join(line) for line in out.letters])
                        self.assertTrue(all(solved.hits[w] for w in out.words))


class TestMedia(unittest.TestCase):
    def test_kinds(self):
        for path, kind in (("0", "camera"), ("a.MP4", "video"), (TRIAL + "x.png", "trial"), ("صورة.JPG", "pictures"),
                           (EXAMPLES, "pictures"), ("words.txt", "words"), ("a.docx", None)):
            self.assertEqual(kind_of(path), kind, path)

    def test_arabic_file_names(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ورقة الحروف.png")
            picture = np.random.default_rng(0).integers(0, 255, (40, 60, 3), np.uint8)
            self.assertTrue(write_picture(path, picture))
            self.assertTrue(np.array_equal(Media(path).read(), picture))
            self.assertIsNone(read_picture(os.path.join(folder, "لا يوجد.png")))
            with self.assertRaises(IOError):
                Media(os.path.join(folder, "none.mp4"))

    def test_seek_in_a_video(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "gray.avi")
            out = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
            for i in range(20):
                out.write(np.full((120, 160, 3), 12 * i, np.uint8))
            out.release()
            media = Media(path)
            self.assertEqual(media.length, 20)
            for i in (15, 3, 4, 19, 0):
                media.seek(i)
                self.assertAlmostEqual(float(media.read().mean()), 12 * i, delta=4)
                self.assertEqual(media.position, i)
            media.close()

    def test_nearest_letter(self):
        frame = sheet(12, 10, 0, 0, WORDS)
        solved = Solved(frame, WORDS)
        places = spots(solved)
        for cell in ((0, 0), (5, 7), (11, 11)):
            self.assertEqual(nearest_cell(places, *places[cell]), cell)
        self.assertIsNone(nearest_cell(places, 0, 0))


class TestTexts(unittest.TestCase):
    def test_both_languages_are_complete(self):
        for key, value in texts.TEXTS.items():
            self.assertEqual(len(value), 2, key)
            self.assertTrue(all(value), key)
            self.assertEqual(*(sorted(re.findall(r"{(\w+)}", text)) for text in value), key)

    def test_every_text_exists(self):
        for path in glob.glob(os.path.join(ROOT, "studio", "**", "*.py"), recursive=True):
            with open(path, encoding="utf-8") as f:
                for key in re.findall(r'\btr\("([\w.]+)"[,)]', f.read()):
                    self.assertIn(key, texts.TEXTS, path)


class TestLook(unittest.TestCase):
    def tearDown(self):
        texts.use("ar")
        theme.use("light")

    def test_every_text_has_enough_contrast(self):
        """At least 4.5 : 1, on every page and in both looks (WCAG 2.2, level AA)."""
        def light(name):
            c = theme.color(name)
            parts = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in (c.redF(), c.greenF(), c.blueF())]
            return np.dot(parts, (.2126, .7152, .0722)) + .05
        pairs = [(text, "panel") for text in ("ink", "ink2", "ink3", "bad", "accent")] + [
            (text, "cell") for text in ("ink", "ink2", "accent")] + [(text, theme.BLACK) for text in (theme.FAINT, "hue")] + [
            ("ink", "over"), ("ink", "stage"), ("on_desk", "desk"), ("on_mark", "mark"), (theme.BLACK, "hue")]
        for look in theme.THEMES:
            theme.use(look)
            for page in theme.HUES:
                theme.enter(page)
                for text, block in pairs:
                    low, high = sorted((light(text), light(block)))
                    self.assertGreater(high / low, 4.5, (look, page, text, block))

    def test_the_sheet_on_the_cover_is_not_transparent(self):
        application()
        for look in theme.THEMES:
            theme.use(look)
            cover = CoverSheet({name: name.upper() for name in ("solve", "play", "lab", "make")}, "en")
            cover.mark({"solve": 1, "play": 1}, {"solve": .3})
            self.assertEqual(cover.show((300, 200), (150, 100), 240, (20, 10, 5), (9, 9, 9))[..., 3].min(), 255, look)

    def test_the_strokes_on_the_cover_do_not_depend_on_the_way(self):
        """Only the places that have changed are drawn again: this gives the same as all at once."""
        application()
        words = {name: texts.tr("home.word." + name) for name in ("solve", "play", "lab", "make")}
        slowly, once, all_ = CoverSheet(words, "ar"), CoverSheet(words, "ar"), dict.fromkeys(words, 1)
        for grown, strong in (({"solve": .4}, {}), ({"solve": 1, "play": .7}, {}), (all_, {}), (all_, {"lab": .3, "play": .3}),
                              (all_, {"solve": .3, "play": .6, "make": .3})):
            slowly.mark(grown, strong)
        once.mark(grown, strong)
        self.assertGreater(np.count_nonzero(np.any(once.page != once.print, axis=2)), 50000)
        self.assertTrue(np.array_equal(slowly.page, once.page))

    def test_every_icon_can_be_drawn(self):
        application()
        for name in theme._shapes():
            image = theme.pixmap(name, theme.BLACK, 24).toImage()
            ink = sum(image.pixelColor(x, y).alpha() > 128 for x in range(24) for y in range(24))
            self.assertGreater(ink, 40, name)

    def test_a_point_on_the_cover_leads_back_to_its_letter(self):
        """Forward with H and back with its inverse, for several positions of the paper."""
        application()
        for language in ("ar", "en"):
            texts.use(language)
            words = {name: texts.tr("home.word." + name) for name in ("solve", "play", "lab", "make")}
            cover = CoverSheet(words, language)
            for name, word in words.items():
                self.assertEqual("".join(cover.letters[r][c] for r, c in cover.paths[name]), word)
            for angles in ((0, 0, 0), (27, 15, -9), (35, -25, 14)):
                cover.show((900, 697), (386, 392), 880, angles, (0, 0, 0))
                for name, path in cover.paths.items():
                    for cell in path:
                        x, y = cv.perspectiveTransform(np.float32([[cover._middle(cell)]]), cover.H)[0, 0]
                        self.assertIn(cell, cover.paths[cover.name_at(x, y)])             # two words can share it
                self.assertEqual(cover.name_at(-300, -300), "")


class TestWindows(unittest.TestCase):
    """The real application, but never shown on the screen. No text may be wider than its place."""

    @classmethod
    def setUpClass(cls):
        from studio.session import Session, Settings
        from studio.window import Window
        cls.app = application()
        cls.folder = tempfile.TemporaryDirectory()
        settings = Settings(QSettings(os.path.join(cls.folder.name, "test.ini"), QSettings.IniFormat))
        settings["sound"] = False
        cls.session = Session(settings)
        cls.window = Window(cls.session)
        cls.window.setAttribute(Qt.WA_DontShowOnScreen)
        cls.window.resize(1366, 697)
        cls.window.show()

    @classmethod
    def tearDownClass(cls):
        cls.window.close()
        cls.app.processEvents()
        cls.folder.cleanup()
        texts.use("ar")

    def setUp(self):
        self.errors, self.hook, self.too_wide = [], sys.excepthook, set()
        sys.excepthook = lambda *error: self.errors.append(error)
        write = theme.write

        def watched(painter, area, text, size, tone="ink", weight=500, face=theme.TEXT, *others, **more):
            if 0 < area.width() < theme.advance(text, size, weight, face) - 3:
                self.too_wide.add(text)
            write(painter, area, text, size, tone, weight, face, *others, **more)
        self.watch = mock.patch.object(theme, "write", watched)
        self.watch.start()

    def tearDown(self):
        sys.excepthook = self.hook
        self.watch.stop()
        self.assertEqual(self.errors, [])
        self.assertEqual(self.too_wide, set())

    def wait(self, condition, seconds=25):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            if condition():
                return
            time.sleep(.005)
        self.fail("nothing happened")

    def counts(self, condition):
        """All numbers that the word list shows until a condition holds."""
        panel, seen = self.window.pages["solve"].words, []

        def look():
            if seen[-1:] != [panel.count.value]:
                seen.append(panel.count.value)
            return condition()
        self.wait(look)
        return seen

    def open_example(self, name):
        """Returns the solve page, with all lines drawn."""
        example, solve = next(e for e in examples.available() if e.name == name), self.window.pages["solve"]
        self.window.open_example(example)
        self.wait(lambda: solve.shot and solve.done and len(solve.done) == sum(map(bool, solve.shot.hits.values())))
        return solve

    def drag(self, page, path):
        points = [page.stage.place(*page.shot.spots[cell]).toPoint() for cell in path]
        QTest.mousePress(page.stage, Qt.LeftButton, Qt.NoModifier, points[0])
        for point in points[1:]:
            QTest.mouseMove(page.stage, point)
        QTest.mouseRelease(page.stage, Qt.LeftButton, Qt.NoModifier, points[-1])

    def test_01_solve_then_inspect(self):
        self.window.open(os.path.join(EXAMPLES, "example_1.png"))
        solve, lab = self.window.pages["solve"], self.window.pages["lab"]
        self.wait(lambda: solve.hits)
        self.assertEqual(sum(bool(h) for h in solve.hits.values()), 8)              # ROBOT is not on it
        solve.inspect.click()
        self.wait(lambda: self.window.current == "lab" and lab.save.isEnabled())
        for i in range(len(lab.steps)):
            lab.show_step(i)
            self.window.grab()
        self.assertEqual(len(lab.steps), 15)

    def test_02_play_a_sheet_to_the_end(self):
        page = self.window.new_game()
        page.random_sheet("en")
        self.wait(lambda: page.game is not None)
        page.sign.buttons[0].click()
        first = next(w for w in page.game.words if page.game.places[w])
        self.drag(page, page.game.places[first][0])
        self.assertIn(first, page.game.claims)
        self.window.go("home")                                                     # and back: the same game
        self.assertFalse(page.game.running)
        self.window.go("play")
        self.assertIn(first, page.game.claims)
        page.sign.buttons[0].click()
        for word in page.game.open_words():
            if page.game.places[word]:
                self.drag(page, page.game.places[word][0])
            else:
                page.claim_absent(word)
        self.assertTrue(page.game.won)
        self.wait(page.sign.isVisible)
        page.sign.away.click()                                                     # to look at the sheet
        self.assertFalse(page.sign.isVisible())
        page.give_up.click()
        self.assertTrue(page.sign.isVisible())
        page.sign.buttons[1].click()                                               # the same sheet again
        self.assertFalse(page.game.over or page.result or page.sign.away.isVisible())

    def test_03_every_page_in_both_languages_and_looks(self):
        """In the smallest window, in the usual one and on a large screen."""
        for language, look, size in (("en", "dark", (1200, 620)), ("ar", "light", (1200, 620)), ("en", "light", (1920, 1010)),
                                     ("ar", "dark", (1366, 697))):
            self.window.resize(*size)
            self.window.rebuild(language, look)
            for name in self.window.pages:
                self.window.go(name)
                self.app.processEvents()
                self.window.grab()
        self.window.rebuild("ar", "light")

    def test_04_a_file_that_cannot_be_opened(self):
        path = os.path.join(self.folder.name, "broken.mp4")
        with open(path, "wb") as f:
            f.write(b"no video")
        solve = self.window.pages["solve"]
        self.window.open(path)
        self.wait(lambda: solve.path == "")
        self.assertIsNone(solve.kind)

    def test_05_another_source_while_the_page_is_open(self):
        solve = self.window.pages["solve"]
        words = load_words(os.path.join(EXAMPLES, "words.txt"))
        for name in ("example_1.png", "example_2.jpg"):
            right = Solved(read_picture(os.path.join(EXAMPLES, name)), words).hits
            self.session.set_words(words)
            self.window.open(os.path.join(EXAMPLES, name), beside=False)
            self.wait(lambda: solve.shot and solve.shot.ticket == solve.ticket and solve.hits)
            self.assertEqual({w: h for w, h in solve.hits.items() if h}, {w: h for w, h in right.items() if h}, name)
            shot = solve.shot
            self.window.go("solve")                                                # a click on the same page
            self.assertIs(solve.shot, shot)

    def test_06_a_result_that_is_faster_than_the_message(self):
        """The window is busy while the engine opens and solves a picture: then it gets the result
        first, and only after it the message that a picture has been opened. There is no grid in this
        picture: so no line grows, and no second result comes."""
        solve, path = self.window.pages["solve"], os.path.join(self.folder.name, "grey.png")
        write_picture(path, np.full((480, 640, 3), 190, np.uint8))
        self.window.open(path)
        self.wait(lambda: solve.shot and solve.shot.state == "SEARCH")
        self.session.engine.set_room(800, 450)
        time.sleep(.3)
        self.window.open(path)
        time.sleep(1)
        self.wait(lambda: solve.shot and solve.shot.state == "SEARCH")

    def test_07_the_words_on_the_cover_lead_to_their_pages(self):
        for name in ("solve", "play", "lab", "make"):
            self.window.go("home")
            home = self.window.pages["home"]
            home.born -= 5                                                         # the sheet has landed
            home.tick()
            letter = home.sheet._middle(home.sheet.paths[name][-1])
            x, y = cv.perspectiveTransform(np.float32([[letter]]), home.sheet.H)[0, 0]
            QTest.mouseClick(home, Qt.LeftButton, Qt.NoModifier, home._sheet_area().topLeft() + QPoint(round(x), round(y)))
            self.assertEqual(self.window.current, name)

    def test_08_the_page_does_not_jump_after_the_change(self):
        """The picture of the new page under the highlighter is already the page that comes after it."""
        self.wait(lambda: self.session.shelf.isFinished() and not self.window.message.isVisible())
        for size in ((1200, 620), (1920, 1010), (1366, 697)):
            self.window.resize(*size)
            for name in ("solve", "lab", "settings", "play", "make"):
                self.window.pages["play"].nothing()
                self.window.pages["solve"].close_source()
                self.window.pages["lab"].empty()
                self.window.go("home")
                self.window.go(name)
                early = self.window.wipe.new.toImage()
                self.wait(lambda: not self.window.wipe.isVisible())
                late = self.window.desk.grab().toImage()
                self.assertEqual(early.size(), late.size())
                a, b = (np.frombuffer(i.constBits(), np.uint8).astype(int) for i in (early, late))
                self.assertLess(np.mean(np.abs(a - b) > 12), .001, (size, name))

    def test_09_the_name_on_the_cover_has_room(self):
        """Its two lines do not touch each other, nor the sheet when it has landed."""
        for language in ("en", "ar"):
            self.window.rebuild(language)
            for size in ((1200, 620), (1920, 1010), (1366, 697)):
                self.window.resize(*size)
                self.window.go("settings")
                self.window.go("home")
                home = self.window.pages["home"]
                home.born -= 60
                home.lean, home.mouse = [0.0, 0.0], (0.0, 0.0)
                home.tick()
                image = home.title.toImage()
                pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
                ink = pixels[..., 3] > 90
                rows = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=1), False].astype(int)))
                self.assertGreaterEqual(len(rows), 6, (language, size))            # two lines, and the sentence below
                self.assertGreater(rows[2] - rows[1], 4, (language, size))
                area, sheet_ = home._sheet_area(), np.zeros((home.height(), home.width()), np.uint8)
                cv.fillConvexPoly(sheet_, np.int32(home.sheet.corners + (area.x(), 0)), 1)
                x = round(home.width() - 40 * home.k - image.width()) if language == "ar" else round(40 * home.k)
                y, x = np.nonzero(ink[:rows[3]])[0], np.nonzero(ink[:rows[3]])[1] + x
                self.assertEqual(sheet_[y, x].max(), 0, (language, size))

    def test_10_another_look_keeps_what_is_open(self):
        solve = self.open_example("photo_en")
        found, desk = {w for w, h in solve.hits.items() if h}, theme.color("desk").name()
        for look in ("dark", "light"):
            self.wait(lambda: not self.window.wipe.isVisible())                    # the last change is over
            self.window.rebuild(look=look)
            self.assertEqual(self.window.wipe.old.toImage().pixelColor(2, 2).name(), desk)          # not yet in the new look
            page, desk = self.window.pages["solve"], theme.color("desk").name()
            self.assertIsNot(page, solve)
            self.assertEqual(page.words.count.value, len(found))                   # before the picture is there again
            self.wait(lambda: page.shot and page.shot.hits)
            self.assertEqual({w for w, h in page.shot.hits.items() if h}, found)
            solve = page

    def test_11_the_number_of_found_words_never_jumps(self):
        """From zero upwards after a new beginning, and unchanged after a visit to the game."""
        solve = self.open_example("sheet_ar")
        solve.restart()
        seen = self.counts(lambda: solve.words.count.value == 10)
        self.assertEqual((seen[0], seen), (0, sorted(seen)))
        play = self.window.new_game()
        play.random_sheet("en")                                                    # other words, another picture
        self.wait(lambda: play.game is not None)
        self.window.go("solve")
        self.assertEqual(solve.words.count.grown, 1)                               # the highlighter is there at once
        self.assertEqual(self.counts(lambda: solve.shot.ticket == solve.ticket and solve.shot.hits), [10])

    def test_12_no_empty_stage_between_two_pictures(self):
        solve = self.open_example("photo_en")
        ticket, example = solve.ticket, next(e for e in examples.available() if e.name == "sheet_ar")
        solve.open_example(example)
        self.assertGreater(solve.ticket, ticket)

        def arrived():
            self.assertIsNotNone(solve.stage.image)
            return solve.shot and solve.shot.ticket == solve.ticket and solve.hits
        self.wait(arrived)

    def test_13_the_lab_shows_the_name_that_the_user_knows(self):
        solve, lab = self.open_example("sheet_ar"), self.window.pages["lab"]
        solve.examine()
        self.wait(lambda: self.window.current == "lab" and lab.save.isEnabled())
        self.assertEqual(lab.name.text(), texts.tr("example.sheet_ar"))

    def test_14_a_button_cools_down_when_the_mouse_has_gone(self):
        """Also when Qt does not say so: after a menu, or when another page has come."""
        gear = self.window.header.gear
        mouse = mock.Mock(pos=lambda: gear.mapToGlobal(QPoint(5, 5)))
        with mock.patch("studio.widgets.QCursor", mouse):
            QApplication.sendEvent(gear, QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))
            self.wait(lambda: gear.warm > .9)
            mouse.pos = lambda: QPoint(-9000, -9000)
            self.wait(lambda: gear.warm == 0)

    def test_15_the_keys_belong_to_the_page(self):
        """A click gives no button the focus, so the space key stays free. A frame around a button is
        only drawn after the Tab key."""
        for button in self.window.findChildren(QAbstractButton):
            self.assertFalse(button.focusPolicy().value & Qt.ClickFocus.value & ~Qt.TabFocus.value, button.text())
        gear = self.window.header.gear
        for reason, framed in ((Qt.TabFocusReason, True), (Qt.ActiveWindowFocusReason, True), (Qt.MouseFocusReason, False),
                               (Qt.OtherFocusReason, False), (Qt.BacktabFocusReason, True)):
            QApplication.sendEvent(gear, QFocusEvent(QEvent.FocusIn, reason))
            self.assertEqual(gear.by_key, framed, reason)

    def test_16_a_message_covers_neither_the_sheet_nor_the_way(self):
        for language in ("en", "ar"):
            self.window.rebuild(language)
            for name in ("solve", "play", "lab", "make", "settings"):
                self.window.go(name)
                self.window.toast(texts.tr("msg.saved", path="snapshots/snapshot_20261228_101500_result.png"), "good")
                box, header = self.window.message.geometry(), self.window.header
                self.assertLessEqual(self.window.message.top + box.height(), header.height())
                self.assertFalse(box.intersects(header.nav.geometry()), (language, name))
                self.window.message.hide()

    def test_17_two_windows_do_not_share_the_sheet_of_the_game(self):
        """It is a file in a folder that only this run uses. The folder is removed at the end."""
        from studio.session import Session, Settings
        play = self.window.new_game()
        play.random_sheet("ar")
        other = Session(Settings(QSettings(os.path.join(self.folder.name, "other.ini"), QSettings.IniFormat)))
        self.assertTrue(os.path.isfile(play.path) and os.path.isdir(other.folder.name))
        self.assertNotEqual(os.path.dirname(play.path), other.folder.name)
        other.close()
        self.assertFalse(os.path.exists(other.folder.name))
        self.wait(lambda: play.game is not None)


class TestSounds(unittest.TestCase):
    def test_files(self):
        for name in sounds.NOTES:
            self.assertGreater(os.path.getsize(sounds._file(name)), 1000)


if __name__ == "__main__":
    unittest.main()
