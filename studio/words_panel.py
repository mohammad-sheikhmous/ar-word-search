"""The word list beside the stage: read, edited and saved here."""
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QStackedWidget, QWidget

from ar_wordsearch import arabic

from .session import one_language, shown_path
from .texts import tr
from .widgets import Button, Count, WordEditor, WordList, column, label, plain, row, scrolling


class WordsPanel(QWidget):
    """on_click(word): somebody clicked a word of the list."""

    def __init__(self, session, notify, on_click=None):
        super().__init__()
        self.session, self.notify = session, notify
        self.count = Count()
        self.list = WordList(on_click, tr("words.click"))
        self.none = label(tr("words.none"), "quiet", wrap=True)
        self.editor = WordEditor("solve")
        self.editor.setPlaceholderText(tr("words.hint"))
        reader = plain(column(self.none, scrolling(self.list), gap=0))
        answers = row(Button(tr("words.apply"), "check", "solve", on=self.apply),
                      Button(tr("words.cancel"), on=self.show_list), None)
        writer = plain(column(label(tr("words.hint"), "small", wrap=True), self.editor, answers, gap=8))
        self.pages = QStackedWidget()
        self.pages.addWidget(reader)
        self.pages.addWidget(writer)
        self.tools = [Button("", "folder", "plain", tr("words.open"), self.open_file, 34),
                      Button("", "pencil", "plain", tr("words.edit"), self.edit, 34),
                      Button("", "save", "plain", tr("words.save"), self.save, 34)]
        keys = row(*self.tools, gap=3)
        head = row(self.count, keys, gap=0)
        head.setAlignment(keys, Qt.AlignTop)
        self.setLayout(column(head, 8, self.pages, gap=0))
        session.words_changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        """The list itself changed: nothing is found yet."""
        self.pages.setCurrentIndex(0)
        path = self.session.words_path
        self.count.setToolTip(shown_path(path) if path else tr("words.own"))               # where the words come from
        self.none.setVisible(not self.session.words)
        self.show_words([], 0)

    def show_words(self, words, found, chosen=None):
        self.list.set_words(words, chosen)
        self.count.set_count(found, len(self.session.words))

    # ---------- files ----------
    def open_file(self):
        folder = os.path.dirname(self.session.words_path)
        path, _ = QFileDialog.getOpenFileName(self, tr("words.open"), folder, f"{tr('words.files')} (*.txt)")
        if path and not self.session.load_words(path):
            self.notify(tr("msg.words_failed"), "warn")

    def edit(self):
        self.editor.setPlainText("\n".join(self.session.words))
        self.pages.setCurrentIndex(1)
        self.editor.setFocus()

    def show_list(self):
        self.pages.setCurrentIndex(0)

    def apply(self):
        """The same cleaning as search.load_words."""
        lines = (arabic.clean(line.strip().upper().replace(" ", "")) for line in self.editor.toPlainText().splitlines())
        words = [w for w in dict.fromkeys(lines) if w]
        if words and not one_language(words):
            self.notify(tr("words.mixed"), "warn")
            return
        self.show_list()
        if words != self.session.words:
            self.session.set_words(words)

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, tr("words.save"), self.session.words_path or "words.txt",
                                              f"{tr('words.files')} (*.txt)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(self.session.words) + "\n")
        except OSError:
            self.notify(tr("msg.save_failed"), "warn")
            return
        self.session.load_words(path)
        self.notify(tr("msg.saved", path=shown_path(path)), "good")
