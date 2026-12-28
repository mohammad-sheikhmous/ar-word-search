"""python -m studio [--source ...] [--words words.txt]"""
import argparse
import multiprocessing
import sys


def main():
    # Qt is imported here and not above: the reading process loads this file too, and needs no windows
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        sys.exit("The application needs PySide6:  python -m pip install -r requirements-studio.txt")
    from . import theme
    from .session import Session
    from .window import Window
    ap = argparse.ArgumentParser(prog="studio")
    ap.add_argument("--source", help="camera number, video file, picture or folder to open at once")
    ap.add_argument("--words", help="word list, one word per line")
    args = ap.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")                       # the same controls on every system
    theme.load_fonts()
    app.setFont(theme.font(14))
    session = Session()
    if args.words and not session.load_words(args.words):
        sys.exit(f"no words in {args.words}")
    window = Window(session)
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(1366, screen.width()), min(800, screen.height()))
    window.showMaximized() if screen.width() < 1500 else window.show()
    if args.source:
        window.open(args.source, beside=not args.words)
    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
