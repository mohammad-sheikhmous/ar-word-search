"""Read one picture: print the letters and the words, draw the lines as in the live application."""
import cv2 as cv
from .grid import CELL, warp
from .overlay import Canvas, project
from .search import describe, search_every, solve
from .tracker import fit_lattice

def straighten(grid):
    """(corners, bend, straight picture for reading) of a grid found by detect()."""
    quad, bend = fit_lattice(grid, grid.gray)
    return quad, bend, warp(grid.gray, quad, grid.rows, grid.cols, CELL, bend, cv.INTER_CUBIC)

def read_and_draw(frame, grid, words):
    """(picture with the lines, the letters the right way up as a list of strings)."""
    quad, bend, straight = straighten(grid)
    turn, cells, _ = solve(straight, words)
    hits = search_every(cells, words)            # every occurrence of every word
    matrix = ["".join(c[0][0] for c in row) for row in cells]
    print("\n".join(" ".join(line) for line in matrix))
    for word in words:
        print(f"{word:10s}", describe(hits[word]))
    canvas, out = Canvas(), frame.copy()
    canvas.update(grid.rows, grid.cols, turn, hits, words, bend)
    project(out, canvas, quad, grid.rows, grid.cols)
    return out, matrix
