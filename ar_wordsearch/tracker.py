"""T4: state machine, Lucas-Kanade tracking, voting over frames (all new code).

SEARCH -> LOCK (the same grid 3 times) -> READ (first letters) -> TRACK (lines are drawn)
-> LOST (paper gone) -> TRACK when it comes back, or SEARCH after LOST_FRAMES.

The answers of the last sheet are remembered. Whenever a sheet is read from the start, its
first letters are compared with that memory: the same sheet gets all its answers back at once,
another sheet starts from zero. So a shaken or bent sheet cannot lose its answers.
"""
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np
from .bent import centers, measure, mesh_bend, turn_bend
from .grid import CELL, detect, detect_bent, rect, transform, warp
from .preprocess import ink, letter_boxes
from .search import (SAME_SHEET, describe, read_upright, reader, right_way_up, rotate, same_letters,
                     search_sheet, unrotate)
from .sheet_reader import decide
from .video import Timer

SEARCH, LOCK, READ, TRACK, LOST = "SEARCH", "LOCK", "READ", "TRACK", "LOST"
LOCK_FRAMES = 3        # steady detections needed before trusting a grid
VOTES = 15             # readings per cell: the first ones at once, the others spread over
QUICK_VOTES = 5        # the next seconds, because frames that follow each other are alike and
VOTE_GAP = 10          # repeat the same mistakes. VOTE_GAP: frames between two late readings
CLOSER = 1.25          # cells that grew by this factor are read better: old votes lose weight
REDETECT_EVERY = 30    # frames between drift corrections
REDETECT_GAP = 6       # never two detections closer than this (keeps them under 20 %)
LOST_FRAMES = 45       # how long to remember a lost paper
MIN_POINTS = 12
MAX_ERROR = 4.0        # median reprojection error (px)
SHARP_RATIO = 0.55     # a frame with less than this share of the best sharpness is blurred
SHARP_MEMORY = 0.99    # the best sharpness fades by 1 % per frame: a sheet moved away is less sharp
SAME_CELL = 0.6        # correlation above which a cell still looks like the reference
SAME_MOVED = 0.7       # the same, when the letter may have moved a little inside its cell
SMALL = CELL // 2      # cell size used for that comparison
WIDTH = 640            # optical flow runs on this width
COVER_FRAMES = 2       # a cell's 'covered by a hand' flag flips only after 2 frames agree

def lattice_quad(grid):
    """Image corners of the letter lattice (not of the printed frame)."""
    return transform(rect(grid.rows, grid.cols), grid.H_inv)

def refine(gray, quad, rows, cols):
    """Fit the lattice to the letters themselves: the frame corners can be a few px off."""
    for _ in range(2):
        H = cv.getPerspectiveTransform(np.float32(quad), rect(rows, cols))  # [L2/3 · cell 12]
        has, box = letter_boxes(ink(warp(gray, quad, rows, cols)))
        if has.sum() < MIN_POINTS:
            break
        seen = (box[has][:, :2] + box[has][:, 2:] - 1) / 2       # middle of the first and last pixel
        # least squares over ALL letters (not RANSAC): on a bent sheet the letters do not
        # lie on one plane, and RANSAC fitted one part of the sheet and pushed the corners
        # 30-50 px off elsewhere (low-light photos 2, 3, 12-14)
        fit, _ = cv.findHomography(centers(rows, cols)[has], np.float32(seen))  # [L6 · cell 86], method 0
        if fit is None:
            break
        quad = transform(transform(rect(rows, cols), fit), np.linalg.inv(H))
    return np.float32(quad)

def fit_lattice(grid, gray):
    """(corners, bend) of a detected grid, fitted to its letters. bend is None for flat paper."""
    if grid.mesh is not None:                            # the surface already follows the letters
        return lattice_quad(grid), mesh_bend(grid.mesh, grid.H)
    quad = refine(gray, lattice_quad(grid), grid.rows, grid.cols)
    return quad, measure(warp(gray, quad, grid.rows, grid.cols))

def sharpness(img, rows, cols):
    """How sharp the letters of a warped grid are: the energy of the Laplacian, large at
    crisp edges. Divided by the brightness of the paper, so the light does not matter; and the
    75th percentile over the cells, so a hand on a part of the grid does not matter either."""
    edges = cv.Laplacian(cv.GaussianBlur(img, (3, 3), 0), cv.CV_32F)    # not in lectures
    edges /= max(float(np.percentile(img[::4, ::4], 75)), 1.0)
    energy = cv.resize(edges * edges, (cols, rows), interpolation=cv.INTER_AREA)   # mean of each cell
    return float(np.percentile(energy, 75))

def similarity(a, b, rows, cols):
    """Correlation of every cell of two warped grids, after removing the 'average letter'
    (without that, two different letters in the middle of a white cell look alike)."""
    m = SMALL // 8

    def stack(img):
        img = cv.GaussianBlur(img, (3, 3), 0).astype(np.float32)  # [L2/3 · cell 19-20]
        cells = img.reshape(rows, SMALL, cols, SMALL).swapaxes(1, 2)     # one picture per cell
        v = cells[:, :, m:-m, m:-m].reshape(rows * cols, -1)
        return v - v.mean(axis=1, keepdims=True)            # ignore brightness

    p, q = stack(a), stack(b)
    q = q * (np.linalg.norm(p) / max(np.linalg.norm(q), 1e-6))   # same overall contrast
    mean = p.mean(axis=0)
    p, q = p - mean, q - mean
    norms = np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1)
    return ((p * q).sum(axis=1) / np.maximum(norms, 1e-6)).reshape(rows, cols)

def moved_letters(a, b, cells, reach=3):
    """The marked cells whose letter is still there, but moved by up to `reach` px: on bent paper
    the letters shift a little between two detections. Template matching with the letter of
    picture a inside the cell of picture b. On the real bent sheets 99 % of the free cells
    score above .85, and 99 % of the cells under a (pasted) real hand below .48. Without this,
    10 % of the free cells of one sheet counted as hidden, and the lines had holes there."""
    b = cv.copyMakeBorder(b, reach, reach, reach, reach, cv.BORDER_REPLICATE)
    m, out = SMALL // 8, np.zeros_like(cells)
    for r, c in np.argwhere(cells):
        y, x, size = r * SMALL + m, c * SMALL + m, SMALL - 2 * m
        window = b[y:y + size + 2 * reach, x:x + size + 2 * reach]
        score = cv.matchTemplate(window, a[y:y + size, x:x + size], cv.TM_CCOEFF_NORMED)  # [L6 · cell 72]
        out[r, c] = score.max() > SAME_MOVED
    return out

def read_job(warped, visible, wanted, words, sheet, sure, force, known, free_path):
    """Worker: read one more picture of a sheet and decide its letters.
    sheet = (turn, votes, count): the rotation, the sum of the scores of all readings so far
    (rows x cols x letters) and the number of readings of every cell, both the right way up.
    visible, wanted: masks of the detected grid, the cells that nothing hides and those that need
    more readings. sure: the rotation is known; otherwise it is looked for again.
    Returns the new sheet and its letters (three candidates per cell), or None when no rotation
    shows a word or the `known` letters of the last sheet: then another frame is tried."""
    module, (turn, votes, count) = reader(words), sheet
    if sure:
        scores, pictures = module.read_sheet(rotate(warped, turn), np.rot90(wanted, -turn))
    else:
        old = turn
        turn, scores, pictures, cells, hits = read_upright(warped, words, known, free_path)
        exact = any(hit and hit[0][1] == 0 for hit in hits.values())
        if not (force or exact or same_letters(cells, known) >= SAME_SHEET):
            return None
        if turn != old:                     # first reading, or the first guess was wrong
            votes, count = 0, 0
    visible, wanted = np.rot90(visible, -turn), np.rot90(wanted, -turn)
    votes, count = votes + scores * wanted[..., None], count + wanted
    # The mean of the scores of ALL letters: a sum of only the three best of every frame counted
    # a letter that came fourth once as zero, and words got lost while the votes grew.
    pictures[~visible.ravel()] = 0          # a hand is not a letter: there only the votes count
    cells = decide(np.float32(votes / np.maximum(count, 1)[..., None]), pictures, module.ALPHABET)
    return (turn, votes, count), cells

class Tracker:
    def __init__(self, words, threaded=True, free_path=False):
        self.words = words
        self.free_path = free_path
        self.pool = ThreadPoolExecutor(max_workers=1) if threaded else None
        self.frames = self.detections = 0
        self.errors = []       # median LK reprojection error of every tracked frame
        self.corner_diffs = [] # tracked corners vs a fresh full detection (px), at each check
        self.ms = {}           # time of each stage in the last frame
        self.recalls = 0       # how often a remembered sheet got its answers back
        self.reset()

    def reset(self):
        """Forget everything, also the last sheet (key r)."""
        self.searches, self.best_sharp, self.error = 0, 0.0, 0.0
        self.matrix = self.printed = None
        self._search_again()
        self.known = None      # answers of the last sheet, see _remember

    def _search_again(self):
        """Look for a grid from the start, but remember the answers of the last sheet."""
        self._remember()
        self.state, self.quad, self.bend, self.rows, self.cols = SEARCH, None, None, 0, 0
        self.steady = self.misses = self.lost_for = self.since_detect = self.other = 0
        self.prev = self.img_pts = self.grid_pts = self.ref = None
        self.moved = 0.0
        self.bent = False      # was the last grid found by the search for bent paper?
        self.covered = None    # True where a hand or pen hides the cell (with hysteresis)
        self.flip = None       # frames in a row that disagree with 'covered'
        self._clear_answers()

    def _clear_answers(self):
        self.job, self.tries, self.turn = None, 0, None
        # sums of the scores (rows x cols x letters) and number of readings, the right way up
        self.votes, self.count = 0, np.zeros((self.rows, self.cols))
        self.vote_px = None    # size of a cell in the image when the voting began
        self.last_ask = 0      # frame of the last reading
        self.matrix = None     # voted letters, reading orientation
        self.cells = None      # voted top-3 per cell (reading orientation), for debug view
        self.hits = {}         # every occurrence of every word; found[] keeps only the best
        self.found = {}

    # ---------- memory ----------
    def _remember(self):
        """Keep the answers of this sheet. The votes are stored for the upright sheet, because
        the next lock can start at another corner."""
        if self.matrix is None:
            return
        self.known = dict(matrix=self.matrix, cells=self.cells, hits=self.hits, found=self.found,
                          vote_px=self.vote_px, votes=self.votes, count=self.count)

    def _recall(self):
        """The sheet that was just read is the remembered one: its answers are back."""
        for name, value in self.known.items():
            setattr(self, name, value)
        self.state = TRACK
        self.recalls += 1

    # ---------- per frame ----------
    def update(self, frame):
        self.t = Timer()                       # per-stage timing of this frame
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)  # [L1 · cell 4, 8]
        s = min(1.0, WIDTH / gray.shape[1])
        small = cv.resize(gray, None, fx=s, fy=s, interpolation=cv.INTER_AREA)  # [L1 · cell 18]
        self.frames += 1
        self.since_detect += 1
        self.t.lap("prepare")
        if self.state in (SEARCH, LOCK):
            self._lock(frame, gray, small, s)
            self.t.lap("detect")
        elif self.state == LOST:
            self._recover(frame, gray, small, s)
            self.t.lap("detect")
        else:
            self._follow(frame, gray, small, s)
        self.prev = small
        self.ms = self.t.ms
        return self.state

    def _detect(self, frame, gray):
        self.detections += 1
        self.since_detect = 0
        grid = detect_bent(gray) if self.bent else None    # a bent sheet: look for that first
        if grid is None:
            # with no sheet in view the slower search for bent paper would run on every frame:
            # there every 4th frame is enough
            slow = not self.bent and (self.state != SEARCH or self.frames % 4 == 0)
            grid = detect(frame, bent=slow)
        if grid is not None:
            self.bent = grid.mesh is not None
        return grid

    def _lock(self, frame, gray, small, s):
        """Wait until the same grid is seen, steady, several times."""
        grid = self._detect(frame, gray)
        if grid is None:
            self.misses += 1
            if self.misses > 2:
                self._search_again()
            return
        self.misses = 0
        quad, rows, cols = lattice_quad(grid), grid.rows, grid.cols
        steady = False
        if self.quad is not None:
            for k in range(4):                 # the corner order can jump when rotating
                q = np.roll(quad, -k, axis=0)
                dims = (cols, rows) if k % 2 else (rows, cols)
                move = np.linalg.norm(q - self.quad, axis=1).max()
                # half a cell: a sheet in the hand is never still, but cannot be mistaken for
                # the neighbouring cells either
                if dims == (self.rows, self.cols) and move < np.linalg.norm(q[1] - q[0]) / dims[1] / 2:
                    steady = True
                    break
        self.quad, self.rows, self.cols = quad, rows, cols
        self.steady = self.steady + 1 if steady else 1
        self.state = LOCK
        if self.steady >= LOCK_FRAMES:
            self._start_reading(gray, small, s, *fit_lattice(grid, gray))

    def _start_reading(self, gray, small, s, quad, bend):
        """A grid of self.rows x self.cols cells is locked: take its reference picture and read
        its letters from the start. _merge then tells whether it is the remembered sheet."""
        self._remember()
        self.quad, self.bend = quad, bend
        self.ref = warp(gray, quad, self.rows, self.cols, SMALL, bend)
        self.ref_sharp = sharpness(self.ref, self.rows, self.cols)
        self.best_sharp = max(self.best_sharp, self.ref_sharp)
        self.covered = np.zeros((self.rows, self.cols), bool)
        self.flip = np.zeros((self.rows, self.cols), int)
        self.other, self.moved = 0, 0.0
        self._clear_answers()
        self._seed(small, s, ~self.covered)
        self.state = READ

    def _limit(self, quad, rows, cols):
        """Allowed movement between frames for a 'steady' paper."""
        cell = np.linalg.norm(quad[1] - quad[0]) / cols
        return max(5.0, 0.2 * cell)

    def _seed(self, small, s, visible):
        """Pick corner points inside the visible cells; remember them in grid coords."""
        H = cv.getPerspectiveTransform(rect(self.rows, self.cols), np.float32(self.quad))  # [L2/3 · cell 12]
        mask = np.zeros(small.shape, np.uint8)
        outline = rect(self.rows, self.cols)
        cv.fillConvexPoly(mask, np.int32(transform(outline, H) * s), 255)  # not in lectures
        cv.dilate(mask, np.ones((7, 7), np.uint8), dst=mask)     # keep the frame corners; [L2/3 · cell 35-49]
        for r, c in zip(*np.nonzero(~visible)):                  # never on a hand
            cell = rect(1, 1) + np.float32([c * CELL, r * CELL])
            cv.fillConvexPoly(mask, np.int32(transform(cell, H) * s), 0)  # not in lectures
        pts = cv.goodFeaturesToTrack(small, 200, 0.01, 6, mask=mask)  # not in lectures
        if pts is None or len(pts) < MIN_POINTS:
            return
        self.img_pts = pts.reshape(-1, 2) / s
        self.grid_pts = transform(self.img_pts, np.linalg.inv(H))

    def _flow(self, small, s):
        """Lucas-Kanade forward-backward, then a RANSAC homography. True if it holds."""
        if self.img_pts is None or len(self.img_pts) < MIN_POINTS:
            return False
        p0 = np.float32(self.img_pts * s).reshape(-1, 1, 2)
        lk = dict(winSize=(21, 21), maxLevel=3)
        p1, ok1, _ = cv.calcOpticalFlowPyrLK(self.prev, small, p0, None, **lk)  # not in lectures
        back, ok2, _ = cv.calcOpticalFlowPyrLK(small, self.prev, p1, None, **lk)  # not in lectures
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & \
               (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < 1.0)
        if good.sum() < MIN_POINTS:
            return False
        img, grid = p1.reshape(-1, 2)[good] / s, self.grid_pts[good]
        H, inl = cv.findHomography(grid, img, cv.RANSAC, 3.0)  # [L6 · cell 86]
        if H is None or inl.sum() < MIN_POINTS:
            return False
        inl = inl.ravel() == 1
        error = float(np.median(np.linalg.norm(transform(grid[inl], H) - img[inl], axis=1)))
        quad = transform(rect(self.rows, self.cols), H)
        ratio = cv.contourArea(quad) / max(cv.contourArea(np.float32(self.quad)), 1)  # not in lectures
        if error > MAX_ERROR or not cv.isContourConvex(quad) or not 0.6 < ratio < 1.6:  # not in lectures
            return False
        self.moved = float(np.linalg.norm(quad - self.quad, axis=1).max())
        self.quad, self.img_pts, self.grid_pts = quad, img[inl], grid[inl]
        self.error = error
        self.errors.append(error)
        return True

    def _follow(self, frame, gray, small, s):
        ok = self._flow(small, s)
        self.t.lap("flow")
        if not ok:
            self.state, self.lost_for, self.job = LOST, 0, None
            return
        now = warp(gray, self.quad, self.rows, self.cols, SMALL, self.bend)
        blurred = self._blurred(now)
        if blurred:                            # a shaken frame: all cells look different, but
            same = visible = ~self.covered     # nothing hides them. Keep what was known.
        else:
            same = similarity(self.ref, now, self.rows, self.cols) > SAME_CELL
            visible = same | moved_letters(self.ref, now, ~same)
            self._update_cover(visible)
        self.t.lap("similarity")
        self._collect()
        # check with a full detection: regularly, when few points are left, or when most
        # cells no longer look like the paper we read (a hand, or another paper put in
        # its place: without this, the old answers stayed ~1 s on a new paper)
        trouble = len(self.img_pts) < 40 or same.mean() < 0.5 or self.other
        need = self.since_detect >= REDETECT_EVERY or \
            (trouble and self.since_detect >= REDETECT_GAP)
        if need and not blurred:
            self._correct(frame, gray, small, s, same)
            self.t.lap("detect")
        elif not blurred:
            self._ask(gray, visible)
            self.t.lap("read")

    def _blurred(self, now):
        """Is this frame shaken? Its sharpness is compared with the best of the last seconds."""
        sharp = sharpness(now, self.rows, self.cols)
        self.best_sharp = max(SHARP_MEMORY * self.best_sharp, sharp)
        if self.state == READ and sharp > self.ref_sharp:
            self.ref, self.ref_sharp = now, sharp         # locked on a shaken frame: better now
        return sharp < SHARP_RATIO * self.best_sharp

    def _update_cover(self, visible):
        """Hysteresis for the 'covered' flag of each cell: it changes only after COVER_FRAMES
        frames in a row disagree with it, so lines do not flicker at the edge of a hand."""
        disagree = visible == self.covered    # flagged covered but visible, or the reverse
        self.flip = np.where(disagree, self.flip + 1, 0)
        change = self.flip >= COVER_FRAMES
        self.covered[change] = ~self.covered[change]
        self.flip[change] = 0

    def _align(self, grid, gray):
        """Match a new detection to the locked grid: try the 4 corner orders, the one nearest to
        the tracked corners first, until most cells look the same.
        Returns (quad, bend, picture, which cells look the same); quad is None when the size
        is another one."""
        quad, bend = fit_lattice(grid, gray)
        best = None, None, None, np.zeros((self.rows, self.cols), bool)
        for k in sorted(range(4), key=lambda k: np.linalg.norm(np.roll(quad, -k, axis=0) - self.quad)):
            dims = (grid.cols, grid.rows) if k % 2 else (grid.rows, grid.cols)
            if dims != (self.rows, self.cols):
                continue
            q, b = np.roll(quad, -k, axis=0), turn_bend(bend, k, grid.cols)
            now = warp(gray, q, *dims, SMALL, b)
            same = similarity(self.ref, now, *dims) > SAME_CELL
            if best[0] is None or same.sum() > best[3].sum():
                best = q, b, now, same
            if same.mean() >= 0.5:
                break
        return best

    def _correct(self, frame, gray, small, s, before):
        """Full detection: remove drift, follow the bend and notice a replaced paper.
        before: the cells that look like the reference in the tracked view."""
        grid = self._detect(frame, gray)
        if grid is not None:
            quad, bend, now, same = self._align(grid, gray)
            if same.mean() >= 0.5:
                # T5 accuracy check: how far were the tracked corners from this fresh detection?
                self.corner_diffs.append(float(np.linalg.norm(quad - self.quad, axis=1).max()))
                self.other, self.quad = 0, quad
                if bend is None or self.bend is None or np.abs(bend - self.bend).max() > CELL / 8:
                    self.bend = bend           # nearly the same bend: the lines stay as drawn
                self._refresh(now, same | moved_letters(self.ref, now, ~same))
                self._seed(small, s, ~self.covered)
                return
            # When the tracked view still shows our letters, this was a partial detection (a
            # hand). Otherwise it is another paper, or ours bent or lit in another way. A larger
            # grid means that only a part of the sheet was in view when we locked on it.
            if before.mean() < 0.5 or grid.rows * grid.cols > self.rows * self.cols:
                self.other += 1
                if self.other >= 2:               # twice in a row: let its letters decide
                    if quad is None:
                        self._search_again()
                    else:
                        self._start_reading(gray, small, s, quad, bend)
                    return
        if len(self.img_pts) < 40:            # frame hidden: take new points from the pose
            self._seed(small, s, ~self.covered)

    def _refresh(self, now, same):
        """The light, the distance and the bend change slowly: renew the reference of the cells
        that nothing hides."""
        mask = cv.resize(np.uint8(same), self.ref.shape[::-1], interpolation=cv.INTER_NEAREST)
        self.ref = np.where(mask > 0, now, self.ref)

    def _recover(self, frame, gray, small, s):
        """The paper was lost: look for it, first of all for the same one."""
        self.lost_for += 1
        if self.lost_for > LOST_FRAMES:
            self._search_again()
            return
        if self.since_detect < 3:
            return
        grid = self._detect(frame, gray)
        if grid is None:
            return
        quad, bend, now, same = self._align(grid, gray)
        if quad is None:                       # another size: another paper
            self._search_again()
        elif same.mean() >= 0.5:               # same paper: keep the answers
            self.quad, self.bend, self.moved = quad, bend, 0.0
            self._seed(small, s, ~self.covered)
            self.state = TRACK if self.matrix else READ
        elif not self._blurred(now):           # its letters decide
            self._start_reading(gray, small, s, quad, bend)

    # ---------- reading ----------
    def _ask(self, gray, visible):
        """Send a sharp picture of a still paper to the reader."""
        if self.job is not None or self.moved > self._limit(self.quad, self.rows, self.cols):
            return
        size = self.cell_px()
        self.vote_px = self.vote_px or size
        if size > CLOSER * self.vote_px:       # the old votes count only a quarter from now on
            self.vote_px, self.count, self.votes = size, self.count / 4, self.votes / 4
        limit = VOTES if self.frames - self.last_ask >= VOTE_GAP else QUICK_VOTES
        wanted = visible & (np.rot90(self.count, self.turn or 0) < limit)
        if not wanted.any():
            return
        self.last_ask = self.frames
        warped = warp(gray, self.quad, self.rows, self.cols, CELL, self.bend, cv.INTER_CUBIC)
        # the rotation is decided again with every reading until the words prove it
        args = (warped, visible, wanted, self.words, (self.turn, self.votes, self.count),
                right_way_up(self.hits, self.free_path), self.tries >= 3,
                self.known and self.known["matrix"], self.free_path)
        if self.pool:
            self.job = self.pool.submit(read_job, *args)
        else:
            self._merge(read_job(*args))

    def _collect(self):
        """Take the letters when the reader has finished."""
        if self.job is not None and self.job.done():
            job, self.job = self.job, None
            self._merge(job.result())

    def _merge(self, result):
        """Take over what read_job returned."""
        if result is None:
            self.tries += 1        # no word in any rotation: retry, after 3 take the best guess
            return
        sheet, cells = result
        first, self.known, known = self.turn is None, None, self.known
        self.turn, self.votes, self.count = sheet
        if first and known and same_letters(cells, known["matrix"]) >= SAME_SHEET:
            self.known = known                 # the last sheet is back
            self._recall()
            return
        self.cells = cells
        if (self.count > 0).mean() < 0.9:      # too few cells read yet (a hand)
            return
        letters = ["".join(cell[0][0] for cell in row) for row in cells]
        if letters != self.matrix:             # search only when letters change
            self.matrix = letters
            self.hits = search_sheet(self.cells, self.words, self.free_path)
            self.found = {w: (h[0] if h else None) for w, h in self.hits.items()}
            self.searches += 1
            self.state = TRACK
            self._report()

    def _report(self):
        """Print the letters and the words, but only when the result of a word changes: a
        Windows console is slow, and every line stops the video for a moment."""
        result = [f"{word:10s} {describe(self.hits[word])}" for word in self.words]
        if result != self.printed:
            self.printed = result
            print("\n".join([" ".join(row) for row in self.matrix] + result))

    # ---------- output ----------
    def centers(self):
        """(rows, cols, 2): the middle of every letter in the flat grid, on bent paper too."""
        return centers(self.rows, self.cols, self.bend)

    def line_ends(self, word):
        """Image points of the first and last letter of a found word, or None."""
        hit = self.found.get(word)
        if not hit or self.state != TRACK:
            return None
        cells = [unrotate(r, c, self.turn, self.rows, self.cols) for r, c in (hit[0][0], hit[0][-1])]
        H = cv.getPerspectiveTransform(rect(self.rows, self.cols), np.float32(self.quad))  # [L2/3 · cell 12]
        return transform([self.centers()[cell] for cell in cells], H)

    def cell_px(self):
        """Smallest cell side in the image, for the minimum-size experiment."""
        side = np.linalg.norm(self.quad - np.roll(self.quad, -1, axis=0), axis=1)
        return float(min(side[[0, 2]].min() / self.cols, side[[1, 3]].min() / self.rows))

    def tilt_deg(self):
        """Rough tilt from foreshortening (ignores lens perspective)."""
        side = np.linalg.norm(self.quad - np.roll(self.quad, -1, axis=0), axis=1)
        w, h = side[[0, 2]].mean() / self.cols, side[[1, 3]].mean() / self.rows
        return float(np.degrees(np.arccos(min(w, h) / max(w, h))))

    def stats(self):
        def summary(values):
            if not values:
                return None
            return {"median": round(float(np.median(values)), 2),
                    "p95": round(float(np.percentile(values, 95)), 2), "n": len(values)}
        return {"frames": self.frames, "detections": self.detections,
                "detection_percent": round(100 * self.detections / max(self.frames, 1), 1),
                "answers_recalled": self.recalls,
                "lk_reprojection_px": summary(self.errors),
                "corner_vs_fresh_detection_px": summary(self.corner_diffs)}

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
