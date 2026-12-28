"""T6.1 Homography from scratch: DLT with coordinate normalisation, and RANSAC (NumPy only).

A homography H is a 3x3 matrix that maps a plane to a plane:  (u, v, 1) ~ H (x, y, 1).
"~" means equal up to a scale, so H has 9 numbers but 8 degrees of freedom. One point pair
gives 2 equations, so 4 pairs are enough [L2/3 · cell 8].
"""
import numpy as np


def project_points(H, pts):
    """Map (n, 2) points: append 1, multiply by H, divide by the third coordinate.
    (cv.perspectiveTransform in the project.)"""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, np.float64).T
    with np.errstate(divide="ignore", invalid="ignore"):   # w = 0: a point at infinity
        return p[:, :2] / p[:, 2:]


def reprojection_error(H, src, dst):
    """Distance in pixels between H(src) and dst, for every pair."""
    return np.linalg.norm(project_points(H, src) - np.asarray(dst, np.float64).reshape(-1, 2), axis=1)


def normalizing_transform(pts):
    """Hartley normalisation: the similarity T that moves the centroid to (0, 0) and makes the
    mean distance to it sqrt(2). None when all the points are the same point."""
    center = pts.mean(axis=0)
    spread = np.linalg.norm(pts - center, axis=1).mean()
    if spread < 1e-12:
        return None
    s = np.sqrt(2) / spread
    return np.array([[s, 0, -s * center[0]], [0, s, -s * center[1]], [0, 0, 1]])


def dlt(src, dst, normalize=True):
    """Direct Linear Transform: H with dst ~ H src from n >= 4 pairs.
    Returns None when the points do not define a homography (e.g. they lie on one line).

    u = (h1 x + h2 y + h3) / (h7 x + h8 y + h9). Multiplying by the denominator gives an
    equation that is linear in h (the same for v), so all pairs together are  A h = 0.
    The best unit vector h is the right singular vector of A with the smallest singular value.
    """
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    n = len(src)
    if n < 4 or n != len(dst):
        raise ValueError("a homography needs at least 4 point pairs")
    T_src = normalizing_transform(src) if normalize else np.eye(3)
    T_dst = normalizing_transform(dst) if normalize else np.eye(3)
    if T_src is None or T_dst is None:
        return None
    x, y = project_points(T_src, src).T
    u, v = project_points(T_dst, dst).T
    one = np.ones(n)
    A = np.zeros((max(2 * n, 9), 9))           # 4 pairs give 8 rows; a zero row makes it 9 x 9
    A[0:2 * n:2, [0, 1, 2, 6, 7, 8]] = np.c_[-x, -y, -one, u * x, u * y, u]
    A[1:2 * n:2, [3, 4, 5, 6, 7, 8]] = np.c_[-x, -y, -one, v * x, v * y, v]
    _, sizes, Vt = np.linalg.svd(A, full_matrices=False)
    if sizes[7] < 1e-10 * sizes[0]:            # two free directions: more than one solution
        return None
    H = Vt[-1].reshape(3, 3)
    if normalize and abs(np.linalg.det(H)) < 1e-8:   # flattens the plane: 3 points on a line
        return None
    H = np.linalg.inv(T_dst) @ H @ T_src       # undo the normalisation
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H / np.linalg.norm(H)


def iterations_needed(inlier_ratio, confidence):
    """How many random samples of 4 give, with this confidence, at least one without outliers.
    P(one sample is clean) = w^4, so P(all N samples are bad) = (1 - w^4)^N = 1 - confidence."""
    clean = inlier_ratio ** 4
    if clean >= 1:
        return 1
    return int(np.ceil(np.log(1 - confidence) / np.log1p(-clean))) if clean > 1e-12 else 10 ** 9


TRIANGLES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])


def turning(p):
    """For (k, 4, 2) samples: twice the signed area of the 4 triangles of each sample. The sign
    says whether the triangle is walked clockwise or anticlockwise."""
    a, b, c = (p[:, TRIANGLES[:, i]] for i in range(3))
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def plausible_samples(src, dst, rng, batch=500, batches=100):
    """Random samples of 4 different pairs that could come from a real view of a plane.
    A camera in front of the paper keeps the turning direction of every triangle (a mirrored
    image flips all four). A sample with a wrong pair usually flips only some of them, so it is
    dropped here, before the expensive SVD. cv.findHomography does the same check."""
    for _ in range(batches):
        pick = rng.integers(len(src), size=(batch, 4))
        ordered = np.sort(pick, axis=1)
        pick = pick[(np.diff(ordered, axis=1) > 0).all(axis=1)]          # 4 different pairs
        same = turning(src[pick]) * turning(dst[pick])
        yield from pick[(same > 0).all(axis=1) | (same < 0).all(axis=1)]


def ransac(src, dst, threshold=3.0, confidence=0.995, max_iters=2000, seed=0):
    """Homography that tolerates wrong pairs. Returns (H, inlier mask), or (None, all False).

    1. pick 4 random pairs (plausible_samples) and fit H to them;  2. count the pairs with a
    reprojection error under `threshold` px;  3. keep the H with most inliers, and stop early when enough samples
    were tried for that inlier ratio;  4. fit H again to all the inliers (less noise).
    The defaults are those of cv.findHomography; the seed makes the result repeatable."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    n, rng = len(src), np.random.default_rng(seed)
    best_H, best = None, np.zeros(n, bool)
    if n < 4:
        return best_H, best
    needed = max_iters
    for tried, pick in enumerate(plausible_samples(src, dst, rng)):
        if tried >= needed:
            break
        H = dlt(src[pick], dst[pick])
        if H is None:                          # degenerate sample
            continue
        inliers = reprojection_error(H, src, dst) < threshold
        if inliers.sum() > best.sum():
            best_H, best = H, inliers
            needed = min(needed, iterations_needed(inliers.mean(), confidence))
    if best.sum() < 4:
        return None, np.zeros(n, bool)
    for _ in range(10):                        # refit until the inlier set stops changing
        H = dlt(src[best], dst[best])
        if H is None:
            break
        inliers = reprojection_error(H, src, dst) < threshold
        if inliers.sum() < best.sum():         # never accept a worse model
            break
        same, best_H, best = np.array_equal(inliers, best), H, inliers
        if same:
            break
    return best_H, best
