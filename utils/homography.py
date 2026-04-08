'''import cv2
import numpy as np

def align_images(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    matcher = cv2.BFMatcher()
    matches = matcher.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.6 * n.distance:
            good.append(m)

    if len(good) < 4:
        raise ValueError("Not enough matches")

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners1 = np.float32([[0,0],[w1,0],[w1,h1],[0,h1]]).reshape(-1,1,2)
    warped_corners1 = cv2.perspectiveTransform(corners1, H)

    corners2 = np.float32([[0,0],[w2,0],[w2,h2],[0,h2]]).reshape(-1,1,2)

    all_corners = np.concatenate((warped_corners1, corners2), axis=0)

    xmin, ymin = np.int32(all_corners.min(axis=0).ravel())
    xmax, ymax = np.int32(all_corners.max(axis=0).ravel())

    tx, ty = -xmin, -ymin
    T = np.array([[1,0,tx],[0,1,ty],[0,0,1]])

    panorama = cv2.warpPerspective(
        img1, T @ H, (xmax - xmin, ymax - ymin)
    )

    panorama[ty:ty+h2, tx:tx+w2] = img2

    # Crop black area
    gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    x, y, w, h = cv2.boundingRect(coords)

    return panorama[y:y+h, x:x+w]
    '''
import cv2
import numpy as np

def align_images(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    matcher = cv2.BFMatcher()
    matches = matcher.knnMatch(des1, des2, k=2)

    # FIX 1: Use standard Lowe ratio 0.75 (was 0.6 — too strict, fewer good matches)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 4:
        raise ValueError("Not enough matches")

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)

    if H is None:
        raise ValueError("Homography could not be computed")

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners1 = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
    warped_corners1 = cv2.perspectiveTransform(corners1, H)
    corners2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)

    all_corners = np.concatenate((warped_corners1, corners2), axis=0)
    xmin, ymin = np.int32(all_corners.min(axis=0).ravel())
    xmax, ymax = np.int32(all_corners.max(axis=0).ravel())

    tx, ty = -xmin, -ymin
    T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)

    canvas_w = xmax - xmin
    canvas_h = ymax - ymin

    # Warp img1 onto canvas
    warped1 = cv2.warpPerspective(img1, T @ H, (canvas_w, canvas_h))

    # Place img2 onto canvas
    canvas = warped1.copy()
    canvas[ty:ty + h2, tx:tx + w2] = img2

    # FIX 2: Alpha-blend the overlap region instead of hard overwrite
    # Build masks for warped img1 and img2
    mask1 = cv2.warpPerspective(
        np.ones((h1, w1), dtype=np.float32), T @ H, (canvas_w, canvas_h)
    )
    mask2 = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    mask2[ty:ty + h2, tx:tx + w2] = 1.0

    overlap = (mask1 > 0) & (mask2 > 0)

    # Blend overlap with equal weight
    blended = canvas.copy()
    if overlap.any():
        overlap3 = np.stack([overlap] * 3, axis=2)
        blended = np.where(
            overlap3,
            (warped1.astype(np.float32) * 0.5 +
             canvas.astype(np.float32) * 0.5).astype(np.uint8),
            canvas
        )

    # Crop black borders
    gray = cv2.cvtColor(blended, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return blended
    x, y, w, h = cv2.boundingRect(coords)

    return blended[y:y + h, x:x + w]
    
'''import cv2
import numpy as np


# ─────────────────────────────────────────────
# PARALLAX FIX 1: Optical flow refinement
# Corrects warped1 in the overlap zone BEFORE
# img2 is placed. img2 is never touched.
# ─────────────────────────────────────────────
def refine_with_optical_flow(warped1, img2, tx, ty):
    h2, w2 = img2.shape[:2]
    canvas_h, canvas_w = warped1.shape[:2]

    y1, y2 = ty, min(ty + h2, canvas_h)
    x1, x2 = tx, min(tx + w2, canvas_w)

    region1 = warped1[y1:y2, x1:x2]
    region2 = img2[0:y2-y1, 0:x2-x1]

    if region1.shape[0] < 16 or region1.shape[1] < 16:
        return warped1

    gray1 = cv2.cvtColor(region1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(region2, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        gray1, gray2, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    flow *= 0.4

    h_r, w_r = region1.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w_r), np.arange(h_r))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)

    refined = cv2.remap(region1, map_x, map_y,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    result = warped1.copy()
    result[y1:y2, x1:x2] = refined
    return result


# ─────────────────────────────────────────────
# PARALLAX FIX 2: One-sided seam fade
#
# Layout on canvas:
#   [0 ......... tx-1 | tx ........... tx+w2]
#   [  warped1 only   |  img2 region        ]
#
# The seam is at x = tx (left edge of img2).
# We fade warped1 to zero in the strip just
# LEFT of tx — [tx-fade_w .. tx].
# img2 is placed at tx onwards, pixel-perfect.
# The fade zone and img2 zone NEVER overlap.
# ─────────────────────────────────────────────
def one_sided_seam_fade(canvas, warped1, img2, tx, ty):
    h2, w2 = img2.shape[:2]
    canvas_h, canvas_w = canvas.shape[:2]

    fade_w = min(tx, 60)  # fade strip width, capped at tx so we don't go negative
    if fade_w < 4:
        return canvas

    # Vertical extent: same rows as where img2 sits
    y1 = ty
    y2 = min(ty + h2, canvas_h)

    # Horizontal fade strip: just LEFT of img2's left edge
    x_fade_start = tx - fade_w
    x_fade_end   = tx          # img2 starts here — we stop before touching it

    # Build fade alpha: 1.0 at x_fade_start → 0.0 at x_fade_end
    alpha_1d = np.linspace(1.0, 0.0, fade_w, dtype=np.float32)
    rh = y2 - y1
    alpha = np.tile(alpha_1d, (rh, 1))[..., np.newaxis]  # (rh, fade_w, 1)

    # Apply fade to warped1 strip
    strip = warped1[y1:y2, x_fade_start:x_fade_end].astype(np.float32)
    faded = (strip * alpha).clip(0, 255).astype(np.uint8)

    result = canvas.copy()
    result[y1:y2, x_fade_start:x_fade_end] = faded
    # img2 is already in canvas from the caller — untouched

    return result


# ─────────────────────────────────────────────
# MAIN: align_images
# ─────────────────────────────────────────────
def align_images(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    matcher = cv2.BFMatcher()
    matches = matcher.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 4:
        raise ValueError("Not enough matches")

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
    if H is None:
        raise ValueError("Homography could not be computed")

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners1 = np.float32([[0,0],[w1,0],[w1,h1],[0,h1]]).reshape(-1,1,2)
    warped_corners = cv2.perspectiveTransform(corners1, H)
    corners2 = np.float32([[0,0],[w2,0],[w2,h2],[0,h2]]).reshape(-1,1,2)

    all_corners = np.concatenate((warped_corners, corners2), axis=0)
    xmin, ymin = np.int32(all_corners.min(axis=0).ravel())
    xmax, ymax = np.int32(all_corners.max(axis=0).ravel())

    tx, ty = -xmin, -ymin
    T = np.array([[1,0,tx],[0,1,ty],[0,0,1]], dtype=np.float64)
    canvas_w, canvas_h = xmax - xmin, ymax - ymin

    # Step 1: Global perspective warp
    warped1 = cv2.warpPerspective(img1, T @ H, (canvas_w, canvas_h))

    # Step 2: PARALLAX FIX 1 — optical flow corrects warped1 in overlap
    warped1 = refine_with_optical_flow(warped1, img2, tx, ty)

    # Step 3: Place img2 on canvas — pixel-perfect, never modified after this
    canvas = warped1.copy()
    canvas[ty:ty + h2, tx:tx + w2] = img2

    # Step 4: PARALLAX FIX 2 — fade warped1 in strip LEFT of img2's edge
    #         img2 region is completely untouched
    canvas = one_sided_seam_fade(canvas, warped1, img2, tx, ty)

    # Step 5: Crop black borders
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return canvas
    x, y, w, h = cv2.boundingRect(coords)

    return canvas[y:y+h, x:x+w]
    '''