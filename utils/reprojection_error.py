'''import cv2
import numpy as np

def compute_reprojection_error(img1, img2):
    """
    Computes mean reprojection error in pixels
    """

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # SIFT keypoints
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # Match features
    matcher = cv2.BFMatcher()
    matches = matcher.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 4:
        raise ValueError("Not enough matches to compute reprojection error")

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    # Homography
    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    # Project points
    projected_pts = cv2.perspectiveTransform(src_pts, H)

    # Compute mean Euclidean error
    error = np.linalg.norm(projected_pts - dst_pts, axis=2)

    return float(error.mean())
    '''
import cv2
import numpy as np


def compute_reprojection_error(img1, img2):
    """
    Computes mean reprojection error in pixels using inlier matches only.
    """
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
        raise ValueError("Not enough matches to compute reprojection error")

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    # FIX 5: Tighter RANSAC threshold (was 5.0 → 3.0) + use inliers only
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)

    if H is None:
        raise ValueError("Homography could not be computed")

    # Use only inlier points for error computation
    inlier_mask = mask.ravel().astype(bool)
    src_inliers = src_pts[inlier_mask]
    dst_inliers = dst_pts[inlier_mask]

    projected_pts = cv2.perspectiveTransform(src_inliers.reshape(-1, 1, 2), H)
    error = np.linalg.norm(projected_pts.reshape(-1, 2) - dst_inliers.reshape(-1, 2), axis=1)

    return float(error.mean())
