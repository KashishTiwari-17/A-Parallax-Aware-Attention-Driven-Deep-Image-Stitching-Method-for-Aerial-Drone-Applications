'''
import cv2
from utils.homography import align_images
from utils.metrics import compute_metrics
from utils.reprojection_error import compute_reprojection_error

# ──────────────────────────────────────────────
# Helper: print a formatted metrics table
# ──────────────────────────────────────────────
def print_metrics_table(results):
    print("\n" + "=" * 62)
    print(f"{'Pair':<12} {'SSIM':>10} {'PSNR (dB)':>12} {'Reproj Err (px)':>16}")
    print("=" * 62)
    for row in results:
        name, ssim_val, psnr_val, reproj_val = row
        print(f"{name:<12} {ssim_val:>10.4f} {psnr_val:>12.4f} {reproj_val:>16.4f}")
    print("=" * 62 + "\n")


# ──────────────────────────────────────────────
# Load images
# ──────────────────────────────────────────────
img1 = cv2.imread("data/test/img1.jpg")
img2 = cv2.imread("data/test/img2.jpg")
img3 = cv2.imread("data/test/img3.jpg")
img4 = cv2.imread("data/test/img4.jpg")
img5 = cv2.imread("data/test/img5.jpeg")
img6 = cv2.imread("data/test/img6.jpeg")

pairs = [
    ("Pair 1", img1, img2, "stitched_output.jpg"),
    ("Pair 2", img3, img4, "stitched_output1.jpg"),
    ("Pair 3", img5, img6, "stitched_output2.jpeg"),
]

results = []

for name, imgA, imgB, out_path in pairs:
    print(f"Processing {name}...")

    # --- Stitch ---
    stitched = align_images(imgA, imgB)
    cv2.imwrite(out_path, stitched)

    # --- SSIM & PSNR (compare stitched vs reference imgB) ---
    ssim_score, psnr_score = compute_metrics(imgB, stitched)

    # --- Reprojection Error ---
    reproj_err = compute_reprojection_error(imgA, imgB)

    results.append((name, ssim_score, psnr_score, reproj_err))

# ──────────────────────────────────────────────
# Print results table
# ──────────────────────────────────────────────
print_metrics_table(results)
print("✅ Done — outputs saved.")
'''
'''import cv2
import warnings
warnings.filterwarnings("ignore")

from utils.homography import align_images
from utils.metrics import compute_metrics
from utils.reprojection_error import compute_reprojection_error


def print_metrics_table(results):
    print("\n" + "=" * 62)
    print(f"{'Pair':<12} {'SSIM':>10} {'PSNR (dB)':>12} {'Reproj Err (px)':>16}")
    print("=" * 62)
    for name, ssim_val, psnr_val, reproj_val in results:
        psnr_str = "60.00 (perfect)" if psnr_val >= 60.0 else f"{psnr_val:>12.4f}"
        print(f"{name:<12} {ssim_val:>10.4f} {psnr_str:>12} {reproj_val:>16.4f}")
    print("=" * 62 + "\n")


img1 = cv2.imread("data/test/img1.jpg")
img2 = cv2.imread("data/test/img2.jpg")
img3 = cv2.imread("data/test/img3.jpg")
img4 = cv2.imread("data/test/img4.jpg")
img5 = cv2.imread("data/test/img5.jpeg")
img6 = cv2.imread("data/test/img6.jpeg")

pairs = [
    ("Pair 1", img1, img2, "stitched_output.jpg"),
    ("Pair 2", img3, img4, "stitched_output1.jpg"),
    ("Pair 3", img5, img6, "stitched_output2.jpeg"),
]

results = []

for name, imgA, imgB, out_path in pairs:
    print(f"Processing {name}...")
    stitched = align_images(imgA, imgB)
    cv2.imwrite(out_path, stitched)

    ssim_score, psnr_score = compute_metrics(imgB, stitched)
    reproj_err = compute_reprojection_error(imgA, imgB)
    results.append((name, ssim_score, psnr_score, reproj_err))

print_metrics_table(results)
print("✅ Done — outputs saved.")
'''
import cv2
import time
from utils.homography import align_images
from utils.metrics import compute_metrics
from utils.reprojection_error import compute_reprojection_error

def print_metrics_table(results):
    print("\n" + "=" * 75)
    print(f"{'Pair':<12} {'SSIM':>10} {'PSNR (dB)':>12} {'Reproj Err (px)':>16} {'Time (ms)':>12}")
    print("=" * 75)
    for row in results:
        name, ssim_val, psnr_val, reproj_val, time_ms = row
        print(f"{name:<12} {ssim_val:>10.4f} {psnr_val:>12.4f} {reproj_val:>16.4f} {time_ms:>12.1f}")
    print("=" * 75 + "\n")


img1 = cv2.imread("data/test/img1.jpg")
img2 = cv2.imread("data/test/img2.jpg")
img3 = cv2.imread("data/test/img3.jpg")
img4 = cv2.imread("data/test/img4.jpg")
img5 = cv2.imread("data/test/img5.jpg")
img6 = cv2.imread("data/test/img6.jpg")

pairs = [
    ("Pair 1", img1, img2, "stitched_output.jpg"),
    ("Pair 2", img3, img4, "stitched_output1.jpg"),
    ("Pair 3", img5, img6, "stitched_output2.jpg"),
]

results = []

for name, imgA, imgB, out_path in pairs:
    print(f"Processing {name}...")

    # ── Measure inference time ──────────────────
    start = time.time()
    stitched = align_images(imgA, imgB)
    elapsed = (time.time() - start) * 1000  # convert to ms
    # ───────────────────────────────────────────

    cv2.imwrite(out_path, stitched)

    ssim_score, psnr_score = compute_metrics(imgB, stitched)
    reproj_err = compute_reprojection_error(imgA, imgB)

    results.append((name, ssim_score, psnr_score, reproj_err, elapsed))

print_metrics_table(results)
print("✅ Done — outputs saved.")
