'''import cv2
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

def compute_metrics(reference_img, stitched_img):
    """
    Metrics computed on central overlapping region
    """

    h, w = reference_img.shape[:2]
    stitched_crop = stitched_img[0:h, 0:w]

    # Convert to grayscale
    ref_gray = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
    stitch_gray = cv2.cvtColor(stitched_crop, cv2.COLOR_BGR2GRAY)

    ssim_score = ssim(ref_gray, stitch_gray)
    psnr_score = psnr(ref_gray, stitch_gray)

    return ssim_score, psnr_score
    '''
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr


def compute_metrics(reference_img, stitched_img):
    """
    Metrics computed on the overlapping region.
    Finds the best-matching crop of stitched_img against reference_img.
    """
    h_ref, w_ref = reference_img.shape[:2]
    h_st,  w_st  = stitched_img.shape[:2]

    # FIX 3: Crop the stitched image to reference size safely
    # Use the bottom-right portion where img2 was placed (tx, ty offset)
    # Since we don't know tx/ty here, use template matching to find the crop
    ref_gray   = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
    stitch_gray = cv2.cvtColor(stitched_img, cv2.COLOR_BGR2GRAY)

    # If stitched is smaller than reference, pad it
    if h_st < h_ref or w_st < w_ref:
        pad_h = max(0, h_ref - h_st)
        pad_w = max(0, w_ref - w_st)
        stitch_gray = cv2.copyMakeBorder(stitch_gray, 0, pad_h, 0, pad_w,
                                          cv2.BORDER_CONSTANT, value=0)

    # Template match: find where reference sits inside stitched
    result = cv2.matchTemplate(stitch_gray, ref_gray, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(result)
    x0, y0 = max_loc
    crop = stitch_gray[y0:y0 + h_ref, x0:x0 + w_ref]

    # FIX 4: Pass data_range=255 so PSNR is computed on correct scale
    ssim_score = ssim(ref_gray, crop, data_range=255)
    psnr_score = psnr(ref_gray, crop, data_range=255)

    return ssim_score, psnr_score
    
'''import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import warnings


def compute_metrics(reference_img, stitched_img):
    """
    Metrics computed on the overlapping region.
    Uses template matching to find where reference sits in stitched output.
    """
    h_ref, w_ref = reference_img.shape[:2]
    h_st,  w_st  = stitched_img.shape[:2]

    ref_gray    = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
    stitch_gray = cv2.cvtColor(stitched_img,  cv2.COLOR_BGR2GRAY)

    # Pad if stitched is smaller than reference
    if h_st < h_ref or w_st < w_ref:
        pad_h = max(0, h_ref - h_st)
        pad_w = max(0, w_ref - w_st)
        stitch_gray = cv2.copyMakeBorder(stitch_gray, 0, pad_h, 0, pad_w,
                                         cv2.BORDER_CONSTANT, value=0)

    # Template match: find where reference sits inside stitched
    result = cv2.matchTemplate(stitch_gray, ref_gray, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(result)
    x0, y0 = max_loc
    crop = stitch_gray[y0:y0 + h_ref, x0:x0 + w_ref]

    ssim_score = ssim(ref_gray, crop, data_range=255)

    # Handle perfect match (zero MSE → inf PSNR) — cap at 60 dB
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        psnr_score = psnr(ref_gray, crop, data_range=255)

    if np.isinf(psnr_score):
        psnr_score = 60.0   # perfect reconstruction cap

    return ssim_score, psnr_score
    '''