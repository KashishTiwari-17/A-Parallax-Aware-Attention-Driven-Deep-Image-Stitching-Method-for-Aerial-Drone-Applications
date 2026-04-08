def compute_overlap_mask(imgA, imgB):
    grayA = cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY)

    maskA = (grayA > 0).astype(np.float32)
    maskB = (grayB > 0).astype(np.float32)

    overlap = maskA * maskB
    overlap = cv2.GaussianBlur(overlap, (31, 31), 0)

    overlap_3 = cv2.merge([overlap, overlap, overlap])
    return overlap_3
