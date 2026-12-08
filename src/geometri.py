"""geometri.py: transformasi geometri, pencocokan titik kunci, RANSAC, dan penjajaran SIMUTEH (P10)."""
import math
import cv2
import numpy as np


def iterasi_ransac(w, s=4, p=0.99):
    """Menghitung jumlah iterasi minimal RANSAC: N = ceil(log(1 - p) / log(1 - w^s))."""
    if w <= 0 or w >= 1:
        return 1 if w >= 1 else float("inf")
    return int(math.ceil(math.log(1.0 - p) / math.log(1.0 - (w ** s))))


def rotasi_pusat(img, sudut, skala=1.0, inter=cv2.INTER_LINEAR):
    """Memutar citra terhadap pusatnya; gunakan INTER_NEAREST bila masukan adalah mask biner."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), sudut, skala)
    return cv2.warpAffine(img, M, (w, h), flags=inter), M


def luruskan_perspektif(img, src_pts, ukuran=(400, 300), inter=cv2.INTER_LINEAR):
    """Meluruskan bidang datar dari 4 titik sudut sumber ke persegi panjang tujuan."""
    w_dst, h_dst = ukuran
    src = np.float32(src_pts)
    dst = np.float32([[0, 0], [w_dst, 0], [w_dst, h_dst], [0, h_dst]])
    H = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, H, (w_dst, h_dst), flags=inter)
    return out, H


def galat_reproyeksi(p1, p2, H, mask_inlier=None):
    """Rerata jarak Euclid (piksel) antara H*p1 dan p2 pada pasangan inlier."""
    if H is None or len(p1) == 0:
        return float("nan")
    pts1 = np.float32(p1).reshape(-1, 1, 2)
    pts2 = np.float32(p2).reshape(-1, 2)
    proj = cv2.perspectiveTransform(pts1, H).reshape(-1, 2)
    err = np.linalg.norm(proj - pts2, axis=1)
    if mask_inlier is not None:
        m = mask_inlier.ravel().astype(bool)
        if m.any():
            return float(err[m].mean())
    return float(err.mean())


def cocokkan_dan_jajarkan(
    img1,
    img2,
    metode="ORB",
    nfeatures=2000,
    rasio_lowe=0.75,
    ambang_ransac=5.0,
    min_inlier=30,
    min_rasio_inlier=0.50,
):
    """Enam langkah penjajaran citra 1 ke bidang citra 2:
    1) Titik kunci -> 2) BFMatcher knnMatch k=2 -> 3) Uji rasio Lowe
    -> 4) RANSAC -> 5) Hitung H -> 6) warpPerspective + evaluasi mutu."""
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if img1.ndim == 3 else img1
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if img2.ndim == 3 else img2

    if metode.upper() == "ORB":
        det = cv2.ORB_create(nfeatures=nfeatures)
        norm = cv2.NORM_HAMMING
    elif metode.upper() == "SIFT":
        det = cv2.SIFT_create(nfeatures=nfeatures)
        norm = cv2.NORM_L2
    else:
        raise ValueError(f"Metode tidak dikenal: {metode}")

    kp1, d1 = det.detectAndCompute(g1, None)
    kp2, d2 = det.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(kp1) < 4 or len(kp2) < 4:
        return {"valid": False, "alasan": "Titik kunci kurang dari 4"}

    bf = cv2.BFMatcher(norm)
    knn = bf.knnMatch(d1, d2, k=2)
    pasang_mentah = [p[0] for p in knn if len(p) >= 1]
    baik = [m for p in knn if len(p) == 2 for m, n in [p] if m.distance < rasio_lowe * n.distance]

    if len(baik) < 4:
        return {
            "valid": False,
            "alasan": f"Pasangan lolos uji rasio hanya {len(baik)} (< 4)",
            "n_mentah": len(pasang_mentah),
            "n_baik": len(baik),
            "n_inlier": 0,
        }

    p1 = np.float32([kp1[m.queryIdx].pt for m in baik])
    p2 = np.float32([kp2[m.trainIdx].pt for m in baik])
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, ambang_ransac)

    if H is None or mask is None:
        return {"valid": False, "alasan": "Homografi gagal diestimasi"}

    n_inlier = int(mask.sum())
    rasio_inlier = float(n_inlier / max(len(baik), 1))
    galat_rep = galat_reproyeksi(p1, p2, H, mask)

    h2, w2 = g2.shape
    jajar = cv2.warpPerspective(img1, H, (w2, h2), flags=cv2.INTER_LINEAR)
    jajar_g = cv2.cvtColor(jajar, cv2.COLOR_BGR2GRAY) if jajar.ndim == 3 else jajar
    beda_sebelum = cv2.absdiff(cv2.resize(g1, (w2, h2)), g2)
    beda_sesudah = cv2.absdiff(jajar_g, g2)

    # Hanya ukur selisih di area tumpang tindih (piksel valid hasil warp > 0)
    mask_valid = cv2.warpPerspective(np.ones(g1.shape, np.uint8) * 255, H, (w2, h2), flags=cv2.INTER_NEAREST) > 0
    rerata_beda_sebelum = float(beda_sebelum[mask_valid].mean()) if mask_valid.any() else float(beda_sebelum.mean())
    rerata_beda_sesudah = float(beda_sesudah[mask_valid].mean()) if mask_valid.any() else float(beda_sesudah.mean())

    lolos = (n_inlier >= min_inlier) and (rasio_inlier >= min_rasio_inlier)
    return {
        "valid": lolos,
        "metode": metode.upper(),
        "kp1": kp1,
        "kp2": kp2,
        "pasang_mentah": pasang_mentah,
        "baik": baik,
        "mask": mask,
        "H": H,
        "jajar": jajar,
        "beda_sebelum": beda_sebelum,
        "beda_sesudah": beda_sesudah,
        "n_kp1": len(kp1),
        "n_kp2": len(kp2),
        "n_mentah": len(pasang_mentah),
        "n_baik": len(baik),
        "n_inlier": n_inlier,
        "rasio_inlier": round(rasio_inlier, 4),
        "galat_reproyeksi": round(galat_rep, 3),
        "rerata_beda_sebelum": round(rerata_beda_sebelum, 2),
        "rerata_beda_sesudah": round(rerata_beda_sesudah, 2),
    }


def normalisasi_orientasi_daun(img_bgr, mask_daun):
    """Memutar daun (INTER_LINEAR) dan mask (INTER_NEAREST) agar sumbu panjang daun mendatar."""
    cnts, _ = cv2.findContours((mask_daun > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img_bgr.copy(), mask_daun.copy(), 0.0
    c = max(cnts, key=cv2.contourArea)
    (cx, cy), (w_r, h_r), sudut = cv2.minAreaRect(c)
    # Pastikan sumbu panjang mendatar
    if w_r < h_r:
        sudut = sudut + 90.0
    h, w = img_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((cx, cy), sudut, 1.0)
    img_rot = cv2.warpAffine(img_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask_rot = cv2.warpAffine((mask_daun > 0).astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST)
    return img_rot, mask_rot, float(sudut)
