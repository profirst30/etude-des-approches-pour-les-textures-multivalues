"""
    File    : couleur.py
    Date    : 13/12/2025
    Description : Approches couleur pour l'analyse de texture GLCM
                  CMA, CCMA, Indexée, Vectorielle basée distance
"""
##############################################################################
###             Zone 1 : Import Libraries
##############################################################################
import numpy as np

##############################################################################
###             Zone 2 : Constantes
##############################################################################
ANGLE_OFFSETS = {
    0:   (0, 1),    # horizontal droite
    45:  (-1, 1),   # diagonal haut-droite
    90:  (-1, 0),   # vertical haut
    135: (-1, -1)   # diagonal haut-gauche
}

##############################################################################
###             Zone 3 : Fonctions utilitaires
##############################################################################

def quantize_channel(channel, K):
    """
    Quantifie un canal en K niveaux (0 à K-1).
    
    Parameters
    ----------
    channel : np.ndarray
        Canal 2D (H, W), valeurs 0-255.
    K : int
        Nombre de niveaux de quantification.
    
    Returns
    -------
    np.ndarray
        Canal quantifié (valeurs 0 à K-1).
    """
    normalized = channel / 256.0
    quantized = np.floor(normalized * K).astype(np.int32)
    return np.clip(quantized, 0, K - 1)


def compute_glcm_single(image_q, d, theta, K):
    """
    Calcule une GLCM normalisée pour une image quantifiée.
    
    Parameters
    ----------
    image_q : np.ndarray
        Image quantifiée (H, W), valeurs 0 à K-1.
    d : int
        Distance entre pixels.
    theta : int
        Angle en degrés (0, 45, 90, 135).
    K : int
        Nombre de niveaux.
    
    Returns
    -------
    np.ndarray
        GLCM normalisée (K, K).
    """
    dx_base, dy_base = ANGLE_OFFSETS[theta]
    dx, dy = dx_base * d, dy_base * d
    
    rows, cols = image_q.shape
    glcm = np.zeros((K, K), dtype=np.float64)
    
    row_start = max(0, -dx)
    row_end = min(rows, rows - dx)
    col_start = max(0, -dy)
    col_end = min(cols, cols - dy)
    
    for i in range(row_start, row_end):
        for j in range(col_start, col_end):
            val1 = image_q[i, j]
            val2 = image_q[i + dx, j + dy]
            glcm[val1, val2] += 1
    
    glcm = glcm + glcm.T
    total = np.sum(glcm)
    if total > 0:
        glcm = glcm / total
    
    return glcm


def compute_glcm_cross_channel(channel1_q, channel2_q, d, theta, K):
    """
    Calcule une GLCM cross-channel entre deux canaux.
    P(i,j) = proba que pixel ait valeur i sur channel1 
             et son voisin ait valeur j sur channel2.
    
    Parameters
    ----------
    channel1_q : np.ndarray
        Premier canal quantifié (H, W).
    channel2_q : np.ndarray
        Second canal quantifié (H, W).
    d : int
        Distance entre pixels.
    theta : int
        Angle en degrés.
    K : int
        Nombre de niveaux.
    
    Returns
    -------
    np.ndarray
        GLCM cross-channel normalisée (K, K).
    """
    dx_base, dy_base = ANGLE_OFFSETS[theta]
    dx, dy = dx_base * d, dy_base * d
    
    rows, cols = channel1_q.shape
    glcm = np.zeros((K, K), dtype=np.float64)
    
    row_start = max(0, -dx)
    row_end = min(rows, rows - dx)
    col_start = max(0, -dy)
    col_end = min(cols, cols - dy)
    
    for i in range(row_start, row_end):
        for j in range(col_start, col_end):
            val1 = channel1_q[i, j]
            val2 = channel2_q[i + dx, j + dy]
            glcm[val1, val2] += 1
    
    glcm = glcm + glcm.T
    total = np.sum(glcm)
    if total > 0:
        glcm = glcm / total
    
    return glcm


##############################################################################
###             Zone 4 : Approche CMA (Combined Marginal Approach)
##############################################################################

def compute_cma(image_rgb, d, theta, K):
    """
    Approche CMA : calcule 3 GLCM (une par canal R, G, B).
    
    Principe : Calcul d'un attribut texture par canal séparément.
    Limite : Ne prend pas en compte les corrélations inter-canaux.
    
    Parameters
    ----------
    image_rgb : np.ndarray
        Image RGB (H, W, 3).
    d : int
        Distance GLCM.
    theta : int
        Angle GLCM.
    K : int
        Niveaux de quantification.
    
    Returns
    -------
    dict
        {'R': glcm_R, 'G': glcm_G, 'B': glcm_B}
    """
    glcm_cma = {}
    channels = ['R', 'G', 'B']
    
    for idx, ch_name in enumerate(channels):
        channel = image_rgb[:, :, idx]
        channel_q = quantize_channel(channel, K)
        glcm_cma[ch_name] = compute_glcm_single(channel_q, d, theta, K)
    
    return glcm_cma


def distance_cma(glcm_A, glcm_B, dist_func):
    """
    Distance CMA entre deux images.
    
    Équation : d_CMA(A,B) = d(G_R^A, G_R^B) + d(G_G^A, G_G^B) + d(G_B^A, G_B^B)
    
    Parameters
    ----------
    glcm_A : dict
        GLCM CMA de l'image A {'R', 'G', 'B'}.
    glcm_B : dict
        GLCM CMA de l'image B {'R', 'G', 'B'}.
    dist_func : function
        Fonction de distance.
    
    Returns
    -------
    float
        Distance CMA totale.
    """
    total = 0.0
    for ch in ['R', 'G', 'B']:
        total += dist_func(glcm_A[ch], glcm_B[ch])
    return total


##############################################################################
###             Zone 5 : Approche CCMA (Cross-Channel Marginal Approach)
##############################################################################

def compute_ccma(image_rgb, d, theta, K):
    """
    Approche CCMA : calcule 6 GLCM cross-channel.
    Paires : R-R, R-G, R-B, G-G, G-B, B-B
    
    Principe : Capture les intercorrélations entre canaux.
    Avantage : Meilleure prise en compte de la complexité spatio-chromatique.
    
    Parameters
    ----------
    image_rgb : np.ndarray
        Image RGB (H, W, 3).
    d : int
        Distance GLCM.
    theta : int
        Angle GLCM.
    K : int
        Niveaux de quantification.
    
    Returns
    -------
    dict
        {'R-R': glcm, 'R-G': glcm, 'R-B': glcm, 'G-G': glcm, 'G-B': glcm, 'B-B': glcm}
    """
    # Quantifie les 3 canaux
    R_q = quantize_channel(image_rgb[:, :, 0], K)
    G_q = quantize_channel(image_rgb[:, :, 1], K)
    B_q = quantize_channel(image_rgb[:, :, 2], K)
    
    channels_q = {'R': R_q, 'G': G_q, 'B': B_q}
    pairs = [('R', 'R'), ('R', 'G'), ('R', 'B'), ('G', 'G'), ('G', 'B'), ('B', 'B')]
    
    glcm_ccma = {}
    for ch1, ch2 in pairs:
        key = f"{ch1}-{ch2}"
        glcm_ccma[key] = compute_glcm_cross_channel(
            channels_q[ch1], channels_q[ch2], d, theta, K
        )
    
    return glcm_ccma


def distance_ccma(glcm_A, glcm_B, dist_func):
    """
    Distance CCMA entre deux images.
    
    Équation : d_CCMA(A,B) = Σ d(G_ij^A, G_ij^B) pour (i,j) ∈ {RR, RG, RB, GG, GB, BB}
    
    Parameters
    ----------
    glcm_A : dict
        GLCM CCMA de l'image A (6 matrices).
    glcm_B : dict
        GLCM CCMA de l'image B (6 matrices).
    dist_func : function
        Fonction de distance.
    
    Returns
    -------
    float
        Distance CCMA totale.
    """
    total = 0.0
    for key in glcm_A.keys():
        total += dist_func(glcm_A[key], glcm_B[key])
    return total


##############################################################################
###             Zone 6 : Approche Indexée
##############################################################################

def compute_indexed_image(image_rgb, K):
    """
    Calcule l'image indexée : Ni = Ri * K² + Gi * K + Bi
    
    Principe : Compresse la couleur en une représentation unique
               qui préserve l'identité du triplet RGB.
    
    Parameters
    ----------
    image_rgb : np.ndarray
        Image RGB (H, W, 3).
    K : int
        Niveaux de quantification par canal.
    
    Returns
    -------
    np.ndarray
        Image indexée (H, W), valeurs 0 à K³-1.
    """
    R_q = quantize_channel(image_rgb[:, :, 0], K)
    G_q = quantize_channel(image_rgb[:, :, 1], K)
    B_q = quantize_channel(image_rgb[:, :, 2], K)
    
    indexed = R_q * (K * K) + G_q * K + B_q
    return indexed.astype(np.int32)


def compute_indexed_glcm(image_rgb, d, theta, K):
    """
    Approche indexée : calcule une GLCM sur l'image indexée.
    
    Parameters
    ----------
    image_rgb : np.ndarray
        Image RGB (H, W, 3).
    d : int
        Distance GLCM.
    theta : int
        Angle GLCM.
    K : int
        Niveaux de quantification par canal.
    
    Returns
    -------
    np.ndarray
        GLCM de l'image indexée (K³ x K³).
    """
    indexed = compute_indexed_image(image_rgb, K)
    K_total = K ** 3
    
    dx_base, dy_base = ANGLE_OFFSETS[theta]
    dx, dy = dx_base * d, dy_base * d
    
    rows, cols = indexed.shape
    glcm = np.zeros((K_total, K_total), dtype=np.float64)
    
    row_start = max(0, -dx)
    row_end = min(rows, rows - dx)
    col_start = max(0, -dy)
    col_end = min(cols, cols - dy)
    
    for i in range(row_start, row_end):
        for j in range(col_start, col_end):
            val1 = indexed[i, j]
            val2 = indexed[i + dx, j + dy]
            glcm[val1, val2] += 1
    
    glcm = glcm + glcm.T
    total = np.sum(glcm)
    if total > 0:
        glcm = glcm / total
    
    return glcm


def distance_indexed(glcm_A, glcm_B, dist_func):
    """
    Distance entre deux GLCM indexées.
    
    Parameters
    ----------
    glcm_A : np.ndarray
        GLCM indexée de l'image A.
    glcm_B : np.ndarray
        GLCM indexée de l'image B.
    dist_func : function
        Fonction de distance.
    
    Returns
    -------
    float
        Distance.
    """
    return dist_func(glcm_A, glcm_B)


##############################################################################
###             Zone 7 : Approche Vectorielle basée distance
##############################################################################

def select_reference_pixels(image_rgb, n_refs=3):
    """
    Sélectionne des pixels de référence dans l'image.
    Stratégie : échantillonnage régulier dans l'image.
    
    Parameters
    ----------
    image_rgb : np.ndarray
        Image RGB (H, W, 3).
    n_refs : int
        Nombre de références à sélectionner.
    
    Returns
    -------
    np.ndarray
        Références RGB (n_refs, 3).
    """
    h, w, _ = image_rgb.shape
    refs = []
    
    # Échantillonne en grille
    step_h = h // (n_refs + 1)
    step_w = w // (n_refs + 1)
    
    for i in range(1, n_refs + 1):
        row = step_h * i
        col = step_w * i
        refs.append(image_rgb[row, col, :])
    
    return np.array(refs)


def compute_distance_to_reference(image_rgb, reference, dist_type='L2'):
    """
    Calcule la distance de chaque pixel à une référence.
    
    Parameters
    ----------
    image_rgb : np.ndarray
        Image RGB (H, W, 3).
    reference : np.ndarray
        Pixel de référence RGB (3,).
    dist_type : str
        Type de distance ('L1', 'L2', 'Linf').
    
    Returns
    -------
    np.ndarray
        Image des distances (H, W).
    """
    diff = image_rgb.astype(np.float64) - reference.astype(np.float64)
    
    if dist_type == 'L1':
        return np.sum(np.abs(diff), axis=2)
    elif dist_type == 'L2':
        return np.sqrt(np.sum(diff ** 2, axis=2))
    elif dist_type == 'Linf':
        return np.max(np.abs(diff), axis=2)
    else:
        raise ValueError(f"Type de distance inconnu: {dist_type}")


def compute_histogram_distance_to_refs(image_rgb, references, n_bins=32, dist_type='L2'):
    """
    Calcule l'histogramme des distances aux références.
    
    Parameters
    ----------
    image_rgb : np.ndarray
        Image RGB (H, W, 3).
    references : np.ndarray
        Pixels de référence (n_refs, 3).
    n_bins : int
        Nombre de bins pour l'histogramme.
    dist_type : str
        Type de distance.
    
    Returns
    -------
    np.ndarray
        Histogramme concaténé des distances (n_refs * n_bins,).
    """
    histograms = []
    
    for ref in references:
        dist_map = compute_distance_to_reference(image_rgb, ref, dist_type)
        hist, _ = np.histogram(dist_map.flatten(), bins=n_bins, range=(0, 450))
        hist = hist / np.sum(hist)  # Normalise
        histograms.append(hist)
    
    return np.concatenate(histograms)


def compute_neighborhood_distance_histogram(image_rgb, dx, dy, n_bins=32, dist_type='L2'):
    """
    Calcule l'histogramme des distances au voisinage v(dx, dy).
    
    Parameters
    ----------
    image_rgb : np.ndarray
        Image RGB (H, W, 3).
    dx : int
        Déplacement en lignes.
    dy : int
        Déplacement en colonnes.
    n_bins : int
        Nombre de bins.
    dist_type : str
        Type de distance.
    
    Returns
    -------
    np.ndarray
        Histogramme normalisé (n_bins,).
    """
    h, w, _ = image_rgb.shape
    
    row_start = max(0, -dx)
    row_end = min(h, h - dx)
    col_start = max(0, -dy)
    col_end = min(w, w - dy)
    
    distances = []
    for i in range(row_start, row_end):
        for j in range(col_start, col_end):
            p1 = image_rgb[i, j, :].astype(np.float64)
            p2 = image_rgb[i + dx, j + dy, :].astype(np.float64)
            diff = p1 - p2
            
            if dist_type == 'L1':
                d = np.sum(np.abs(diff))
            elif dist_type == 'L2':
                d = np.sqrt(np.sum(diff ** 2))
            elif dist_type == 'Linf':
                d = np.max(np.abs(diff))
            
            distances.append(d)
    
    hist, _ = np.histogram(distances, bins=n_bins, range=(0, 450))
    hist = hist / np.sum(hist) if np.sum(hist) > 0 else hist
    
    return hist


def compute_vectorial_descriptor(image_rgb, references, dx, dy, n_bins=32, dist_type='L2'):
    """
    Approche vectorielle : combine histogramme des distances aux références
    et histogramme des distances au voisinage.
    
    Parameters
    ----------
    image_rgb : np.ndarray
        Image RGB (H, W, 3).
    references : np.ndarray
        Pixels de référence (n_refs, 3).
    dx, dy : int
        Déplacement pour le voisinage.
    n_bins : int
        Nombre de bins par histogramme.
    dist_type : str
        Type de distance.
    
    Returns
    -------
    np.ndarray
        Descripteur vectoriel combiné.
    """
    hist_refs = compute_histogram_distance_to_refs(image_rgb, references, n_bins, dist_type)
    hist_neighborhood = compute_neighborhood_distance_histogram(image_rgb, dx, dy, n_bins, dist_type)
    
    return np.concatenate([hist_refs, hist_neighborhood])


def distance_vectorial(desc_A, desc_B, dist_func):
    """
    Distance entre deux descripteurs vectoriels.
    
    Parameters
    ----------
    desc_A : np.ndarray
        Descripteur de l'image A.
    desc_B : np.ndarray
        Descripteur de l'image B.
    dist_func : function
        Fonction de distance.
    
    Returns
    -------
    float
        Distance.
    """
    return dist_func(desc_A, desc_B)