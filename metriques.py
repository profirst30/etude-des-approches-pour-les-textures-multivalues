"""
    File    : metriques.py
    Date    : 06/11/2025
    Status  : OK 
    Description : Calcul GLCM et extraction de features texture
"""
##############################################################################
###             Zone 1 : Import Libraries
##############################################################################
import numpy as np

##############################################################################
###             Zone 2 : Constantes
##############################################################################
EPSILON = 1e-10

# Offsets (dx, dy) pour chaque angle, distance d=1
# dx = déplacement en lignes, dy = déplacement en colonnes
ANGLE_OFFSETS = {
    0:   (0, 1),    # horizontal droite
    45:  (-1, 1),   # diagonal haut-droite
    90:  (-1, 0),   # vertical haut
    135: (-1, -1)   # diagonal haut-gauche
}

##############################################################################
###             Zone 3 : Functions
##############################################################################

def quantize_image(image, K):
    """
    Quantifie une image en K niveaux (0 à K-1).
    
    Parameters
    ----------
    image : np.ndarray
        Image en niveaux de gris (valeurs 0-255).
    K : int
        Nombre de niveaux de quantification.
    
    Returns
    -------
    np.ndarray
        Image quantifiée (valeurs 0 à K-1).
    """
    # Normalise entre 0 et K-1
    img_normalized = image / 256.0  # [0, 1)
    img_quantized = np.floor(img_normalized * K).astype(np.int32)
    # Sécurité : clamp entre 0 et K-1
    img_quantized = np.clip(img_quantized, 0, K - 1)
    return img_quantized


def compute_glcm(image, d, theta, K):
    """
    Calcule la matrice de co-occurrence (GLCM) normalisée.
    
    Parameters
    ----------
    image : np.ndarray
        Image quantifiée en K niveaux (valeurs 0 à K-1).
    d : int
        Distance entre pixels.
    theta : int
        Angle en degrés (0, 45, 90, 135).
    K : int
        Nombre de niveaux de gris.
    
    Returns
    -------
    np.ndarray
        GLCM normalisée de shape (K, K).
    """
    # Récupère l'offset de base et applique la distance
    dx_base, dy_base = ANGLE_OFFSETS[theta]
    dx = dx_base * d
    dy = dy_base * d
    
    rows, cols = image.shape
    glcm = np.zeros((K, K), dtype=np.float64)
    
    # Définit les bornes pour éviter les dépassements
    row_start = max(0, -dx)
    row_end = min(rows, rows - dx)
    col_start = max(0, -dy)
    col_end = min(cols, cols - dy)
    
    # Parcours des pixels valides
    for i in range(row_start, row_end):
        for j in range(col_start, col_end):
            val1 = image[i, j]
            val2 = image[i + dx, j + dy]
            glcm[val1, val2] += 1
    
    # Symétrise la GLCM
    glcm = glcm + glcm.T
    
    # Normalise
    total = np.sum(glcm)
    if total > 0:
        glcm = glcm / total
    
    return glcm


def glcm_contrast(glcm):
    """
    Calcule le Contrast de la GLCM.
    Contrast = Σ (i-j)² * P(i,j)
    
    Mesure les variations locales d'intensité.
    
    Parameters
    ----------
    glcm : np.ndarray
        GLCM normalisée (K x K).
    
    Returns
    -------
    float
        Valeur du contrast.
    """
    K = glcm.shape[0]
    i, j = np.meshgrid(np.arange(K), np.arange(K), indexing='ij')
    return np.sum(((i - j) ** 2) * glcm)


def glcm_energy(glcm):
    """
    Calcule l'Energy (ASM) de la GLCM.
    Energy = Σ P(i,j)²
    
    Mesure l'uniformité/régularité de la texture.
    
    Parameters
    ----------
    glcm : np.ndarray
        GLCM normalisée (K x K).
    
    Returns
    -------
    float
        Valeur de l'energy (entre 0 et 1).
    """
    return np.sum(glcm ** 2)


def glcm_homogeneity(glcm):
    """
    Calcule l'Homogeneity de la GLCM.
    Homogeneity = Σ P(i,j) / (1 + |i-j|)
    
    Mesure la proximité des valeurs par rapport à la diagonale.
    
    Parameters
    ----------
    glcm : np.ndarray
        GLCM normalisée (K x K).
    
    Returns
    -------
    float
        Valeur de l'homogeneity (entre 0 et 1).
    """
    K = glcm.shape[0]
    i, j = np.meshgrid(np.arange(K), np.arange(K), indexing='ij')
    return np.sum(glcm / (1 + np.abs(i - j)))


def glcm_correlation(glcm):
    """
    Calcule la Correlation de la GLCM.
    Correlation = Σ (i - μi)(j - μj) * P(i,j) / (σi * σj)
    
    Mesure la dépendance linéaire entre niveaux de gris.
    
    Parameters
    ----------
    glcm : np.ndarray
        GLCM normalisée (K x K).
    
    Returns
    -------
    float
        Valeur de la correlation (entre -1 et 1).
    """
    K = glcm.shape[0]
    i, j = np.meshgrid(np.arange(K), np.arange(K), indexing='ij')
    
    # Moyennes marginales
    mu_i = np.sum(i * glcm)
    mu_j = np.sum(j * glcm)
    
    # Écarts-types marginaux
    sigma_i = np.sqrt(np.sum(((i - mu_i) ** 2) * glcm))
    sigma_j = np.sqrt(np.sum(((j - mu_j) ** 2) * glcm))
    
    # Évite division par zéro
    if sigma_i < EPSILON or sigma_j < EPSILON:
        return 0.0
    
    correlation = np.sum((i - mu_i) * (j - mu_j) * glcm) / (sigma_i * sigma_j)
    return correlation


def glcm_entropy(glcm):
    """
    Calcule l'Entropy de la GLCM.
    Entropy = -Σ P(i,j) * log(P(i,j))
    
    Mesure le désordre/complexité de la texture.
    
    Parameters
    ----------
    glcm : np.ndarray
        GLCM normalisée (K x K).
    
    Returns
    -------
    float
        Valeur de l'entropy (>= 0).
    """
    glcm_safe = glcm + EPSILON
    return -np.sum(glcm * np.log(glcm_safe))


def extract_all_features(glcm):
    """
    Extrait toutes les features d'une GLCM.
    
    Parameters
    ----------
    glcm : np.ndarray
        GLCM normalisée (K x K).
    
    Returns
    -------
    dict
        Dictionnaire contenant les 5 features.
    """
    return {
        'contrast': glcm_contrast(glcm),
        'energy': glcm_energy(glcm),
        'homogeneity': glcm_homogeneity(glcm),
        'correlation': glcm_correlation(glcm),
        'entropy': glcm_entropy(glcm)
    }