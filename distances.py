"""
    File    : distances.py
    Date    : 06/11/2025
    Status  : OK 
    Description : Fonctions de distance/similarité entre histogrammes
"""
##############################################################################
###             Zone 1 : Import Libraries
##############################################################################
import numpy as np 

##############################################################################
###             Zone 2 : Constantes
##############################################################################
EPSILON = 1e-10  # Pour éviter division par zéro et log(0)

##############################################################################
###             Zone 3 : Functions
##############################################################################

def L1_dist(H1, H2):
    """
    Distance L1 (Manhattan) entre 2 histogrammes.
    d = Σ |H1 - H2|
    
    Parameters
    ----------
    H1 : np.ndarray
        Premier histogramme (1D ou 2D).
    H2 : np.ndarray
        Second histogramme (même shape que H1).
    
    Returns
    -------
    float
        Distance L1 (scalaire).
    """
    return np.sum(np.abs(H1 - H2))


def L2_dist(H1, H2):
    """
    Distance L2 (Euclidienne) entre 2 histogrammes.
    d = √(Σ (H1 - H2)²)
    
    Parameters
    ----------
    H1 : np.ndarray
        Premier histogramme (1D ou 2D).
    H2 : np.ndarray
        Second histogramme (même shape que H1).
    
    Returns
    -------
    float
        Distance L2 (scalaire).
    """
    diff = H1 - H2
    return np.sqrt(np.sum(diff * diff))


def Linf_dist(H1, H2):
    """
    Distance L∞ (Chebyshev) entre 2 histogrammes.
    d = max |H1 - H2|
    
    Parameters
    ----------
    H1 : np.ndarray
        Premier histogramme (1D ou 2D).
    H2 : np.ndarray
        Second histogramme (même shape que H1).
    
    Returns
    -------
    float
        Distance L∞ (scalaire).
    """
    return np.max(np.abs(H1 - H2))


def KL_divergence(H1, H2):
    """
    Divergence de Kullback-Leibler.
    KL(H1 || H2) = Σ H1 * log(H1 / H2)
    
    Note: Non symétrique. H1 et H2 doivent être normalisés.
    
    Parameters
    ----------
    H1 : np.ndarray
        Premier histogramme normalisé (1D ou 2D).
    H2 : np.ndarray
        Second histogramme normalisé (même shape que H1).
    
    Returns
    -------
    float
        Divergence KL (scalaire, >= 0).
    """
    H1_safe = H1 + EPSILON
    H2_safe = H2 + EPSILON
    return np.sum(H1_safe * np.log(H1_safe / H2_safe))


def Jeffrey_divergence(H1, H2):
    """
    Divergence de Jeffrey (KL symétrique).
    J(H1, H2) = KL(H1 || H2) + KL(H2 || H1)
    
    Parameters
    ----------
    H1 : np.ndarray
        Premier histogramme normalisé (1D ou 2D).
    H2 : np.ndarray
        Second histogramme normalisé (même shape que H1).
    
    Returns
    -------
    float
        Divergence de Jeffrey (scalaire, >= 0).
    """
    return KL_divergence(H1, H2) + KL_divergence(H2, H1)


def normalize_histogram(H):
    """
    Normalise un histogramme en distribution de probabilités.
    
    Parameters
    ----------
    H : np.ndarray
        Histogramme brut (1D ou 2D).
    
    Returns
    -------
    np.ndarray
        Histogramme normalisé (somme = 1).
    """
    total = np.sum(H)
    if total > 0:
        return H / total
    return H