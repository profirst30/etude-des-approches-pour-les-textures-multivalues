"""
    File    : main.py
    Date    : 13/12/2025
    Description : Analyse de textures - Partie 1 : Niveau de gris
"""
##############################################################################
###             Zone 1 : Import Libraries
##############################################################################
import numpy as np
import matplotlib.pyplot as plt
import imageio.v3 as iio

from distances import L1_dist, L2_dist, Linf_dist, Jeffrey_divergence
from metriques import quantize_image, compute_glcm, extract_all_features

##############################################################################
###             Zone 2 : Constantes
##############################################################################
K = 256  # Niveaux de quantification
DISTANCES = [1, 2, 3]
ANGLES = [0, 45, 90, 135]
IMAGE_FOLDER = "images"
IMAGE_NAMES = [
    'food_tea_03_tension_rgb.png',
    'stone_01_rgb.png',
    'textile_14_cyan_rgb.png',
    'vegetation_leaf_03_amber_rgb.png'
]

# Liste des fonctions de distance à comparer
DIST_FUNCTIONS = {
    'L1': L1_dist,
    'L2': L2_dist,
    'Linf': Linf_dist,
    'Jeffrey': Jeffrey_divergence
}

##############################################################################
###             Zone 3 : Fonctions utilitaires
##############################################################################

def rgb_to_gray(image):
    """
    Convertit une image RGB en niveaux de gris.
    Y = 0.299*R + 0.587*G + 0.114*B
    
    Parameters
    ----------
    image : np.ndarray
        Image RGB (H, W, 3).
    
    Returns
    -------
    np.ndarray
        Image en niveaux de gris (H, W).
    """
    return (0.299 * image[:,:,0] + 
            0.587 * image[:,:,1] + 
            0.114 * image[:,:,2]).astype(np.uint8)


def split_into_4(image):
    """
    Découpe une image en 4 sous-images égales.
    
    Parameters
    ----------
    image : np.ndarray
        Image 2D (H, W).
    
    Returns
    -------
    list
        Liste de 4 sous-images [top-left, top-right, bottom-left, bottom-right].
    """
    h, w = image.shape
    mid_h, mid_w = h // 2, w // 2
    return [
        image[:mid_h, :mid_w],      # top-left
        image[:mid_h, mid_w:],      # top-right
        image[mid_h:, :mid_w],      # bottom-left
        image[mid_h:, mid_w:]       # bottom-right
    ]


##############################################################################
###             Zone 4 : Chargement et préparation des données
##############################################################################

def load_and_prepare_images():
    """
    Charge les images, convertit en gris et découpe en sous-images.
    
    Returns
    -------
    dict
        Dictionnaire {nom_classe: [4 sous-images]}.
    list
        Liste ordonnée des noms de classes.
    """
    data = {}
    class_names = []
    
    for name in IMAGE_NAMES:
        path = f"{IMAGE_FOLDER}/{name}"
        img_rgb = iio.imread(path)
        img_gray = rgb_to_gray(img_rgb)
        
        # Nom de classe = nom sans extension
        class_name = name.replace('_rgb.png', '')
        data[class_name] = split_into_4(img_gray)
        class_names.append(class_name)
    
    return data, class_names


##############################################################################
###             Zone 5 : Calcul des GLCM pour toutes les sous-images
##############################################################################

def compute_all_glcm(data, d, theta, K):
    """
    Calcule les GLCM pour toutes les sous-images.
    
    Parameters
    ----------
    data : dict
        Dictionnaire {nom_classe: [4 sous-images]}.
    d : int
        Distance GLCM.
    theta : int
        Angle GLCM.
    K : int
        Niveaux de quantification.
    
    Returns
    -------
    dict
        Dictionnaire {nom_classe: [4 GLCM]}.
    """
    glcm_data = {}
    for class_name, subimages in data.items():
        glcm_list = []
        for subimg in subimages:
            img_q = quantize_image(subimg, K)
            glcm = compute_glcm(img_q, d, theta, K)
            glcm_list.append(glcm)
        glcm_data[class_name] = glcm_list
    return glcm_data


##############################################################################
###             Zone 6 : Calcul des matrices de distances
##############################################################################

def compute_distance_matrix(glcm_data, class_names, dist_func):
    """
    Calcule la matrice de distances entre toutes les sous-images.
    
    Parameters
    ----------
    glcm_data : dict
        Dictionnaire {nom_classe: [4 GLCM]}.
    class_names : list
        Liste ordonnée des noms de classes.
    dist_func : function
        Fonction de distance à utiliser.
    
    Returns
    -------
    np.ndarray
        Matrice de distances (16 x 16).
    list
        Labels des sous-images.
    """
    all_glcm = []
    labels = []
    for class_name in class_names:
        for i, glcm in enumerate(glcm_data[class_name]):
            all_glcm.append(glcm)
            labels.append(f"{class_name[:4]}_{i}")
    
    n = len(all_glcm)
    dist_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i != j:
                dist_matrix[i, j] = dist_func(all_glcm[i], all_glcm[j])
    
    return dist_matrix, labels


def compute_intra_inter_distances(dist_matrix, n_classes=4, n_samples=4):
    """
    Calcule les distances moyennes intra-classe et inter-classe.
    
    Parameters
    ----------
    dist_matrix : np.ndarray
        Matrice de distances (16 x 16).
    n_classes : int
        Nombre de classes.
    n_samples : int
        Nombre d'échantillons par classe.
    
    Returns
    -------
    float
        Distance moyenne intra-classe.
    float
        Distance moyenne inter-classe.
    """
    intra_distances = []
    inter_distances = []
    
    n = n_classes * n_samples
    
    for i in range(n):
        class_i = i // n_samples
        for j in range(i + 1, n):
            class_j = j // n_samples
            if class_i == class_j:
                intra_distances.append(dist_matrix[i, j])
            else:
                inter_distances.append(dist_matrix[i, j])
    
    mean_intra = np.mean(intra_distances) if intra_distances else 0
    mean_inter = np.mean(inter_distances) if inter_distances else 0
    
    return mean_intra, mean_inter




##############################################################################
###             Zone 7 : Affichage
##############################################################################

def display_subimages(data, class_names):
    """
    Affiche les sous-images pour vérification visuelle.
    """
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    
    for row, class_name in enumerate(class_names):
        for col, subimg in enumerate(data[class_name]):
            axes[row, col].imshow(subimg, cmap='gray')
            axes[row, col].set_title(f"{class_name[:8]}_{col}")
            axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('results/subimages.png', dpi=150)
    plt.close()


def display_distance_matrix(dist_matrix, labels, title, filename):
    """
    Affiche une matrice de distances sous forme de heatmap.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(dist_matrix, cmap='viridis')
    
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    
    plt.colorbar(im)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f'results/{filename}', dpi=150)
    plt.close()


def display_glcm_matrices(data, class_names, d, theta, K):
    """
    Affiche les GLCM des 4 images (première sous-image de chaque classe).
    
    Parameters
    ----------
    data : dict
        Données des sous-images.
    class_names : list
        Noms des classes.
    d : int
        Distance GLCM.
    theta : int
        Angle GLCM.
    K : int
        Niveaux de quantification.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    
    for idx, class_name in enumerate(class_names):
        # Prend la première sous-image de chaque classe
        subimg = data[class_name][0]
        img_q = quantize_image(subimg, K)
        glcm = compute_glcm(img_q, d, theta, K)
        
        im = axes[idx].imshow(glcm, cmap='hot', interpolation='nearest')
        axes[idx].set_title(f"{class_name}")
        axes[idx].set_xlabel("Niveau j")
        axes[idx].set_ylabel("Niveau i")
        plt.colorbar(im, ax=axes[idx], fraction=0.046)
    
    plt.suptitle(f"Matrices GLCM (d={d}, θ={theta}°, K={K})", fontsize=14)
    plt.tight_layout()
    plt.savefig(f'results/glcm_matrices_d{d}_t{theta}.png', dpi=150)
    plt.close()


##############################################################################
###             Zone 8 : Analyse complète
##############################################################################

def analyse_distance_metrics(data, class_names, d, theta, K):
    """
    Compare les 4 métriques de distance pour un (d, theta) donné.
    
    Parameters
    ----------
    data : dict
        Données des sous-images.
    class_names : list
        Noms des classes.
    d : int
        Distance GLCM.
    theta : int
        Angle GLCM.
    K : int
        Niveaux de quantification.
    
    Returns
    -------
    dict
        Résultats {metric_name: (intra, inter, ratio)}.
    """
    glcm_data = compute_all_glcm(data, d, theta, K)
    results = {}
    
    for metric_name, dist_func in DIST_FUNCTIONS.items():
        dist_matrix, labels = compute_distance_matrix(glcm_data, class_names, dist_func)
        mean_intra, mean_inter = compute_intra_inter_distances(dist_matrix)
        ratio = mean_inter / mean_intra if mean_intra > 0 else 0
        results[metric_name] = (mean_intra, mean_inter, ratio)
        
        # Sauvegarde la matrice de distances
        display_distance_matrix(
            dist_matrix, labels,
            f"Matrice {metric_name} (d={d}, θ={theta}°, K={K})",
            f"dist_matrix_{metric_name}_d{d}_t{theta}.png"
        )
    
    return results


def analyse_d_theta_impact(data, class_names, K, metric_name='L2'):
    """
    Analyse l'impact de d et theta sur la discrimination.
    
    Parameters
    ----------
    data : dict
        Données des sous-images.
    class_names : list
        Noms des classes.
    K : int
        Niveaux de quantification.
    metric_name : str
        Métrique à utiliser pour l'analyse.
    
    Returns
    -------
    np.ndarray
        Matrice des ratios (len(DISTANCES) x len(ANGLES)).
    """
    dist_func = DIST_FUNCTIONS[metric_name]
    results_matrix = np.zeros((len(DISTANCES), len(ANGLES)))
    
    for i, d in enumerate(DISTANCES):
        for j, theta in enumerate(ANGLES):
            glcm_data = compute_all_glcm(data, d, theta, K)
            dist_matrix, _ = compute_distance_matrix(glcm_data, class_names, dist_func)
            mean_intra, mean_inter = compute_intra_inter_distances(dist_matrix)
            ratio = mean_inter / mean_intra if mean_intra > 0 else 0
            results_matrix[i, j] = ratio
    
    return results_matrix


def display_d_theta_heatmap(results_matrix, metric_name):
    """
    Affiche la heatmap des ratios inter/intra en fonction de d et theta.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(results_matrix, cmap='RdYlGn', aspect='auto')
    
    ax.set_xticks(np.arange(len(ANGLES)))
    ax.set_yticks(np.arange(len(DISTANCES)))
    ax.set_xticklabels([f"{a}°" for a in ANGLES])
    ax.set_yticklabels([f"d={d}" for d in DISTANCES])
    
    ax.set_xlabel("Angle θ")
    ax.set_ylabel("Distance d")
    ax.set_title(f"Ratio inter/intra ({metric_name}) - Plus c'est vert, meilleure est la discrimination")
    
    # Ajoute les valeurs dans les cellules
    for i in range(len(DISTANCES)):
        for j in range(len(ANGLES)):
            text = ax.text(j, i, f"{results_matrix[i, j]:.2f}",
                          ha="center", va="center", color="black", fontsize=12)
    
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(f'results/heatmap_d_theta_{metric_name}.png', dpi=150)
    plt.close()


##############################################################################
###             Zone 9 : Main
##############################################################################

if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    
    # 1. Chargement des images
    print("=" * 60)
    print("CHARGEMENT DES IMAGES")
    print("=" * 60)
    data, class_names = load_and_prepare_images()
    
    for class_name, subimages in data.items():
        print(f"  {class_name}: {len(subimages)} sous-images, shape={subimages[0].shape}")
    
    # 2. Affichage des sous-images
    display_subimages(data, class_names)
    print("\n[OK] Sous-images sauvegardées: results/subimages.png")

    # 3. Affichage des GLCM
    print("\n[INFO] Génération des matrices GLCM...")
    display_glcm_matrices(data, class_names, d=1, theta=0, K=K)
    print("[OK] GLCM sauvegardées: results/glcm_matrices_d1_t0.png")
    
    # =========================================================================
    # PARTIE 1 : Comparaison des métriques de distance
    # =========================================================================
    print("\n" + "=" * 60)
    print("PARTIE 1 : COMPARAISON DES METRIQUES DE DISTANCE")
    print("=" * 60)
    print(f"Paramètres: d=1, θ=0°, K={K}")
    
    results = analyse_distance_metrics(data, class_names, d=1, theta=0, K=K)
    
    print(f"\n{'Métrique':<12} {'Intra':<12} {'Inter':<12} {'Ratio':<12}")
    print("-" * 48)
    for metric_name, (intra, inter, ratio) in results.items():
        print(f"{metric_name:<12} {intra:<12.4f} {inter:<12.4f} {ratio:<12.4f}")
    
    # Trouve la meilleure métrique
    best_metric = max(results, key=lambda x: results[x][2])
    print(f"\n=> Meilleure métrique: {best_metric} (ratio = {results[best_metric][2]:.4f})")
    
    # =========================================================================
    # PARTIE 2 : Impact de d et theta
    # =========================================================================
    print("\n" + "=" * 60)
    print("PARTIE 2 : IMPACT DE d ET θ")
    print("=" * 60)
    
    # Analyse pour chaque métrique
    for metric_name in DIST_FUNCTIONS.keys():
        print(f"\nAnalyse avec {metric_name}...")
        results_matrix = analyse_d_theta_impact(data, class_names, K, metric_name)
        display_d_theta_heatmap(results_matrix, metric_name)
        
        # Trouve le meilleur (d, theta)
        best_idx = np.unravel_index(np.argmax(results_matrix), results_matrix.shape)
        best_d = DISTANCES[best_idx[0]]
        best_theta = ANGLES[best_idx[1]]
        best_ratio = results_matrix[best_idx]
        
        print(f"  Meilleur: d={best_d}, θ={best_theta}° (ratio={best_ratio:.4f})")
    
    # =========================================================================
    # RESUME
    # =========================================================================
    print("\n" + "=" * 60)
    print("RESUME")
    print("=" * 60)
    print("\nFigures générées dans results/:")
    print("  - subimages.png")
    print("  - dist_matrix_[L1|L2|Linf|Jeffrey]_d1_t0.png")
    print("  - heatmap_d_theta_[L1|L2|Linf|Jeffrey].png")
    
    print("\n[OK] Analyse terminée.")