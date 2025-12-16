"""
    File    : main_couleur.py
    Date    : 13/12/2025
    Description : Analyse de textures couleur - CMA, CCMA, Indexée, Vectorielle
"""
##############################################################################
###             Zone 1 : Import Libraries
##############################################################################
import numpy as np
import matplotlib.pyplot as plt
import imageio.v3 as iio

from distances import L1_dist, L2_dist, Linf_dist, Jeffrey_divergence
from couleur import (
    compute_cma, distance_cma,
    compute_ccma, distance_ccma,
    compute_indexed_glcm, distance_indexed,
    compute_vectorial_descriptor, distance_vectorial,
    select_reference_pixels
)

##############################################################################
###             Zone 2 : Constantes
##############################################################################
# Niveaux de quantification adaptés à chaque approche
K_CMA = 16      # CMA et CCMA : GLCM de taille K×K = 16×16 = 256 cellules
K_INDEXED = 8   # Indexée : GLCM de taille K³×K³ = 512×512 = 262144 cellules

IMAGE_FOLDER = "images"
IMAGE_NAMES = [
    'food_tea_03_tension_rgb.png',
    'stone_01_rgb.png',
    'textile_14_cyan_rgb.png',
    'vegetation_leaf_03_amber_rgb.png'
]

DIST_FUNCTIONS = {
    'L1': L1_dist,
    'L2': L2_dist,
    'Linf': Linf_dist,
    'Jeffrey': Jeffrey_divergence
}

# Paramètres GLCM optimaux (issus de l'analyse niveau de gris)
D_OPTIMAL = 2
THETA_OPTIMAL = 135

##############################################################################
###             Zone 3 : Fonctions utilitaires
##############################################################################

def split_into_4_rgb(image):
    """
    Découpe une image RGB en 4 sous-images.
    """
    h, w, c = image.shape
    mid_h, mid_w = h // 2, w // 2
    return [
        image[:mid_h, :mid_w, :],
        image[:mid_h, mid_w:, :],
        image[mid_h:, :mid_w, :],
        image[mid_h:, mid_w:, :]
    ]


def load_images_color():
    """
    Charge les images couleur et découpe en sous-images.
    """
    data = {}
    class_names = []
    
    for name in IMAGE_NAMES:
        path = f"{IMAGE_FOLDER}/{name}"
        img_rgb = iio.imread(path)
        class_name = name.replace('_rgb.png', '')
        data[class_name] = split_into_4_rgb(img_rgb)
        class_names.append(class_name)
    
    return data, class_names


def compute_intra_inter(dist_matrix, n_classes=4, n_samples=4):
    """
    Calcule distances moyennes intra et inter classes.
    """
    intra, inter = [], []
    n = n_classes * n_samples
    
    for i in range(n):
        for j in range(i + 1, n):
            if i // n_samples == j // n_samples:
                intra.append(dist_matrix[i, j])
            else:
                inter.append(dist_matrix[i, j])
    
    return np.mean(intra), np.mean(inter)


def display_distance_matrix(dist_matrix, labels, title, filename):
    """
    Affiche et sauvegarde une matrice de distances.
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


##############################################################################
###             Zone 4 : Visualisation des GLCM couleur
##############################################################################

def display_cma_glcm(data, class_names, d, theta, K):
    """
    Affiche les 3 GLCM CMA pour chaque classe (première sous-image).
    """
    fig, axes = plt.subplots(4, 3, figsize=(12, 14))
    
    for row, class_name in enumerate(class_names):
        subimg = data[class_name][0]
        glcm_cma = compute_cma(subimg, d, theta, K)
        
        for col, ch in enumerate(['R', 'G', 'B']):
            im = axes[row, col].imshow(glcm_cma[ch], cmap='hot')
            axes[row, col].set_title(f"{class_name[:8]} - {ch}")
            axes[row, col].set_xlabel("j")
            axes[row, col].set_ylabel("i")
            plt.colorbar(im, ax=axes[row, col], fraction=0.046)
    
    plt.suptitle(f"GLCM CMA (d={d}, θ={theta}°, K={K})", fontsize=14)
    plt.tight_layout()
    plt.savefig(f'results/glcm_cma_d{d}_t{theta}.png', dpi=150)
    plt.close()


def display_ccma_glcm(data, class_names, d, theta, K):
    """
    Affiche les 6 GLCM CCMA pour chaque classe (première sous-image).
    """
    pairs = ['R-R', 'R-G', 'R-B', 'G-G', 'G-B', 'B-B']
    
    for class_name in class_names:
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        axes = axes.flatten()
        
        subimg = data[class_name][0]
        glcm_ccma = compute_ccma(subimg, d, theta, K)
        
        for idx, pair in enumerate(pairs):
            im = axes[idx].imshow(glcm_ccma[pair], cmap='hot')
            axes[idx].set_title(f"{pair}")
            plt.colorbar(im, ax=axes[idx], fraction=0.046)
        
        plt.suptitle(f"GLCM CCMA - {class_name} (d={d}, θ={theta}°, K={K})", fontsize=14)
        plt.tight_layout()
        plt.savefig(f'results/glcm_ccma_{class_name[:8]}_d{d}_t{theta}.png', dpi=150)
        plt.close()


def display_indexed_glcm(data, class_names, d, theta, K):
    """
    Affiche les GLCM indexées pour chaque classe (première sous-image).
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, class_name in enumerate(class_names):
        subimg = data[class_name][0]
        glcm = compute_indexed_glcm(subimg, d, theta, K)
        
        im = axes[idx].imshow(glcm, cmap='hot')
        axes[idx].set_title(f"{class_name}")
        axes[idx].set_xlabel("j")
        axes[idx].set_ylabel("i")
        plt.colorbar(im, ax=axes[idx], fraction=0.046)
    
    plt.suptitle(f"GLCM Indexée (d={d}, θ={theta}°, K={K}, taille={K**3}×{K**3})", fontsize=14)
    plt.tight_layout()
    plt.savefig(f'results/glcm_indexed_d{d}_t{theta}.png', dpi=150)
    plt.close()


##############################################################################
###             Zone 5 : Analyse par approche
##############################################################################

def analyse_cma(data, class_names, d, theta, K):
    """
    Analyse complète de l'approche CMA.
    """
    print(f"\n--- Calcul des GLCM CMA (K={K}) ---")
    all_glcm = []
    labels = []
    
    for class_name in class_names:
        for i, subimg in enumerate(data[class_name]):
            glcm = compute_cma(subimg, d, theta, K)
            all_glcm.append(glcm)
            labels.append(f"{class_name[:4]}_{i}")
    
    return all_glcm, labels


def analyse_ccma(data, class_names, d, theta, K):
    """
    Analyse complète de l'approche CCMA.
    """
    print(f"\n--- Calcul des GLCM CCMA (K={K}) ---")
    all_glcm = []
    labels = []
    
    for class_name in class_names:
        for i, subimg in enumerate(data[class_name]):
            glcm = compute_ccma(subimg, d, theta, K)
            all_glcm.append(glcm)
            labels.append(f"{class_name[:4]}_{i}")
    
    return all_glcm, labels


def analyse_indexed(data, class_names, d, theta, K):
    """
    Analyse complète de l'approche indexée.
    """
    print(f"\n--- Calcul des GLCM Indexées (K={K}, taille={K**3}×{K**3}) ---")
    all_glcm = []
    labels = []
    
    for class_name in class_names:
        for i, subimg in enumerate(data[class_name]):
            glcm = compute_indexed_glcm(subimg, d, theta, K)
            all_glcm.append(glcm)
            labels.append(f"{class_name[:4]}_{i}")
    
    return all_glcm, labels


def compute_distance_matrix_generic(all_glcm, labels, dist_func, distance_func_wrapper):
    """
    Calcule la matrice de distances pour une liste de GLCM.
    """
    n = len(all_glcm)
    dist_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i != j:
                dist_matrix[i, j] = distance_func_wrapper(all_glcm[i], all_glcm[j], dist_func)
    
    return dist_matrix

##############################################################################
###             Zone 7 : Approche Vectorielle basée distance
##############################################################################

def define_global_references():
    """
    Définit des références couleur globales pour toutes les images.
    Stratégie : coins de l'espace RGB + gris moyen.
    """
    references = np.array([
        [0, 0, 0],        # Noir
        [255, 255, 255],  # Blanc
        [128, 128, 128],  # Gris moyen
    ], dtype=np.float64)
    return references


def compute_distance_map(image_rgb, reference, dist_type='L2'):
    """
    Calcule la carte des distances de chaque pixel à une référence.
    """
    diff = image_rgb.astype(np.float64) - reference.astype(np.float64)
    
    if dist_type == 'L1':
        return np.sum(np.abs(diff), axis=2)
    elif dist_type == 'L2':
        return np.sqrt(np.sum(diff ** 2, axis=2))
    elif dist_type == 'Linf':
        return np.max(np.abs(diff), axis=2)


def compute_neighborhood_distance_map(image_rgb, dx, dy, dist_type='L2'):
    """
    Calcule la carte des distances entre chaque pixel et son voisin à (dx, dy).
    """
    h, w, _ = image_rgb.shape
    dist_map = np.zeros((h, w), dtype=np.float64)
    
    row_start = max(0, -dx)
    row_end = min(h, h - dx)
    col_start = max(0, -dy)
    col_end = min(w, w - dy)
    
    for i in range(row_start, row_end):
        for j in range(col_start, col_end):
            p1 = image_rgb[i, j, :].astype(np.float64)
            p2 = image_rgb[i + dx, j + dy, :].astype(np.float64)
            diff = p1 - p2
            
            if dist_type == 'L1':
                dist_map[i, j] = np.sum(np.abs(diff))
            elif dist_type == 'L2':
                dist_map[i, j] = np.sqrt(np.sum(diff ** 2))
            elif dist_type == 'Linf':
                dist_map[i, j] = np.max(np.abs(diff))
    
    return dist_map


def compute_vectorial_descriptor(image_rgb, references, dx, dy, n_bins=32, dist_type='L2'):
    """
    Calcule le descripteur vectoriel combinant :
    - Histogrammes des distances aux références
    - Histogramme des distances au voisinage
    """
    histograms = []
    
    # Histogrammes des distances aux références
    for ref in references:
        dist_map = compute_distance_map(image_rgb, ref, dist_type)
        hist, _ = np.histogram(dist_map.flatten(), bins=n_bins, range=(0, 450))
        hist = hist / np.sum(hist)
        histograms.append(hist)
    
    # Histogramme des distances au voisinage
    neighborhood_map = compute_neighborhood_distance_map(image_rgb, dx, dy, dist_type)
    hist_neigh, _ = np.histogram(neighborhood_map.flatten(), bins=n_bins, range=(0, 450))
    hist_neigh = hist_neigh / np.sum(hist_neigh) if np.sum(hist_neigh) > 0 else hist_neigh
    histograms.append(hist_neigh)
    
    return np.concatenate(histograms)


def distance_vectorial(desc_A, desc_B, dist_func):
    """
    Distance entre deux descripteurs vectoriels.
    """
    return dist_func(desc_A, desc_B)


def display_distance_maps(data, class_names, references):
    """
    Affiche les cartes de distances aux références pour chaque texture.
    """
    ref_names = ['Noir', 'Blanc', 'Gris']
    
    fig, axes = plt.subplots(4, 3, figsize=(12, 14))
    
    for row, class_name in enumerate(class_names):
        subimg = data[class_name][0]
        
        for col, (ref, ref_name) in enumerate(zip(references, ref_names)):
            dist_map = compute_distance_map(subimg, ref, 'L2')
            im = axes[row, col].imshow(dist_map, cmap='viridis')
            axes[row, col].set_title(f"{class_name[:8]} → {ref_name}")
            axes[row, col].axis('off')
            plt.colorbar(im, ax=axes[row, col], fraction=0.046)
    
    plt.suptitle("Cartes de distances aux références (L2)", fontsize=14)
    plt.tight_layout()
    plt.savefig('results/distance_maps_references.png', dpi=150)
    plt.close()


def display_neighborhood_maps(data, class_names, dx, dy):
    """
    Affiche les cartes de distances au voisinage pour chaque texture.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    
    for idx, class_name in enumerate(class_names):
        subimg = data[class_name][0]
        dist_map = compute_neighborhood_distance_map(subimg, dx, dy, 'L2')
        
        im = axes[idx].imshow(dist_map, cmap='hot')
        axes[idx].set_title(f"{class_name}")
        axes[idx].axis('off')
        plt.colorbar(im, ax=axes[idx], fraction=0.046)
    
    plt.suptitle(f"Cartes de distances au voisinage (dx={dx}, dy={dy})", fontsize=14)
    plt.tight_layout()
    plt.savefig(f'results/distance_maps_neighborhood_dx{dx}_dy{dy}.png', dpi=150)
    plt.close()


def display_histograms_vectorial(data, class_names, references, dx, dy, n_bins=32):
    """
    Affiche les histogrammes du descripteur vectoriel pour chaque texture.
    """
    ref_names = ['Noir', 'Blanc', 'Gris', 'Voisinage']
    
    fig, axes = plt.subplots(4, 4, figsize=(14, 12))
    
    for row, class_name in enumerate(class_names):
        subimg = data[class_name][0]
        
        # Histogrammes distances aux références
        for col, (ref, ref_name) in enumerate(zip(references, ref_names[:3])):
            dist_map = compute_distance_map(subimg, ref, 'L2')
            hist, bins = np.histogram(dist_map.flatten(), bins=n_bins, range=(0, 450))
            hist = hist / np.sum(hist)
            
            axes[row, col].bar(bins[:-1], hist, width=bins[1]-bins[0], color='steelblue', edgecolor='black')
            axes[row, col].set_title(f"{class_name[:8]} → {ref_name}")
            axes[row, col].set_xlabel("Distance")
            axes[row, col].set_ylabel("Fréquence")
        
        # Histogramme voisinage
        neigh_map = compute_neighborhood_distance_map(subimg, dx, dy, 'L2')
        hist_n, bins_n = np.histogram(neigh_map.flatten(), bins=n_bins, range=(0, 450))
        hist_n = hist_n / np.sum(hist_n) if np.sum(hist_n) > 0 else hist_n
        
        axes[row, 3].bar(bins_n[:-1], hist_n, width=bins_n[1]-bins_n[0], color='coral', edgecolor='black')
        axes[row, 3].set_title(f"{class_name[:8]} → Voisinage")
        axes[row, 3].set_xlabel("Distance")
        axes[row, 3].set_ylabel("Fréquence")
    
    plt.suptitle(f"Histogrammes du descripteur vectoriel (dx={dx}, dy={dy})", fontsize=14)
    plt.tight_layout()
    plt.savefig(f'results/histograms_vectorial_dx{dx}_dy{dy}.png', dpi=150)
    plt.close()


def analyse_vectorial(data, class_names, references, dx, dy, n_bins=32):
    """
    Analyse complète de l'approche vectorielle.
    """
    print(f"\n--- Calcul des descripteurs vectoriels (n_refs={len(references)}, n_bins={n_bins}) ---")
    all_desc = []
    labels = []
    
    for class_name in class_names:
        for i, subimg in enumerate(data[class_name]):
            desc = compute_vectorial_descriptor(subimg, references, dx, dy, n_bins, 'L2')
            all_desc.append(desc)
            labels.append(f"{class_name[:4]}_{i}")
    
    return all_desc, labels

##############################################################################
###             Zone 8 : Main
##############################################################################

if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    
    # Chargement
    print("=" * 60)
    print("CHARGEMENT DES IMAGES COULEUR")
    print("=" * 60)
    data, class_names = load_images_color()
    
    for cn in class_names:
        print(f"  {cn}: {len(data[cn])} sous-images, shape={data[cn][0].shape}")
    
    d, theta = D_OPTIMAL, THETA_OPTIMAL
    print(f"\nParamètres GLCM: d={d}, θ={theta}°")
    print(f"Quantification: K_CMA={K_CMA}, K_INDEXED={K_INDEXED}")
    
    # =========================================================================
    # Visualisation des GLCM
    # =========================================================================
    print("\n" + "=" * 60)
    print("VISUALISATION DES GLCM COULEUR")
    print("=" * 60)
    
    print("Génération GLCM CMA...")
    display_cma_glcm(data, class_names, d, theta, K_CMA)
    
    print("Génération GLCM CCMA...")
    display_ccma_glcm(data, class_names, d, theta, K_CMA)
    
    print("Génération GLCM Indexées...")
    display_indexed_glcm(data, class_names, d, theta, K_INDEXED)
    
    # =========================================================================
    # Analyse CMA
    # =========================================================================
    print("\n" + "=" * 60)
    print("APPROCHE CMA (3 GLCM : R, G, B)")
    print("=" * 60)
    
    all_glcm_cma, labels = analyse_cma(data, class_names, d, theta, K_CMA)
    
    results_cma = {}
    print("\nMatrices de distances CMA:")
    print(f"{'Métrique':<12} {'Intra':<12} {'Inter':<12} {'Ratio':<12}")
    print("-" * 48)
    for metric_name, dist_func in DIST_FUNCTIONS.items():
        dist_matrix = compute_distance_matrix_generic(all_glcm_cma, labels, dist_func, distance_cma)
        intra, inter = compute_intra_inter(dist_matrix)
        ratio = inter / intra if intra > 0 else 0
        results_cma[metric_name] = ratio
        print(f"{metric_name:<12} {intra:<12.4f} {inter:<12.4f} {ratio:<12.4f}")
        
        if metric_name == 'Jeffrey':
            display_distance_matrix(dist_matrix, labels, 
                                   f"CMA - Jeffrey (d={d}, θ={theta}°, K={K_CMA})", 
                                   "dist_matrix_CMA_Jeffrey.png")
    
    # =========================================================================
    # Analyse CCMA
    # =========================================================================
    print("\n" + "=" * 60)
    print("APPROCHE CCMA (6 GLCM : R-R, R-G, R-B, G-G, G-B, B-B)")
    print("=" * 60)
    
    all_glcm_ccma, labels = analyse_ccma(data, class_names, d, theta, K_CMA)
    
    results_ccma = {}
    print("\nMatrices de distances CCMA:")
    print(f"{'Métrique':<12} {'Intra':<12} {'Inter':<12} {'Ratio':<12}")
    print("-" * 48)
    for metric_name, dist_func in DIST_FUNCTIONS.items():
        dist_matrix = compute_distance_matrix_generic(all_glcm_ccma, labels, dist_func, distance_ccma)
        intra, inter = compute_intra_inter(dist_matrix)
        ratio = inter / intra if intra > 0 else 0
        results_ccma[metric_name] = ratio
        print(f"{metric_name:<12} {intra:<12.4f} {inter:<12.4f} {ratio:<12.4f}")
        
        if metric_name == 'Jeffrey':
            display_distance_matrix(dist_matrix, labels,
                                   f"CCMA - Jeffrey (d={d}, θ={theta}°, K={K_CMA})",
                                   "dist_matrix_CCMA_Jeffrey.png")
    
    # =========================================================================
    # Analyse Indexée
    # =========================================================================
    print("\n" + "=" * 60)
    print(f"APPROCHE INDEXEE (1 GLCM de taille {K_INDEXED**3}×{K_INDEXED**3})")
    print("=" * 60)
    
    all_glcm_idx, labels = analyse_indexed(data, class_names, d, theta, K_INDEXED)
    
    results_idx = {}
    print("\nMatrices de distances Indexée:")
    print(f"{'Métrique':<12} {'Intra':<12} {'Inter':<12} {'Ratio':<12}")
    print("-" * 48)
    for metric_name, dist_func in DIST_FUNCTIONS.items():
        dist_matrix = compute_distance_matrix_generic(all_glcm_idx, labels, dist_func, distance_indexed)
        intra, inter = compute_intra_inter(dist_matrix)
        ratio = inter / intra if intra > 0 else 0
        results_idx[metric_name] = ratio
        print(f"{metric_name:<12} {intra:<12.4f} {inter:<12.4f} {ratio:<12.4f}")
        
        if metric_name == 'Jeffrey':
            display_distance_matrix(dist_matrix, labels,
                                   f"Indexée - Jeffrey (d={d}, θ={theta}°, K={K_INDEXED})",
                                   "dist_matrix_Indexed_Jeffrey.png")
    
    # =========================================================================
    # Tableau récapitulatif
    # =========================================================================
    print("\n" + "=" * 60)
    print("TABLEAU RECAPITULATIF (Ratio inter/intra)")
    print("=" * 60)
    
    print(f"\n{'Approche':<12}", end="")
    for metric in DIST_FUNCTIONS.keys():
        print(f"{metric:<12}", end="")
    print()
    print("-" * 60)
    
    print(f"{'CMA':<12}", end="")
    for metric in DIST_FUNCTIONS.keys():
        print(f"{results_cma[metric]:<12.2f}", end="")
    print()
    
    print(f"{'CCMA':<12}", end="")
    for metric in DIST_FUNCTIONS.keys():
        print(f"{results_ccma[metric]:<12.2f}", end="")
    print()
    
    print(f"{'Indexée':<12}", end="")
    for metric in DIST_FUNCTIONS.keys():
        print(f"{results_idx[metric]:<12.2f}", end="")
    print()
    
    # Meilleure configuration
    all_results = {
        'CMA': results_cma,
        'CCMA': results_ccma,
        'Indexée': results_idx
    }
    
    best_ratio = 0
    best_config = None
    for approach, results in all_results.items():
        for metric, ratio in results.items():
            if ratio > best_ratio:
                best_ratio = ratio
                best_config = (approach, metric)
    
    print(f"\n=> Meilleure configuration: {best_config[0]} + {best_config[1]} (ratio={best_ratio:.2f})")
    
    print("\n" + "=" * 60)
    print("FIGURES GENEREES")
    print("=" * 60)
    print("  - glcm_cma_d*_t*.png")
    print("  - glcm_ccma_*_d*_t*.png (4 fichiers)")
    print("  - glcm_indexed_d*_t*.png")
    print("  - dist_matrix_CMA_Jeffrey.png")
    print("  - dist_matrix_CCMA_Jeffrey.png")
    print("  - dist_matrix_Indexed_Jeffrey.png")
    
    # =========================================================================
    # Analyse Vectorielle basée distance
    # =========================================================================
    print("\n" + "=" * 60)
    print("APPROCHE VECTORIELLE BASEE DISTANCE")
    print("=" * 60)
    
    # Définir les références globales
    references = define_global_references()
    print(f"Références: Noir (0,0,0), Blanc (255,255,255), Gris (128,128,128)")
    
    # Paramètres de voisinage (cohérents avec GLCM)
    dx, dy = -2, -2  # Correspond à d=2, theta=135°
    n_bins = 32
    
    print(f"Voisinage: dx={dx}, dy={dy}")
    print(f"Nombre de bins: {n_bins}")
    
    # Visualisations
    print("\nGénération des cartes de distances...")
    display_distance_maps(data, class_names, references)
    display_neighborhood_maps(data, class_names, dx, dy)
    display_histograms_vectorial(data, class_names, references, dx, dy, n_bins)
    
    # Calcul des descripteurs et distances
    all_desc_vec, labels = analyse_vectorial(data, class_names, references, dx, dy, n_bins)
    
    results_vec = {}
    print("\nMatrices de distances Vectorielle:")
    print(f"{'Métrique':<12} {'Intra':<12} {'Inter':<12} {'Ratio':<12}")
    print("-" * 48)
    
    for metric_name, dist_func in DIST_FUNCTIONS.items():
        n = len(all_desc_vec)
        dist_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    dist_matrix[i, j] = distance_vectorial(all_desc_vec[i], all_desc_vec[j], dist_func)
        
        intra, inter = compute_intra_inter(dist_matrix)
        ratio = inter / intra if intra > 0 else 0
        results_vec[metric_name] = ratio
        print(f"{metric_name:<12} {intra:<12.4f} {inter:<12.4f} {ratio:<12.4f}")
        
        if metric_name == 'Jeffrey':
            display_distance_matrix(dist_matrix, labels,
                                   f"Vectorielle - Jeffrey (dx={dx}, dy={dy})",
                                   "dist_matrix_Vectorial_Jeffrey.png")
    
    # =========================================================================
    # Tableau récapitulatif final (4 approches)
    # =========================================================================
    print("\n" + "=" * 60)
    print("TABLEAU RECAPITULATIF FINAL (Ratio inter/intra)")
    print("=" * 60)
    
    print(f"\n{'Approche':<12}", end="")
    for metric in DIST_FUNCTIONS.keys():
        print(f"{metric:<12}", end="")
    print()
    print("-" * 60)
    
    for name, results in [('CMA', results_cma), ('CCMA', results_ccma), 
                          ('Indexée', results_idx), ('Vectorielle', results_vec)]:
        print(f"{name:<12}", end="")
        for metric in DIST_FUNCTIONS.keys():
            print(f"{results[metric]:<12.2f}", end="")
        print()
    
    print("\n[OK] Analyse complète terminée.")
