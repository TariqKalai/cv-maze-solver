import cv2
import numpy as np

def filtrer_couleurs(image_path):
    # 1. Charger l'image
    img = cv2.imread(image_path)
    if img is None:
        print("Erreur : impossible de charger l'image.")
        return

    # 2. Convertir en HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 3. Masques pour le VERT, le ROUGE et le BLANC
    mask_vert = cv2.inRange(hsv, (35, 70, 50), (85, 255, 255))
    mask_rouge = cv2.inRange(hsv, (0, 100, 60), (12, 255, 255)) | cv2.inRange(hsv, (165, 100, 60), (180, 255, 255))
    mask_blanc = cv2.inRange(hsv, (0, 0, 180), (180, 60, 255))

    # 4. Combiner les 3 masques
    mask_garder = mask_vert | mask_rouge | mask_blanc

    # 5. Créer l'image de sortie noire et copier uniquement les pixels conservés
    resultat = np.zeros_like(img)
    resultat[mask_garder > 0] = img[mask_garder > 0]

    # 6. Enregistrer et écraser l'image d'origine
    cv2.imwrite(image_path, resultat)
    print(f"Image sauvegardée et écrasée : {image_path}")

    return resultat

# Exemple d'utilisation
filtrer_couleurs("impossible-maze.png")