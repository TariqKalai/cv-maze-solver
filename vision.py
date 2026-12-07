import cv2
import numpy as np
from collections import deque


def find_corners(frame) :
    h, w = frame.shape[:2]
    scale = 600.0 / max(h, w)
    frame_small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    gray = cv2.GaussianBlur(cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY), (7, 7), 0)


    thres_value , frame_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    frame_binary = cv2.morphologyEx(frame_binary, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    

    canny = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((5, 5), np.uint8), iterations=2)

    min_area = 0.10 * frame_small.shape[0] * frame_small.shape[1]
    best, best_area = None, 0

    for mask in (frame_binary, canny):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area <= best_area:
                continue
            hull = cv2.convexHull(c)
            approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
            if len(approx) == 4:
                best, best_area = approx, area
    if best is None:
        return None

    return order_points(best/scale)


def order_points(pts):

    pts = pts.reshape(4, 2)

    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    
    return rect


def find_maze(page):
    hsv = cv2.cvtColor(page, cv2.COLOR_BGR2HSV)
    KERNEL_OPEN = np.ones((7, 7), np.uint8)

    mask_green = cv2.inRange(hsv, np.array([35, 70, 50]), np.array([85, 255, 255]))
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, KERNEL_OPEN)

    mask_red = cv2.bitwise_or(
    cv2.inRange(hsv, np.array([0, 40, 35]), np.array([15, 255, 255])),
    cv2.inRange(hsv, np.array([165, 40, 35]), np.array([179, 255, 255]))
)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, KERNEL_OPEN)

    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    _, walkable = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    walkable = cv2.bitwise_or(walkable, mask_green)

    cv2.imshow("green", mask_green)
    cv2.imshow("red", mask_red)
    walkable = cv2.bitwise_or(walkable, mask_red)

    return  crop_to_maze(walkable, mask_green, mask_red)
def crop_to_maze(walkable, mask_green, mask_red):
    H, W = walkable.shape
    walls = cv2.bitwise_not(walkable)

    # 1. On ignore une marge sur les bords de la feuille
    valid = np.zeros_like(walls)
    valid[10:H-10, 10:W-10] = 255

    all_parts = cv2.bitwise_or(walls, mask_green)
    all_parts = cv2.bitwise_or(all_parts, mask_red)
    all_parts = cv2.bitwise_and(all_parts, valid)

    # 2. On cherche tous les éléments blancs et on efface les trop petits (miettes / bruit)
    contours, _ = cv2.findContours(all_parts, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) < 100:  # Seuil à ajuster selon la résolution de ta cam
            cv2.drawContours(all_parts, [c], -1, 0, -1)

    # 3. Boîte englobante sur ce qu'il reste de propre
    pts = cv2.findNonZero(all_parts)
    if pts is None:
        return walkable, mask_green, mask_red, (0, 0)

    cv2.imshow("walkable", walkable)
    x, y, w, h = cv2.boundingRect(pts)
    return (
        walkable[y:y+h, x:x+w],
        mask_green[y:y+h, x:x+w],
        mask_red[y:y+h, x:x+w],
        (x, y)
    )


def solve_maze(walkable, mask_green, mask_red, step=4):
    walls_thick = cv2.erode(walkable, np.ones((9, 9), np.uint8))

    grid = walls_thick[::step, ::step].copy()
    green_small = mask_green[::step, ::step]
    red_small = mask_red[::step, ::step]

    # Ferme hermétiquement les 4 bords extérieurs pour empêcher de contourner le labyrinthe
    grid[0, :] = 0
    grid[-1, :] = 0
    grid[:, 0] = 0
    grid[:, -1] = 0

    yg, xg = np.where(green_small > 0)
    if len(xg) == 0 or np.count_nonzero(red_small) == 0:
        return None

    start = (int(xg[0]), int(yg[0]))
    h, w = grid.shape


    queue = deque([start])
    came_from = {start: None}
    goal = None

    while queue:
        x, y = queue.popleft()

        if red_small[y, x] > 0:
            goal = (x, y)
            break

        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] > 0 and (nx, ny) not in came_from:
                came_from[(nx, ny)] = (x, y)
                queue.append((nx, ny))

    if goal is None:
        return None

    # 4. Reconstruire le chemin et remettre à l'échelle du labyrinthe
    path = []
    curr = goal
    while curr is not None:
        path.append((curr[0] * step, curr[1] * step))
        curr = came_from[curr]

    return path[::-1]