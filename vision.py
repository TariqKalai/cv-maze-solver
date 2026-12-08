import cv2
import numpy as np
from collections import deque


def find_corners(frame) :
    """
    Detects the 4 corners of the largest rectangular surface (e.g., the maze sheet) in a frame.

    The image is downscaled for faster processing, then analyzed using two complementary
    methods (Otsu thresholding and Canny edge detection). Contours are smoothed via convex
    hull and approximated to find the largest valid quadrilateral covering at least 10% of
    the frame area.

    Args:
        frame (np.ndarray): Input BGR image from OpenCV.

    Returns:
        np.ndarray | None: A (4, 2) float32 array containing the corner coordinates scaled back
        to the original frame dimensions in the order [top-left, top-right, bottom-right,
        bottom-left], or None if no valid quadrilateral is found.

    """

    h, w = frame.shape[:2]
    scale = 600.0 / max(h, w) # Scales the longest side of the image to 600 px while keeping the same ratio L/H
    frame_small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # Blurring the frame so details have less impact.
    gray = cv2.GaussianBlur(cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY), (7, 7), 0)

    #Otsu automatically find the median binary value from the image,
    #useful to detect in different lightnings
    thres_value , frame_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imshow("binary", frame_binary)

    #Canny to detect the all the edges on the frame
    canny = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((5, 5), np.uint8), iterations=2)


    min_area = 0.10 * frame_small.shape[0] * frame_small.shape[1]
    best, best_area = None, 0

    #2 different methods are used to ensure the best area is retrieved,
    #first binarisation and edge detection
    for mask in (frame_binary, canny):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area <= best_area:
                continue

            #convexHull smoothes out dents and notches
            hull = cv2.convexHull(c)
            approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
            if len(approx) == 4:
                best, best_area = approx, area

    if best is None:
        return None

    return order_points(best/scale)


def order_points(pts):
    """
    Orders 4 corner coordinates into a consistent clockwise layout for perspective transform.

    Uses the sum (x + y) and difference (y - x) of the coordinates to reliably identify
    each corner regardless of their initial order in the input array.

    Args:
        pts (np.ndarray): Array of 4 (x, y) coordinates, typically of shape (4, 2) or (4, 1, 2).

    Returns:
        np.ndarray: A (4, 2) float32 array ordered as [top-left, top-right, bottom-right, bottom-left].

    """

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

    """
    Extracts the maze structure :  walkable paths, and start/goal color markers from a rectified page.

    Detects green (start) and red (goal) markers in HSV color space, then isolates the maze
    walls using adaptive Gaussian thresholding. Cleans noise with morphological operations,
    crops all masks tightly to the maze bounding box, and displays a color-coded debug view.

    Args:
        page (np.ndarray): Perspective-corrected BGR image of the maze sheet.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]] | None:
            - walkable: Binary mask of navigable corridors (255 = free, 0 = wall), cropped to the maze.
            - mask_green: Binary mask of the green start marker, cropped to the maze.
            - mask_red: Binary mask of the red goal marker, cropped to the maze.
            - (x, y): Top-left offset of the cropped bounding box within `page`.
            Returns None if no maze walls are detected.
    """

    # frame into HSV to color detect
    hsv = cv2.cvtColor(page, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 70, 50), (85, 255, 255))
    # red has two ranges low and high
    red = cv2.inRange(hsv, (0, 100, 60), (12, 255, 255)) | cv2.inRange(hsv, (165, 100, 60), (180, 255, 255))

    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    walls = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    blockSize=31,  
    C=10         
)
    walls[(green > 0) | (red > 0)] = 0   # un marqueur n'est pas un mur

    H, W = walls.shape
    m = int(0.05 * min(H, W))                       # bonne marge : 5 %
    walls[:m, :] = 0; walls[-m:, :] = 0; walls[:, :m] = 0; walls[:, -m:] = 0
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    #Find all the small islands on the frame
    walls = cv2.morphologyEx(walls, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # fill small gaps in the walls
    walls = cv2.dilate(walls, np.ones((3, 3), np.uint8), iterations=1)
    #limit the area around the walls so the optimal path doesn t just go around the maze :)
    x, y, w, h = cv2.boundingRect(walls)
    walkable = cv2.bitwise_not(walls)[y:y+h, x:x+w]
    mask_green = green[y:y+h, x:x+w]
    mask_red = red[y:y+h, x:x+w]

    if walkable.size == 0:
        return None
    
    zones = np.zeros((*walkable.shape, 3), np.uint8)
    zones[walkable > 0] = (255, 200, 120)
    zones[mask_green > 0] = (0, 200, 0)
    zones[mask_red > 0] = (0, 0, 255)
    cv2.imshow("zones", zones)

    return walkable, mask_green, mask_red, (x, y)

def solve_maze(walkable, mask_green, mask_red, step=4):
    """
    Finds the shortest path through the maze from the green marker to the red marker using BFS.

    Erodes the walkable area to keep the path centered in corridors and prevent wall-jumping,
    downsamples the masks into a coarse grid for faster search, runs Breadth-First Search (BFS),
    and scales the reconstructed path back to the cropped maze coordinates.

    Args:
        walkable (np.ndarray): Binary mask of navigable corridors (255 = free, 0 = wall).
        mask_green (np.ndarray): Binary mask of the green start marker.
        mask_red (np.ndarray): Binary mask of the red goal marker.
        step (int, optional): Downsampling factor used to build the search grid. Defaults to 4.

    Returns:
        list[tuple[int, int]] | None: Ordered list of (x, y) coordinates from start to goal
        in the cropped maze coordinate space, or None if no valid path exists.
    """
    

    #dilate the walls by eroding the walkable area so the path follows 
    # the center of the corridor + to hinder jumping above walls after we setup a grid 
    walls_thick = cv2.erode(walkable, np.ones((9, 9), np.uint8))

    #simplifies the grid to ensure faster resolution of algorithme
    grid = walls_thick[::step, ::step].copy()
    green_small = mask_green[::step, ::step]
    red_small = mask_red[::step, ::step]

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

    # 4. Reconstructs the maze
    path = []
    curr = goal
    while curr is not None:
        path.append((curr[0] * step, curr[1] * step))
        curr = came_from[curr]

    return path[::-1]