import cv2
import numpy as np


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
        cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255])),
        cv2.inRange(hsv, np.array([170, 70, 50]), np.array([179, 255, 255]))
    )
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, KERNEL_OPEN)

    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    _, walkable = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    walkable = cv2.bitwise_or(walkable, mask_green)
    walkable = cv2.bitwise_or(walkable, mask_red)

    yg, xg = np.where(mask_green > 0)
    if len(xg) == 0 or np.count_nonzero(mask_red) == 0:
        return None, None, None

    start = (int(xg[0]), int(yg[0]))

    cv2.imshow("walk", walkable)
    cv2.imshow("green", mask_green)
    cv2.imshow("red", mask_red)
    return walkable, start, mask_red