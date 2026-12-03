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