import cv2
import numpy as np

frame = cv2.imread("output.png", 1)

h, w = frame.shape[:2]
gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (7, 7), 0)

cv2.imshow("gray", gray)

thres_value , frame_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

cv2.imshow("binary", frame_binary)
frame_binary = cv2.morphologyEx(frame_binary, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

cv2.imshow("render", frame_binary)

canny = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((5, 5), np.uint8), iterations=2)

cv2.imshow("canny", canny)
min_area = 0.10 * frame.shape[0] * frame.shape[1]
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

for i in best:

    center = tuple(map(int, i[0])) 
    frame = cv2.circle(frame, center, radius=2, color=(0, 0, 255), thickness=-1)


cv2.imshow("frame", frame)

cv2.waitKey(0)
cv2.destroyWindow('frame')