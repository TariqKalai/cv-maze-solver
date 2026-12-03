import cv2
import numpy as np
import vision

frame = cv2.imread("output.png", 1)

W, H = 210*3, 297*3


points =  np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])

corners = vision.find_corners(frame)
display = frame.copy()
print( corners)
if corners is not None:
    cv2.polylines(display, [corners.astype(np.int32)], True, (0, 255, 0), 2)
    P = cv2.getPerspectiveTransform(corners, points)
    page = cv2.warpPerspective(frame, P, (W, H))
    cv2.imshow("warp", page)

cv2.waitKey(0)
cv2.destroyWindow("warp")