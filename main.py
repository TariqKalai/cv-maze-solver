import cv2
import numpy as np
import vision

frame = cv2.imread("output.png", 1)


SCALE = 3
W, H = 210*SCALE, 297*SCALE
points =  np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
cam = cv2.VideoCapture(1)


while True :

    # ret, frame = cam.read()
    corners = vision.find_corners(frame)
    display = frame.copy()

    if corners is not None:
        cv2.polylines(display, [corners.astype(np.int32)], True, (0, 255, 0), 2)
        P = cv2.getPerspectiveTransform(corners, points)
        page = cv2.warpPerspective(frame, P, (W, H))
        cv2.imshow("warp", page)
        vision.find_maze(page)

    cv2.imshow("display", display)
    
    if cv2.waitKey(1) == 27: 
        break