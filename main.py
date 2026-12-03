import cv2
import numpy as np
import vision

frame = cv2.imread("output.png", 1)



corners = vision.find_corners(frame)

for i in corners:

    center = tuple(map(int, i[0])) 
    frame = cv2.circle(frame, center, radius=2, color=(0, 0, 255), thickness=-1)

cv2.imshow("frame", frame)

cv2.waitKey(0)
cv2.destroyWindow('frame')