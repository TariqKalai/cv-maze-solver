import cv2
import numpy as np
import vision

frame = cv2.imread("output.png", 1)


SCALE = 3
W, H = 210*SCALE, 297*SCALE
points =  np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
cam = cv2.VideoCapture(2)


while True :

    ret, frame = cam.read()
    # frame = cv2.imread("maze_hard-1.png")
    corners = vision.find_corners(frame)
    display = frame.copy()

    if corners is not None:
        cv2.polylines(display, [corners.astype(np.int32)], True, (0, 255, 0), 2)
        P = cv2.getPerspectiveTransform(corners, points)
        page = cv2.warpPerspective(frame, P, (W, H))

        walkable, mask_green, mask_red, (ox, oy) = vision.find_maze(page)

        if walkable is not None:
            h, w = walkable.shape
            cv2.rectangle(page, (ox, oy), (ox + w, oy + h), (255, 0, 0), 2)

            path = vision.solve_maze(walkable, mask_green, mask_red)

            if path:
                
                pts_page = np.array(path, dtype=np.float32) + np.array([ox, oy], dtype=np.float32)
                cv2.polylines(page, [pts_page.astype(np.int32)], False, (0, 255, 0), 4)


                P_inv = cv2.getPerspectiveTransform(points, corners)

                
                pts_display = cv2.perspectiveTransform(pts_page.reshape(-1, 1, 2), P_inv)

                cv2.polylines(display, [pts_display.astype(np.int32)], False, (0, 255, 0), 4)

        
        cv2.imshow("warp", page)
        

    cv2.imshow("display", display)
    
    if cv2.waitKey(1) == 27: 
        break