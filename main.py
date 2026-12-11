import cv2
import numpy as np
import vision



#Camera index : change according to your peripheral.
CAMERA_INDEX = 2


# Defines the points that will serve to project the A4 sheet on the screen
SCALE = 3
W, H = 210 * SCALE, 297 * SCALE
points = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])

missed = 0
last_path = None

cam = cv2.VideoCapture(CAMERA_INDEX)
prev_time = cv2.getTickCount()
fps = 0

while True:

    ret, frame = cam.read()
    if not ret:
        break

    
    # Rotation since a phone's camera was
    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

    # frame = cv2.imread("impossible-maze.png")

    corners = vision.find_corners(frame)

    if corners is not None:

        #Affichage des contours de la feuille A4 sur la frame
        cv2.polylines(frame, [corners.astype(np.int32)], True, (0, 255, 0),2)

        #transformation de perspective
        P = cv2.getPerspectiveTransform(corners, points)
        page = cv2.warpPerspective(frame, P, (W, H))

        res = vision.find_maze(page)             
        if res is not None:
            walkable, mask_green, mask_red, (ox, oy) = res

            h, w = walkable.shape
            cv2.rectangle(page, (ox, oy), (ox + w, oy + h), (255, 0, 0), 2)

            path = vision.solve_maze(walkable, mask_green, mask_red)
            path = vision.solve_maze(walkable, mask_green, mask_red)

            if path:
                last_path = path
                missed = 0
            else:
                missed += 1
                if missed <= 10:          # tolère jusqu'à 10 frames ratées d'affilée
                    path = last_path

            if path:

                #Affichage de la solution sur la feuille en perspective
                pts_page = np.array(path, dtype=np.float32) + np.array([ox, oy], dtype=np.float32)
#               ↳decalage du path sur la feuille
                cv2.polylines(page, [pts_page.astype(np.int32)], False, (0, 255, 0), 4)

                #Affichage de la solutio²n sur la camera en temps reel
                P_inv = cv2.getPerspectiveTransform(points, corners) #Matrice inverse de transformation
                pts_frame = cv2.perspectiveTransform(pts_page.reshape(-1, 1, 2), P_inv)
                cv2.polylines(frame, [pts_frame.astype(np.int32)], False, (0, 255, 0), 4)

            

        cv2.imshow("warp", page)

    now = cv2.getTickCount()
    current = cv2.getTickFrequency() / (now - prev_time)
    prev_time = now
    fps = 0.9 * fps + 0.1 * current   # lissage pour une valeur lisible
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("frame", frame)

    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()