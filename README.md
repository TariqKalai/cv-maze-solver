# Real-Time Maze Solver

Maze detection and path finding with OpenCV, running on a live camera feed.

Project for the Computer Vision course (4eoti40), ECAM Brussels Engineering School, academic year 2026-2027.

Author: KALAI Tariq [23047]

Demo video: https://youtu.be/qYh1cs8OUcM

## Description

A maze printed on an A4 sheet is filmed by a camera. The program:

1. locates the sheet and corrects its perspective,
2. extracts the maze walls, the green start marker and the red goal marker,
3. computes a shortest path from start to goal with a breadth-first search (BFS),
4. draws the path on the live camera image.

## Requirements

- Python 3
- A webcam (or any camera readable by OpenCV)
- Python packages:
  - `opencv-python`
  - `numpy`

## Installation

```bash
git clone https://github.com/TariqKalai/cv-maze-solver.git
cd cv-maze-solver
pip install opencv-python numpy
```

## Usage

```bash
python main.py
```

### Camera settings (in `main.py`)

**Camera index.** The index of a camera depends on the computer. If the window stays black or the wrong camera opens, change the `CAMERA_INDEX` constant at the top of `main.py` and try the next values (0, 1, 2, ...).

- the built-in webcam is often `0`,
- an external webcam or a second camera is often `1`,
- a phone used as a camera (for example with DroidCam) usually comes after the webcams: it was `2` on the author's machine, where the laptop webcam was `1`.

**Image rotation.** The author filmed with a phone, whose image arrives rotated, so `main.py` contains the line `frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)`. With a regular webcam, remove or comment out this line, otherwise the image is sideways and the sheet is not detected correctly.

**Controls.** Two windows open: `frame` (live image with the path) and `warp` (rectified sheet). Press `Esc` to quit.

Setup of the maze sheet:

- Print the maze on a **portrait A4** sheet.
- Mark the **start in green** and the **goal in red**.
- Draw the two coloured markers **inside the maze**, not outside it. The maze area is found as the bounding box of everything that is not white, so a marker drawn outside the walls enlarges this area and the path can go around the maze instead of through it.
- Film the whole sheet with good, even lighting (lighting is the main limitation of the program).

## Results

Examples of mazes solved on the live camera feed (green line: computed path).

| Easy | Medium | Hard | Really hard |
|------|--------|------|-------------|
| ![Easy maze solved](results/easy_solved.png) | ![Medium maze solved](results/medium_solved.png) | ![Hard maze solved](results/hard_solved.png) | ![Really hard maze solved](results/really_hard_solved.png) |

The frame rate is between about 20 and 34 FPS depending on the maze.

## Test mazes

The empty mazes used for the tests are in the `levels/` folder, ready to print on a portrait A4 sheet:

- [`levels/maze_easy.png`](levels/maze_easy.png)
- [`levels/maze_medium.png`](levels/maze_medium.png)
- [`levels/maze_hard.png`](levels/maze_hard.png)
- [`levels/maze_really_hard.png`](levels/maze_really_hard.png)

## Project structure

| File | Role |
|------|------|
| `main.py` | Camera capture, display, FPS counter |
| `vision.py` | All the image processing |

Main functions of `vision.py` (each one has a docstring):

- `find_corners`: detects the four corners of the sheet (Otsu + Canny, largest valid quadrilateral)
- `order_points`: orders the corners (top-left, top-right, bottom-right, bottom-left)
- `find_maze`: perspective correction, wall extraction (adaptive threshold) and marker detection (HSV)
- `solve_maze`: BFS on the simplified walkable grid, then projection of the path onto the camera image

## How it works

1. **Sheet detection**: Otsu threshold and Canny edges, the largest quadrilateral is kept as the sheet.
2. **Perspective correction**: the sheet is warped to a front view (630 x 891 px, A4 at 3 px/mm).
3. **Segmentation**: green and red markers with HSV masks, walls with an adaptive threshold.
4. **Path finding**: BFS on the simplified walkable grid, from the green marker to the red one.
5. **Overlay**: the path is projected back onto the camera image with the inverse transformation.

If the search fails on a frame, the previous path is reused for up to 10 frames to avoid flickering.

## Known limitations

- Strong lighting differences can prevent parts of the maze from being detected.
- Marker colours use fixed HSV ranges: they may not be detected if the sheet is far or poorly lit.
- Corner ordering can become ambiguous when the sheet is rotated by about 45 degrees.
- The warp assumes a portrait A4 sheet.
- Filter sizes are fixed, so results depend on wall thickness and corridor width.
- The path is shortest on the sampled grid only.
- The overlay can jitter slightly since corners are recomputed on every frame.

See the report for the full discussion and the further work.

## Use of generative AI

The project was designed, implemented, tuned and tested by the author. The pipeline (sheet detection, perspective correction, wall and marker segmentation, path finding, overlay), the four main functions of `vision.py`, `main.py`, the choice of parameters and all the experiments are the author's work.

Generative AI was used as a support tool, mostly like a search engine or a writing assistant:

- **Gemini ("Hydrogen")**: answers to specific questions about OpenCV and algorithms (ordering the corners, HSV ranges for red and green, which path-finding algorithm to use, why a dense maze failed). The answers were adapted and tested by the author, who for instance chose BFS even though A* was recommended first.
- **Claude (claude-sonnet-5-5)**: help with the report (structure, drafting, Typst layout) and the FPS counter.

The versions, the prompts, what was changed and a discussion of the limits of these tools are in Appendices A and B of the report.

## References

- OpenCV documentation: https://docs.opencv.org/4.13.0/
- ECAM, Computer Vision course (4eoti40): the code of the lab sessions was reused and adapted.