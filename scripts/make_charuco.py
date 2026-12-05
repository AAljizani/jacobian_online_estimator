#!/usr/bin/env python3

# Copyright 2026 Abdullah Aljizani
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.


# Makes the ChArUco camera calibration board as a PDF to print on US letter paper.
# Board: 9 x 7 squares, 25 mm squares, 18 mm markers, DICT_5X5_100.
# The arm markers use DICT_4X4_50, so the board's markers can never be mistaken for them.
#
# Print it at 100% ("actual size"), never "fit to page". Then check the 100 mm bar
# and one square (25 mm) with calipers before using it. Glue it flat to something rigid.
#
# Usage: /usr/bin/python3 scripts/make_charuco.py charuco_9x7.pdf

import sys

import cv2
import numpy as np
from PIL import Image

SQUARES_X, SQUARES_Y = 9, 7
SQUARE_MM, MARKER_MM = 25.0, 18.0
DPI = 600
PAGE_MM = (279.4, 215.9)  # letter, landscape


def mm_to_px(mm):
    return int(round(mm / 25.4 * DPI))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'charuco_9x7.pdf'
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard_create(SQUARES_X, SQUARES_Y, SQUARE_MM / 1000,
                                          MARKER_MM / 1000, aruco)
    bw, bh = mm_to_px(SQUARES_X * SQUARE_MM), mm_to_px(SQUARES_Y * SQUARE_MM)
    img = board.draw((bw, bh), marginSize=0, borderBits=1)

    pw, ph = mm_to_px(PAGE_MM[0]), mm_to_px(PAGE_MM[1])
    page = np.full((ph, pw), 255, dtype=np.uint8)
    x0, y0 = (pw - bw) // 2, (ph - bh) // 2
    page[y0:y0 + bh, x0:x0 + bw] = img

    # 100 mm check bar under the board, with end ticks
    bar_y = y0 + bh + mm_to_px(6)
    bar_x0 = (pw - mm_to_px(100)) // 2
    bar_x1 = bar_x0 + mm_to_px(100)
    cv2.rectangle(page, (bar_x0, bar_y), (bar_x1, bar_y + mm_to_px(1)), 0, -1)
    for x in (bar_x0, bar_x1):
        cv2.rectangle(page, (x - mm_to_px(0.3), bar_y - mm_to_px(2)),
                      (x + mm_to_px(0.3), bar_y + mm_to_px(3)), 0, -1)
    label = (f'ChArUco {SQUARES_X}x{SQUARES_Y}, square {SQUARE_MM:g} mm, marker {MARKER_MM:g} mm, '
             'DICT_5X5_100. Bar = 100 mm. Print at 100%.')
    cv2.putText(page, label, (x0, y0 - mm_to_px(4)), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 0, 4)

    Image.fromarray(page).save(out, resolution=DPI)
    print(f'saved {out}: board {SQUARES_X * SQUARE_MM:g} x {SQUARES_Y * SQUARE_MM:g} mm '
          f'on a {PAGE_MM[0]} x {PAGE_MM[1]} mm page')


if __name__ == '__main__':
    main()
