#!/usr/bin/env python3
"""A GoPro-shaped file of flat colours with known codes, and a check of what
the app makes of it. For the range a `.360` is read at (CLAUDE.md item 72)
and the P3 picture of a GP-Log clip (item 73).

    flat_360.py make <a real .360> <out.360> [frames a colour]
    flat_360.py check <frames a colour> <export> [<export> ...]

`make` writes two lossless HEVC Main 10 tracks of 5952 x 1920, tagged full
range and BT.709 as a GoPro file's are, every frame one flat colour whose
10-bit Y', Cb, Cr codes are the ones listed below, each colour for `frames`
frames (default 15) at 30 fps. The app opens a `.360` only with a telemetry
track and the lens geometry block of its tail, so both are taken from the
real file: its `gpmd` track, and its last bytes from the camera record
(`MINF`) on. The result says what the real file says (camera, colour
profile). Open it with stabilization off.

`check` reads exports of that file made WITHOUT a LUT and prints, for the
frame in the middle of each colour, the picture's R'G'B' (from the file's
Y'CbCr at video range, Rec.709; 10-bit codes) beside the exact Rec.709
conversion of the source codes read as full range and as video range, and
the worst distance from each reading. A `.360` is full range.

Needs numpy, and an ffmpeg with libx265.
"""
import os
import subprocess
import sys

import numpy as np

W, H = 5952, 1920
# Greys at the ends of both ranges, then GP-Log codes (R, G, B): greys and colours, six of them
# outside Rec.709 under GoPro's own rendering of GP-Log.
GREYS = [(1023, 512, 512), (940, 512, 512), (64, 512, 512), (4, 512, 512)]
RGB = [(0.50, 0.50, 0.50), (0.72, 0.72, 0.72), (0.95, 0.30, 0.20), (0.25, 0.90, 0.30), (0.20, 0.30, 0.95),
       (0.90, 0.85, 0.20), (0.30, 0.75, 0.80), (0.85, 0.30, 0.80), (0.62, 0.55, 0.50), (0.10, 0.10, 0.10)]


def ycbcr(r, g, b):
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (round(1023 * y), round(512 + 1023 * (b - y) / 1.8556), round(512 + 1023 * (r - y) / 1.5748))


COLOURS = GREYS + [ycbcr(*c) for c in RGB]


def rgb_of(y, cb, cr, full):
    """R'G'B' (0 to 1, clipped) of 10-bit Y'CbCr codes read as full or as video range, Rec.709."""
    if full:
        yn, pb, pr = y / 1023.0, (cb - 512) / 1023.0, (cr - 512) / 1023.0
    else:
        yn, pb, pr = (y - 64) / 876.0, (cb - 512) / 896.0, (cr - 512) / 896.0
    return np.clip([yn + 1.5748 * pr, yn - 0.1873 * pb - 0.4681 * pr, yn + 1.8556 * pb], 0.0, 1.0)


def make(real, out, n):
    video = out + ".video.mp4"
    encode = ["ffmpeg", "-v", "error", "-y",
              "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", "%dx%d" % (W, H), "-r", "30",
              "-color_range", "pc", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-i", "-",
              "-map", "0:v", "-map", "0:v", "-c:v", "libx265", "-preset", "ultrafast",
              "-x265-params", "lossless=1:range=full:colorprim=bt709:transfer=bt709:colormatrix=bt709:log-level=error",
              "-pix_fmt", "yuv420p10le", "-color_range", "pc", "-colorspace", "bt709", "-tag:v", "hvc1", "-f", "mp4", video]
    p = subprocess.Popen(encode, stdin=subprocess.PIPE)
    for (y, cb, cr) in COLOURS:
        frame = np.concatenate([np.full(W * H, y, "<u2"), np.full(W * H // 4, cb, "<u2"), np.full(W * H // 4, cr, "<u2")]).tobytes()
        for _ in range(n):
            p.stdin.write(frame)
    p.stdin.close()
    if p.wait() != 0:
        sys.exit("the encode failed")
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_tag_string", "-of", "csv=p=0", real],
                             capture_output=True, text=True).stdout.splitlines()
    telemetry = next(line.split(",")[0] for line in streams if line.strip().endswith("gpmd"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "mp4", "-i", video, "-t", "%g" % (len(COLOURS) * n / 30.0), "-i", real,
                    "-map", "0:0", "-map", "0:1", "-map", "1:%s" % telemetry, "-c", "copy", "-copy_unknown", "-tag:d", "gpmd",
                    "-f", "mp4", out], check=True)
    os.remove(video)
    with open(real, "rb") as f:
        f.seek(max(0, os.path.getsize(real) - (2 << 20)))
        tail = f.read()
    at = tail.find(b"MINF")
    if at < 8 or tail.find(b"GEOC") < at:
        sys.exit("no camera record ahead of the lens geometry block in the real file's last two megabytes")
    with open(out, "ab") as f:
        f.write(tail[at - 8:])
    print("%d colours, %d frames each: %s" % (len(COLOURS), n, out))


def check(n, paths):
    for path in paths:
        size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,pix_fmt",
                               "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip().split(",")
        w, h = int(size[0]), int(size[1])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"],
                             capture_output=True).stdout
        d = np.frombuffer(raw, "<u2")
        frame = w * h * 3 // 2
        print("%s (%s, %d x %d, %d frames)" % (os.path.basename(path), size[2], w, h, len(d) // frame))
        worst = {True: 0.0, False: 0.0}
        for k, c in enumerate(COLOURS):
            i = n // 2 + n * k
            if (i + 1) * frame > len(d):
                break
            fr = d[i * frame:(i + 1) * frame]
            y = fr[:w * h].reshape(h, w)
            cb = fr[w * h:w * h + w * h // 4].reshape(h // 2, w // 2)
            cr = fr[w * h + w * h // 4:].reshape(h // 2, w // 2)
            # The middle of the left eye.
            cy, cx = h // 2, w // 4
            mean = (y[cy - 48:cy + 48, cx - 48:cx + 48].mean(), cb[cy // 2 - 24:cy // 2 + 24, cx // 2 - 24:cx // 2 + 24].mean(),
                    cr[cy // 2 - 24:cy // 2 + 24, cx // 2 - 24:cx // 2 + 24].mean())
            got = rgb_of(*mean, False) * 1023
            full, video = rgb_of(*c, True) * 1023, rgb_of(*c, False) * 1023
            worst[True] = max(worst[True], np.abs(got - full).max())
            worst[False] = max(worst[False], np.abs(got - video).max())
            print("  %-16s picture %6.1f %6.1f %6.1f   full range %6.1f %6.1f %6.1f   video range %6.1f %6.1f %6.1f" % (
                (str(c),) + tuple(got) + tuple(full) + tuple(video)))
        print("  worst distance: %.2f from the full-range reading, %.2f from the video-range reading (10-bit codes)" % (worst[True], worst[False]))


def main():
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "make":
        make(a[1], a[2], int(a[3]) if len(a) > 3 else 15)
    elif len(a) >= 3 and a[0] == "check":
        check(int(a[1]), a[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
