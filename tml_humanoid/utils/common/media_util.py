
import os
import numpy as np
import cv2
import skvideo.io
import imageio


def _make_dir(filename):
    folder = os.path.dirname(filename)
    os.makedirs(folder, exist_ok=True)


def save_image(image, filename):
    _make_dir(filename)
    if np.max(image) < 2:
        image = np.array(image * 255)
    image = image.astype(np.uint8)
    cv2.imwrite(filename, image[..., ::-1])


def save_video(video_frames, filename, fps=10, video_format="mp4"):
    if len(video_frames) == 0:
        return False

    assert fps == int(fps), fps
    _make_dir(filename)

    skvideo.io.vwrite(
        filename,
        video_frames,
        inputdict={
            "-r": str(int(fps)),
        },
        outputdict={"-f": video_format, "-pix_fmt": "yuv420p"},
    )

    return True