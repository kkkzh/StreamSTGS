import os
import argparse
import sys
import json

import numpy as np
import cv2
from PIL import Image as PILImage


def calc_std_gs(frame_path_root, std_path_root, reso, frame_start=0, n_frame=300):
    os.makedirs(std_path_root, exist_ok=True)
    print(frame_path_root)
    for cam in range(0, 21):
        cam_id = 'cam' + str(cam).zfill(2)
        std_path = os.path.join(std_path_root, cam_id)

        frames = []
        for frame in range(frame_start, frame_start + n_frame):
            frame_id = str(frame).zfill(4)
            frame_path = os.path.join(frame_path_root, cam_id, 'images', frame_id + '.png')
            if os.path.exists(frame_path):
                frame = PILImage.open(frame_path).convert('RGB')
                if frame.width != reso[0] or frame.height != reso[1]:
                    downsampled_frame = frame.resize(reso)
                else:
                    downsampled_frame = frame
                frame = np.array(downsampled_frame, dtype=np.float32) / 255.
                frames.append(frame)
            # else:
            #     print(f"Not found image in {frame_path}")
            #     sys.exit(-1)

        if len(frames) == 0:
            print(f"camera {cam_id} not exists!")
            pass
        elif len(frames) > 0 and len(frames) != n_frame:
            print("load image error! The number of loaded image is unequal to n_frame")
            break
        else:
            frame = np.stack(frames, axis=0)
            std_map = frame.std(axis=0).mean(axis=-1)
            std_map_blur = (cv2.GaussianBlur(std_map, (31, 31), 0)).astype(np.float32)
            np.save(std_path + '_std.npy', std_map_blur)
            print(std_path + '_std.npy')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="", help="input path to the video")
    parser.add_argument("--type", default="n3dv", help="n3dv, meet")
    args = parser.parse_args()

    if args.type == 'n3dv':
        w, h = 2704, 2028
        downsample = 2
        calc_std = calc_std_gs
    elif args.type == 'meet':
        w, h = 1280, 720
        downsample = 1
        calc_std = calc_std_gs
    else:
        raise NotImplementedError

    target_resolution = (w // downsample, h // downsample)
    step = 30
    for i in range(0, 300, step):
        frame_start = i
        n_frames = step
        std_path = os.path.join(args.path, f'stds_2_{step}', str((i + 1) // step))
        calc_std(args.path, std_path, reso=target_resolution, frame_start=frame_start, n_frame=n_frames)
