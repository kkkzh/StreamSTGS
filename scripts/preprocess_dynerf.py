from argparse import ArgumentParser
import sys
import os
import glob
import json
import cv2
from PIL import Image
import numpy as np
import tqdm


sys.path.append('../scene')
try:
    from neural_3D_dataset_NDC import Neural3D_NDC_Dataset
    from msth_dataset_loader import MSTH_Dataset
except:
    Neural3D_NDC_Dataset = None
    print(f"Import neural_3D_dataset_NDC Error! can not deal with n3dv and meet datasets")


# https://github.com/Synthesis-AI-Dev/fisheye-distortion
def getdistortedflow(img: np.ndarray, cam_intr: np.ndarray, dist_coeff: np.ndarray,
                     mode: str, crop_output: bool = True,
                     crop_type: str = "corner", scale: float = 2, cxoffset=None, cyoffset=None, knew=None):
    assert cam_intr.shape == (3, 3)
    assert dist_coeff.shape == (4,)

    imshape = img.shape
    if len(imshape) == 3:
        h, w, chan = imshape
    elif len(imshape) == 2:
        h, w = imshape
        chan = 1
    else:
        raise RuntimeError(f'Image has unsupported shape: {imshape}. Valid shapes: (H, W), (H, W, N)')

    imdtype = img.dtype
    dstW = int(w)
    dstH = int(h)

    # Get array of pixel co-ords
    xs = np.arange(dstW)
    ys = np.arange(dstH)

    xs = xs  # - 0.5 # + cxoffset / 2
    ys = ys  # - 0.5 # + cyoffset / 2

    xv, yv = np.meshgrid(xs, ys)
    img_pts = np.stack((xv, yv), axis=2)  # shape (H, W, 2)
    img_pts = img_pts.reshape((-1, 1, 2)).astype(np.float32)  # shape: (N, 1, 2), in undistorted image coordiante

    undistorted_px = cv2.fisheye.undistortPoints(img_pts, cam_intr, dist_coeff, None, knew)  # shape: (N, 1, 2)

    undistorted_px = undistorted_px.reshape((dstH, dstW, 2))  # Shape: (H, W, 2)
    undistorted_px = np.flip(undistorted_px, axis=2)  # flip x, y coordinates of the points as cv2 is height first

    undistorted_px[:, :, 0] = undistorted_px[:, :, 0]  # +  0.5*cyoffset #- 0.25*cyoffset #orginalx (0, 1)
    undistorted_px[:, :, 1] = undistorted_px[:, :, 1]  # +  0.5*cyoffset #- 0.25*cxoffset #orginaly (0, 1)

    undistorted_px[:, :, 0] = undistorted_px[:, :, 0] / (h - 1)  # (h-1) #orginalx (0, 1)
    undistorted_px[:, :, 1] = undistorted_px[:, :, 1] / (w - 1)  # (w-1) #orginaly (0, 1)

    undistorted_px = 2 * (undistorted_px - 0.5)  # to -1 to 1 for gridsample

    undistorted_px[:, :, 0] = undistorted_px[:, :, 0]  # orginalx (0, 1)
    undistorted_px[:, :, 1] = undistorted_px[:, :, 1]  # orginaly (0, 1)

    undistorted_px = undistorted_px[:, :, ::-1]  # yx to xy for grid sample
    return undistorted_px


if __name__ == '__main__':
    parser = ArgumentParser(description="Extract images from dynerf videos")
    parser.add_argument("--datadir", default='data/dynerf/cut_roasted_beef', type=str)
    parser.add_argument("--type", default='n3dv', type=str, help="n3dv, msth, meet, immersive")
    args = parser.parse_args()

    if args.type == 'n3dv':
        Dataset = Neural3D_NDC_Dataset
        img_wh = [2704, 2028]
        pre_downsample = 2.0
    elif args.type == 'meet':
        Dataset = Neural3D_NDC_Dataset
        img_wh = [1280, 720]
        pre_downsample = 1.0
        # rename videos
        videos = glob.glob(os.path.join(args.datadir, '*.mp4'))
        videos = sorted(videos)
        for video in videos:
            videos_full_name = video.split('/')[-1]
            videos_name = videos_full_name.split('.')[0]
            if '_' in videos_name:
                camid = videos_name.split('_')[-1]
                camid = str(camid).zfill(2)
                new_video = os.path.join(args.datadir, f'cam{camid}.mp4')
                print(new_video)
                os.rename(video, new_video)
    elif args.type == 'msth':
        Dataset = MSTH_Dataset
        img_wh = [3840, 2160]
        pre_downsample = 2.0
    elif args.type == 'immersive':
        datadir = args.datadir
        videos = glob.glob(os.path.join(args.datadir, "*.mp4"))
        videos = sorted(videos)

        # rename videos
        for video in videos:
            videos_full_name = video.split('/')[-1]
            videos_name = videos_full_name.split('.')[0]
            if '_' in videos_name:
                _, camid = videos_name.split('_')
                # camid = str(camid).zfill(2)
                camid = str(camid[2:4])
                new_video = os.path.join(args.datadir, f'cam{camid}.mp4')
                print(new_video)
                os.rename(video, new_video)

        # read camera parameters
        with open(os.path.join(args.datadir, "models.json")) as f:
            cameras = json.load(f)

        # read video
        videos = glob.glob(os.path.join(args.datadir, "cam*.mp4"))
        videos = sorted(videos)
        assert len(videos) == 46

        for camera in cameras:
            intrinsics = np.array([[camera['focal_length'], 0.0, camera['principal_point'][0]],
                                   [0.0, camera['focal_length'], camera['principal_point'][1]],
                                   [0.0, 0.0, 1.0]])
            dis_cef = np.zeros((4))
            dis_cef[:2] = np.array(camera['radial_distortion'])[:2]

            camid = camera['name'].split('_')[-1]
            camid = str(int(camid)).zfill(2)
            video_path = os.path.join(args.datadir, f'cam{camid}.mp4')
            video_images_path = video_path.split('.')[0]
            image_path = os.path.join(video_images_path, "images")
            os.makedirs(image_path, exist_ok=True)
            undistorted_image_path = os.path.join(video_images_path, "images_undist")
            os.makedirs(undistorted_image_path, exist_ok=True)
            count = 0

            # print(f"no images saved in {image_path}, extract images from video.")
            progress_bar = tqdm.tqdm(range(0, 300), desc=f"undistort cam{camid}")
            this_count = 0
            video_frames = cv2.VideoCapture(video_path)
            while video_frames.isOpened():
                ret, video_frame = video_frames.read()
                if this_count >= 300:
                    break
                if ret:
                    image_name_path = os.path.join(image_path, "%04d.png" % count)
                    if not os.path.exists(image_name_path):
                        color_frame = cv2.cvtColor(video_frame, cv2.COLOR_BGR2RGB)
                        color_frame = Image.fromarray(color_frame)
                        color_frame.save(image_name_path)

                    if this_count == 0:
                        undistorted_image_name_path = os.path.join(undistorted_image_path, "%04d.png" % count)
                        if not os.path.exists(undistorted_image_name_path):
                            h, w = video_frame.shape[:2]

                            knew = np.zeros((3, 3), dtype=np.float32)
                            knew[0, 0] = 0.36 * intrinsics[0, 0]
                            knew[1, 1] = 0.36 * intrinsics[1, 1]
                            knew[0, 2] = camera['principal_point'][0]  # cx fixed half of the width
                            knew[1, 2] = camera['principal_point'][1]  #
                            knew[2, 2] = 1.0
                            map1, map2 = cv2.fisheye.initUndistortRectifyMap(intrinsics, dis_cef, R=None, P=knew, size=(w, h), m1type=cv2.CV_32FC1)

                            undistorted_image = cv2.remap(video_frame, map1, map2, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)

                            undistorted_image = cv2.cvtColor(undistorted_image, cv2.COLOR_BGR2RGB)
                            undistorted_image = Image.fromarray(undistorted_image)
                            undistorted_image.save(undistorted_image_name_path)

                        distort_flow_path = os.path.join(args.datadir, f'cam{camid}.npy')
                        if not os.path.exists(distort_flow_path):
                            knew = np.zeros((3, 3), dtype=np.float32)
                            knew[0, 0] = 0.36 * intrinsics[0, 0]
                            knew[1, 1] = 0.36 * intrinsics[1, 1]
                            knew[0, 2] = camera['principal_point'][0]  # cx fixed half of the width
                            knew[1, 2] = camera['principal_point'][1]  #
                            knew[2, 2] = 1.0

                            distortingflow = getdistortedflow(video_frame, intrinsics, dis_cef, "linear", crop_output=False, scale=1.0, knew=knew)
                            np.save(distort_flow_path, distortingflow)

                    count += 1
                    this_count += 1
                    progress_bar.update(1)
                else:
                    break
            progress_bar.close()

        sys.exit(0)
    else:
        raise NotImplementedError
    train_dataset = Dataset(args.datadir, img_wh, "train", 1.0, pre_downsample, time_scale=1,
                                         scene_bbox_min=[-2.5, -2.0, -1.0], scene_bbox_max=[2.5, 2.0, 1.0], eval_index=0)    
    test_dataset = Dataset(args.datadir, img_wh, "test", 1.0, pre_downsample, time_scale=1,
                                        scene_bbox_min=[-2.5, -2.0, -1.0], scene_bbox_max=[2.5, 2.0, 1.0], eval_index=0)
