import os
from argparse import ArgumentParser
import numpy as np
import cv2


if __name__ == '__main__':
    parser = ArgumentParser(description="")
    parser.add_argument("--datadir", default='/home/kzh/3DGS/Work2-results/Ours/sd_gs_mesh/coffee_martini/estim01_sdfnorm02_all_1_1/vr-results/image', type=str)
    parser.add_argument("--postfix", type=str, default=None)
    parser.add_argument("--qp", default=90, type=int)
    args = parser.parse_args()

    # dirs = ['16', '20', '24', '28', '32']
    # dirs = ['gt']
    # dirs = os.listdir(args.datadir)
    #
    # for direction in dirs:
    #     dir_path = os.path.join(args.datadir, str(direction))
    #     images = os.listdir(dir_path)
    #     for image in images:
    #         image_path = os.path.join(dir_path, image)
    #         img = cv2.imread(image_path)
    #         save_path = os.path.join(dir_path, 'comp_'+image)
    #         cv2.imwrite(save_path, img, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    images = os.listdir(args.datadir)
    for image in images:
        if image.split('.')[-1] != 'png':
            continue
        image_path = os.path.join(args.datadir, image)
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        h, w = img.shape[:2]
        left = img[:, :w//2]
        save_path = os.path.join(args.datadir, 'single_'+image)
        cv2.imwrite(save_path, left, [cv2.IMWRITE_PNG_COMPRESSION, 0])

