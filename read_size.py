import os
from argparse import ArgumentParser
import numpy as np
import ffmpeg
import subprocess
import json


def get_file_size_in_kB(file_path):
    """Return the file size in kilobytes (kB)."""
    size_in_bytes = os.path.getsize(file_path)
    # Divide by 1024 to convert from bytes to kilobytes
    size_in_kB = size_in_bytes / 1024
    return round(size_in_kB, 5)


def measure_key_frame_size(input_file):
    command = [
        'ffprobe',
        '-i', input_file,
        '-show_frames',
        '-select_streams', 'v:0',
        '-print_format', 'json',
    ]
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    if p.returncode != 0:
        print('ffprobe', out, err)
    probe = json.loads(out.decode('utf-8'))
    frames = probe['frames']
    key_frame_info = frames[0]
    pkt_size = key_frame_info['pkt_size']  # bytes
    return int(pkt_size) / 1024  # kB


if __name__ == '__main__':
    parser = ArgumentParser(description="Extract images from dynerf videos")
    parser.add_argument("--datadir", type=str, required=True)
    parser.add_argument("--postfix", type=str, default=None)
    parser.add_argument("--gop", type=int, default=60)
    parser.add_argument("--qp", default=20, type=int)
    args = parser.parse_args()
    gop_nums = 300 // args.gop + 1
    gaussian_attrs = ['_xyz', '_scaling', '_rotation', '_opacity', '_features_dc']
    mlps = ['mlp_time', 'mlp_deform', 'mlp_cov', 'mlp_opacity', 'mlp_color']
    total = []
    key_frame = []
    for i in range(1, gop_nums, 1):
        base_dir = os.path.join(args.datadir, f'gop{i}' if args.postfix is None else f'gop{i}_{args.postfix}', 'compression', 'best', 'jxl_quant_sh')
        gop_size = 0

        temporal_feats_path = os.path.join(base_dir, f'_point_feats.mp4' if args.qp == 20 else f'_point_feats_{args.qp}.mp4')
        file_size = get_file_size_in_kB(temporal_feats_path) / args.gop
        gop_size += file_size
        gop_attr_size = measure_key_frame_size(temporal_feats_path)
        for file in gaussian_attrs:
            file_path = os.path.join(base_dir, f'{file}.jxl')
            attr_file_size = get_file_size_in_kB(file_path)
            file_size = attr_file_size / args.gop
            gop_size += file_size
            gop_attr_size += attr_file_size
        key_frame.append(gop_attr_size)
        for file in mlps:
            file_path = os.path.join(base_dir, f'{file}.pth')
            file_size = get_file_size_in_kB(file_path) / args.gop
            gop_size += file_size
        compress_file_path = os.path.join(base_dir, f'compression_info.csv')
        file_size = get_file_size_in_kB(compress_file_path) / args.gop
        gop_size += file_size
        total.append(gop_size)
    print(f'Average frame size: {np.mean(np.array(total))}kB', f'Key frame size: {np.mean(np.array(key_frame)) / 1024}MB')

