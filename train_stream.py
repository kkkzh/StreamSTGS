import os
import sys 
import argparse


def do_system(arg, exit=True):
    print(f"==== running: {arg}")
    err = os.system(arg)
    if err:
        print("FATAL: command failed")
        if exit:
            sys.exit(err)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--scene", type=str)
    parser.add_argument("--configs", type=str, default="default")
    parser.add_argument("--compre_config", type=str, default="gop60")
    parser.add_argument("--expname", type=str, default="")
    parser.add_argument("--postfix", type=str, default=None)
    parser.add_argument("--ablation", type=str, default=None)
    parser.add_argument("--gpuid", default=0, type=int)
    parser.add_argument("--coarse", action="store_true")
    parser.add_argument("--compres_thres", type=float, default=33.3)
    parser.add_argument("--qp", type=int, default=20)
    parser.add_argument("--gopids", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--gop", type=int, default=60)
    args = parser.parse_args()

    # source_path = f'/root/data/kzh/dataset/N3DV/hexgs/{args.scene}'
    # config_path = f'arguments/n3dv/{args.configs}.py'
    source_path = args.scene
    config_path = args.configs

    scene = args.scene.split('/')[-1]
    compression_config = f'{args.compre_config}.yaml'
    # model_path = f'/home/patrickdd/kzh/runtime/StreamGS/{scene}'
    model_path = os.path.join(args.expname, scene)
    # checkpoint_path = f'/home/patrickdd/kzh/runtime/StreamGS/{scene}/coarse'
    checkpoint_path = os.path.join(model_path, "coarse")
    gopids = " ".join([str(j) for j in args.gopids])

    if args.coarse:
        do_system(f"CUDA_VISIBLE_DEVICES={args.gpuid} python train_offset.py -s {source_path} "
                  f"--configs {config_path} "
                  f"--compre_config {compression_config} "
                  f"--checkpoint_path {checkpoint_path} "
                  f"--expname {model_path} --coarse")
    else:
        training_cmd = (f"CUDA_VISIBLE_DEVICES={args.gpuid} python train_offset.py -s {source_path} "
                        f"--configs {config_path} "
                        f"--compre_config {compression_config} "
                        f"--checkpoint_path {checkpoint_path} "
                        f"--expname {model_path} "
                        f"--postfix {args.postfix} "
                        f"--gopids {gopids} "
                        f"--compres_thres {args.compres_thres} "
                        f"--qp {args.qp} --gop {args.gop} ")
        if args.ablation is not None:
            training_cmd = training_cmd + f"--ablation {args.ablation} "
        do_system(training_cmd)

