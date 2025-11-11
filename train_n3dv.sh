gpu=$1
gopid=$2
ablation=$3
postfix=$4
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/coffee_martini --expname /root/runtime/StreamSTGS --configs arguments/n3dv/coffee_martini.py --compres_thre 28 --coarse

python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/coffee_martini --expname /root/runtime/StreamSTGS --configs arguments/n3dv/coffee_martini.py --compres_thre 28
#wait
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/cook_spinach --expname /root/runtime/StreamSTGS --configs arguments/n3dv/default.py --compres_thre 32.5 --coarse

python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/cook_spinach --expname /root/runtime/StreamSTGS --configs arguments/n3dv/default.py --compres_thre 32.5
#wait
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/cut_roasted_beef --expname /root/runtime/StreamSTGS --configs arguments/n3dv/default.py --compres_thre 32.5 --coarse

python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/cut_roasted_beef --expname /root/runtime/StreamSTGS --configs arguments/n3dv/default.py --compres_thre 32.5
#wait
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/flame_salmon --expname /root/runtime/StreamSTGS --configs arguments/n3dv/flame_salmon.py --compres_thre 28.5 --coarse

python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/flame_salmon --expname /root/runtime/StreamSTGS --configs arguments/n3dv/flame_salmon.py --compres_thre 28.5
#wait
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/flame_steak --expname /root/runtime/StreamSTGS --configs arguments/n3dv/default.py --compres_thre 33 --coarse

python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/flame_steak --expname /root/runtime/StreamSTGS --configs arguments/n3dv/default.py --compres_thre 33
#wait
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/sear_steak --expname /root/runtime/StreamSTGS --configs arguments/n3dv/default.py --compres_thre 33 --coarse

python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/N3DV/sear_steak --expname /root/runtime/StreamSTGS --configs arguments/n3dv/default.py --compres_thre 33
#wait
echo "Done"