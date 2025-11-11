gpu=$1
gopid=$2
ablation=$3
postfix=$4
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/MeetRoom/discussion --configs arguments/meeting/default.py --compres_thre 27.5 --coarse
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/MeetRoom/discussion --configs arguments/meeting/default.py --compres_thre 27.5
#wait
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/MeetRoom/trimming --configs arguments/meeting/default.py --compres_thre 27.5 --coarse
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/MeetRoom/trimming --configs arguments/meeting/default.py --compres_thre 27.5
#wait
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/MeetRoom/vrheadset --configs arguments/meeting/default.py --compres_thre 26.5 --coarse
python train_stream.py --gpuid $gpu --gopids $gopid --postfix $postfix --ablation $ablation --scene /root/dataset/MeetRoom/vrheadset --configs arguments/meeting/default.py --compres_thre 26.5
#wait

echo "Done"