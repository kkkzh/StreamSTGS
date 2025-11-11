from torch.utils.data import Dataset
from scene.cameras import Camera, Camerass
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal, focal2fov
import torch
from utils.camera_utils import loadCam
from utils.graphics_utils import focal2fov


class MultiEpochsDataLoader(torch.utils.data.DataLoader):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False
        self.batch_sampler = _RepeatSampler(self.batch_sampler)
        self._DataLoader__initialized = True
        self.iterator = super().__iter__()

    def __len__(self):
        return len(self.batch_sampler.sampler)

    def __iter__(self):
        for i in range(len(self)):
            yield next(self.iterator)


class _RepeatSampler(object):
    """ Sampler that repeats forever.
    Args:
        sampler (Sampler)
    """

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from iter(self.sampler)


class FourDGSdataset(Dataset):
    def __init__(
        self,
        dataset,
        args,
        dataset_type,
        dymask=None,
        gopid=None,
        duration=None
    ):
        self.dataset = dataset
        self.args = args
        self.dataset_type=dataset_type
        self.dymask = dymask
        self.gopid = gopid
        self.gop_length = duration
    def __getitem__(self, index):
        # breakpoint()

        if self.dataset_type == "PanopticSports":
            return self.dataset[index]
        elif self.dataset_type == "vru":
            try:
                image, pose, time, camidx_ = self.dataset[index]
                R, T, focal_x, focal_y, _, _ = pose

                if self.dymask is not None:
                    # sdid = time // 0.5 + self.gopid * 2
                    sdid = ((time + self.gopid) * self.gop_length) // 30
                    mask = self.dymask[sdid][camidx_]
                else:
                    mask = None

                width = None
                height = None
                FovX = focal2fov(focal_x, image.shape[2])
                FovY = focal2fov(focal_y, image.shape[1])
            except:
                caminfo = self.dataset[index]
                image = caminfo.image
                R = caminfo.R
                T = caminfo.T
                FovX = caminfo.FovX
                FovY = caminfo.FovY
                time = caminfo.time
                width = caminfo.width
                height = caminfo.height

            return Camera(colmap_id=index, R=R, T=T, FoVx=FovX, FoVy=FovY, image=image, gt_alpha_mask=None,
                          image_name=f"{index}", uid=index, data_device=torch.device("cuda"), time=time,
                          mask=mask, width=width, height=height)
        else:
            try:
                image, w2c, time, camidx_ = self.dataset[index]
                R,T = w2c

                if self.dymask is not None:
                    # sdid = time // 0.5 + self.gopid * 2
                    sdid = ((time + self.gopid) * self.gop_length) // 30
                    mask = self.dymask[sdid][camidx_]
                else:
                    mask = None

                width = None
                height = None
                FovX = focal2fov(self.dataset.focal[0], image.shape[2])
                FovY = focal2fov(self.dataset.focal[1], image.shape[1])
            except:
                caminfo = self.dataset[index]
                image = caminfo.image
                R = caminfo.R
                T = caminfo.T
                FovX = caminfo.FovX
                FovY = caminfo.FovY
                time = caminfo.time
                width = caminfo.width
                height = caminfo.height
    
                mask = caminfo.mask
            return Camera(colmap_id=index,R=R,T=T,FoVx=FovX,FoVy=FovY,image=image,gt_alpha_mask=None,
                              image_name=f"{index}",uid=index,data_device=torch.device("cuda"),time=time,
                              mask=mask, width=width, height=height)

    def __len__(self):
        
        return len(self.dataset)