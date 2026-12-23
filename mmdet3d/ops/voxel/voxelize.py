# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch
from torch import nn
from torch.autograd import Function
from torch.nn.modules.utils import _pair

from .voxel_layer import dynamic_voxelize, hard_voxelize


def hard_voxelize_sorted(points, voxel_size, coors_range, max_points, max_voxels):
    """Hard voxelisation with sort/unique, same output as the deterministic CUDA op.

    The CUDA op (voxelization_cuda.cu) finds each point's voxel by scanning every
    earlier point, which is O(N^2), and then numbers the voxels in one GPU
    thread. With 9 merged nuScenes sweeps (~270k points) that took ~280 ms per
    frame on a GTX 1650 Ti. This version sorts points by voxel instead and
    reproduces the op's ordering exactly:
      * voxels are numbered by the index of their first point; only the first
        max_voxels voxels are kept;
      * inside a voxel, points keep their input order; only the first
        max_points are kept;
      * coordinates are (x, y, z) voxel indices, computed with the same float32
        arithmetic as the op; points outside coors_range are dropped.

    Returns voxels [M, max_points, C], coors [M, 3] int32, num_points [M] int32.
    """
    device = points.device
    voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=device)
    coors_range = torch.tensor(coors_range, dtype=torch.float32, device=device)
    grid = torch.round((coors_range[3:] - coors_range[:3]) / voxel_size).long()

    coors = torch.floor((points[:, :3].float() - coors_range[:3]) / voxel_size).long()
    valid = ((coors >= 0) & (coors < grid)).all(dim=1)
    point_idx = torch.nonzero(valid, as_tuple=True)[0]
    coors = coors[point_idx]

    # Group points of the same voxel; a stable sort keeps input order inside a group.
    key = (coors[:, 0] * grid[1] + coors[:, 1]) * grid[2] + coors[:, 2]
    key, order = torch.sort(key, stable=True)
    _, group_of, counts = torch.unique_consecutive(key, return_inverse=True, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    rank_in_voxel = torch.arange(len(key), device=device) - starts[group_of]

    # Number the voxels by their first point's index, as the CUDA op does.
    first_point = point_idx[order[starts]]
    kept_groups = torch.argsort(first_point)[:max_voxels]
    num_voxels = len(kept_groups)
    voxel_of_group = torch.full((len(counts),), -1, dtype=torch.long, device=device)
    voxel_of_group[kept_groups] = torch.arange(num_voxels, device=device)

    voxel_of_point = voxel_of_group[group_of]
    keep = (voxel_of_point >= 0) & (rank_in_voxel < max_points)
    voxels = points.new_zeros((num_voxels, max_points, points.size(1)))
    voxels[voxel_of_point[keep], rank_in_voxel[keep]] = points[point_idx[order[keep]]]
    voxel_coors = coors[order[starts[kept_groups]]].int()
    num_points = counts[kept_groups].clamp(max=max_points).int()
    return voxels, voxel_coors, num_points


class _Voxelization(Function):
    @staticmethod
    def forward(
        ctx, points, voxel_size, coors_range, max_points=35, max_voxels=20000, deterministic=True
    ):
        """convert kitti points(N, >=3) to voxels.

        Args:
            points: [N, ndim] float tensor. points[:, :3] contain xyz points
                and points[:, 3:] contain other information like reflectivity
            voxel_size: [3] list/tuple or array, float. xyz, indicate voxel
                size
            coors_range: [6] list/tuple or array, float. indicate voxel
                range. format: xyzxyz, minmax
            max_points: int. indicate maximum points contained in a voxel. if
                max_points=-1, it means using dynamic_voxelize
            max_voxels: int. indicate maximum voxels this function create.
                for second, 20000 is a good choice. Users should shuffle points
                before call this function because max_voxels may drop points.
            deterministic: bool. whether to invoke the non-deterministic
                version of hard-voxelization implementations. non-deterministic
                version is considerablly fast but is not deterministic. only
                affects hard voxelization. default True. for more information
                of this argument and the implementation insights, please refer
                to the following links:
                https://github.com/open-mmlab/mmdetection3d/issues/894
                https://github.com/open-mmlab/mmdetection3d/pull/904
                it is an experimental feature and we will appreciate it if
                you could share with us the failing cases.

        Returns:
            voxels: [M, max_points, ndim] float tensor. only contain points
                    and returned when max_points != -1.
            coordinates: [M, 3] int32 tensor, always returned.
            num_points_per_voxel: [M] int32 tensor. Only returned when
                max_points != -1.
        """
        if max_points == -1 or max_voxels == -1:
            coors = points.new_zeros(size=(points.size(0), 3), dtype=torch.int)
            dynamic_voxelize(points, coors, voxel_size, coors_range, 3)
            return coors
        elif points.is_cuda and deterministic:
            return hard_voxelize_sorted(points, voxel_size, coors_range, max_points, max_voxels)
        else:
            voxels = points.new_zeros(size=(max_voxels, max_points, points.size(1)))
            coors = points.new_zeros(size=(max_voxels, 3), dtype=torch.int)
            num_points_per_voxel = points.new_zeros(size=(max_voxels,), dtype=torch.int)
            voxel_num = hard_voxelize(
                points,
                voxels,
                coors,
                num_points_per_voxel,
                voxel_size,
                coors_range,
                max_points,
                max_voxels,
                3,
                deterministic,
            )
            # select the valid voxels
            voxels_out = voxels[:voxel_num]
            coors_out = coors[:voxel_num]
            num_points_per_voxel_out = num_points_per_voxel[:voxel_num]
            return voxels_out, coors_out, num_points_per_voxel_out


voxelization = _Voxelization.apply


class Voxelization(nn.Module):
    def __init__(
        self, voxel_size, point_cloud_range, max_num_points, max_voxels=20000, deterministic=True
    ):
        super(Voxelization, self).__init__()
        """
        Args:
            voxel_size (list): list [x, y, z] size of three dimension
            point_cloud_range (list):
                [x_min, y_min, z_min, x_max, y_max, z_max]
            max_num_points (int): max number of points per voxel
            max_voxels (tuple or int): max number of voxels in
                (training, testing) time
            deterministic: bool. whether to invoke the non-deterministic
                version of hard-voxelization implementations. non-deterministic
                version is considerablly fast but is not deterministic. only
                affects hard voxelization. default True. for more information
                of this argument and the implementation insights, please refer
                to the following links:
                https://github.com/open-mmlab/mmdetection3d/issues/894
                https://github.com/open-mmlab/mmdetection3d/pull/904
                it is an experimental feature and we will appreciate it if
                you could share with us the failing cases.
        """
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        self.max_num_points = max_num_points
        if isinstance(max_voxels, tuple):
            self.max_voxels = max_voxels
        else:
            self.max_voxels = _pair(max_voxels)
        self.deterministic = deterministic

        point_cloud_range = torch.tensor(point_cloud_range, dtype=torch.float32)
        # [0, -40, -3, 70.4, 40, 1]
        voxel_size = torch.tensor(voxel_size, dtype=torch.float32)
        grid_size = (point_cloud_range[3:] - point_cloud_range[:3]) / voxel_size
        grid_size = torch.round(grid_size).long()
        input_feat_shape = grid_size[:2]
        self.grid_size = grid_size
        # the origin shape is as [x-len, y-len, z-len]
        # [w, h, d] -> [d, h, w] removed
        self.pcd_shape = [*input_feat_shape, 1]#[::-1]

    def forward(self, input):
        """
        Args:
            input: NC points
        """
        if self.training:
            max_voxels = self.max_voxels[0]
        else:
            max_voxels = self.max_voxels[1]

        return voxelization(
            input,
            self.voxel_size,
            self.point_cloud_range,
            self.max_num_points,
            max_voxels,
            self.deterministic,
        )

    def __repr__(self):
        tmpstr = self.__class__.__name__ + "("
        tmpstr += "voxel_size=" + str(self.voxel_size)
        tmpstr += ", point_cloud_range=" + str(self.point_cloud_range)
        tmpstr += ", max_num_points=" + str(self.max_num_points)
        tmpstr += ", max_voxels=" + str(self.max_voxels)
        tmpstr += ", deterministic=" + str(self.deterministic)
        tmpstr += ")"
        return tmpstr
