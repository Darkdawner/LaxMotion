from torch.utils.data.dataset import Dataset
import os
import numpy as np
import random
import torch
import copy
from os.path import join as pjoin
from tqdm import tqdm


class Datasets(Dataset):
    def __init__(self, cfg, mode = 'train'):

        self.mode = mode

        if mode == 'train':
            with open(cfg.train_txt, 'r') as f:
                self.data_selected = f.readlines()
            self.data_selected = [line.strip() for line in self.data_selected]

            self.augment = True
        else:
            with open(cfg.test_txt, 'r') as f:
                self.data_selected = f.readlines()
            self.data_selected = [line.strip() for line in self.data_selected]

            self.augment = False


        self.n_frame_pre = cfg.n_frame_pre
        self.pointer = 0
        self.max_length = 20
        self.window_size = 64

        self.joint_num = cfg.joint_num

        self.text_file_path = cfg.text_file_path
        self.dataset_file_path = cfg.dataset_file_path

        self.skeleton = [[0,1], [0,2], [0,3], [1,4], [2,5],[3,6],[4,7],\
                         [5,8],[6,9],[7,10],[8,11],[9,12],[9,13],[9,14],\
                        [12,15],[13,16],[14,17],[16,18],[17,19],[18,20],[19,21]]

        self.motion_2D_mean = np.load(os.path.join(os.path.dirname(__file__), mean_motion_2D_max_norm_new.npy'))
        self.motion_2D_std = np.load(os.path.join(os.path.dirname(__file__), std_motion_2D_max_norm_new.npy'))
        self.trajectory_3D_mean = np.load(os.path.join(os.path.dirname(__file__), mean_trajectory_3D_new.npy'))
        self.trajectory_3D_std = np.load(os.path.join(os.path.dirname(__file__), std_trajectory_3D_new.npy'))

        self.motion_3D_mean = np.load(os.path.join(os.path.dirname(__file__), mean_motion_3D_vec_new.npy'))
        self.motion_3D_std = np.load(os.path.join(os.path.dirname(__file__), std_motion_3D_vec_new.npy'))

        # self.motion_2D_input_mean = np.load('/Datasets/motion-diffuse/weakly_supervised/new_base/baseline_2D_Pose_Distribuitior/mean_motion_2D_input.npy'))
        # self.motion_2D_input_std = np.load('/Datasets/motion-diffuse/weakly_supervised/new_base/baseline_2D_Pose_Distribuitior/std_motion_2D_input.npy'))

        self.data = []
        self.lengths = []
        for data in tqdm(self.data_selected, desc='Loading dataset'):
            try:
                motion = np.load(os.path.join(self.dataset_file_path, data + '.npy')))
                if motion.shape[0] < self.window_size:
                    continue
                self.lengths.append(motion.shape[0] - self.window_size)
                self.data.append(motion)
            except Exception as e:
                # Some motion may not exist in KIT dataset
                print(e)
                pass
        self.cumsum = np.cumsum([0] + self.lengths)

        
        # self.mean = mean
        # self.std = std
        print("Total number of motions {}, snippets {}".format(len(self.data), self.cumsum[-1]))

    def __len__(self):
        return self.cumsum[-1]
    

    

    def __getitem__(self, index):

        if index != 0:
            motion_id = np.searchsorted(self.cumsum, index) - 1
            idx = index - self.cumsum[motion_id] - 1
        else:
            motion_id = 0
            idx = 0
        motion_3D = self.data[motion_id][idx:idx + self.window_size]



        if self.augment:
            # pass
            # 随机旋转
            theta = np.random.uniform(0, np.pi) # do not rotate !!! from left -> right will be changed
            motion_3D = self.random_rotate_around_y(motion_3D, theta)
            theta_x = np.random.uniform(0, np.pi/4)
            motion_3D = self.random_rotate_around_x(motion_3D, theta_x)
        motion_3D = motion_3D - motion_3D[0:1, 0:1, :]  # 将第一个点作为原点


        trajectory_3D = copy.deepcopy(motion_3D[:, 0:1, :])  # 只取第一个点作为轨迹
        trajectory_3D[1:] = trajectory_3D[1:] - trajectory_3D[:-1] # 计算轨迹

        # motion_2D,_,_ = self.xyz2vec2D(motion_3D, self.skeleton, max_normalize=True)
        motion_2D = self.xyz2vec2D_weakly(motion_3D, self.skeleton, max_normalize=True)

        mask = np.ones_like(motion_2D, dtype=np.float32)
        mask_traj = np.ones_like(trajectory_3D, dtype=np.float32)

        # if motion_2D.shape[0] < self.n_frame_pre:
        #     m_len = motion_2D.shape[0] // 4 * 4
        #     motion_2D = motion_2D[:m_len]
        #     mask = mask[:m_len]
        #     trajectory_3D = trajectory_3D[:m_len]
        #     mask_traj = mask_traj[:m_len]
        #     padding = np.zeros((self.n_frame_pre - motion_2D.shape[0], motion_2D.shape[1], motion_2D.shape[2]))
        #     motion_2D = np.concatenate((motion_2D, padding), axis=0)
        #     mask = np.concatenate((mask, padding), axis=0)
        #     trajectory_3D_padding = np.zeros((self.n_frame_pre - trajectory_3D.shape[0], trajectory_3D.shape[1], trajectory_3D.shape[2]))
        #     trajectory_3D = np.concatenate((trajectory_3D, trajectory_3D_padding), axis=0)
        #     mask_traj = np.concatenate((mask_traj, trajectory_3D_padding), axis=0)
        #     motion_3D_padding = np.zeros((self.n_frame_pre - motion_3D.shape[0], motion_3D.shape[1], motion_3D.shape[2]))
        #     motion_3D = np.concatenate((motion_3D, motion_3D_padding), axis=0)
        # else:
        #     # start_idx = random.randint(0, motion_2D.shape[0] - self.n_frame_pre)
        #     start_idx = 0
        #     m_len = self.n_frame_pre
        #     motion_2D = motion_2D[start_idx:start_idx + self.n_frame_pre]
        #     mask = mask[start_idx:start_idx + self.n_frame_pre]
        #     trajectory_3D = trajectory_3D[start_idx:start_idx + self.n_frame_pre]
        #     mask_traj = mask_traj[start_idx:start_idx + self.n_frame_pre]
        #     motion_3D = motion_3D[start_idx:start_idx + self.n_frame_pre]

        motion_2D = motion_2D.reshape(self.window_size, -1)
        mask = mask.reshape(self.window_size, -1)
        trajectory_3D = trajectory_3D.reshape(self.window_size, -1)
        mask_traj = mask_traj.reshape(self.window_size, -1)

        # # Normalize motion_2D and trajectory_3D
        # motion_2D = (motion_2D - self.motion_2D_mean) / (self.motion_2D_std + 1e-8)
        trajectory_3D = (trajectory_3D - self.trajectory_3D_mean) / (self.trajectory_3D_std + 1e-8)

        motion_2D = torch.from_numpy(motion_2D).float()
        mask = torch.from_numpy(mask).float()
        trajectory_3D = torch.from_numpy(trajectory_3D).float()
        mask_traj = torch.from_numpy(mask_traj).float()
        motion_2D_mean = torch.from_numpy(self.motion_2D_mean).float()
        motion_2D_std = torch.from_numpy(self.motion_2D_std).float()
        trajectory_3D_mean = torch.from_numpy(self.trajectory_3D_mean).float()
        trajectory_3D_std = torch.from_numpy(self.trajectory_3D_std).float()
        motion_3D_mean = torch.from_numpy(self.motion_3D_mean).float()
        motion_3D_std = torch.from_numpy(self.motion_3D_std).float()

        # motion_2D_input_mean = torch.from_numpy(self.motion_2D_input_mean).float()
        # motion_2D_input_std = torch.from_numpy(self.motion_2D_input_std).float()


        meta_data = {
            # 'text': text,
            'motion_2D': motion_2D,
            'mask': mask,
            'trajectory_3D': trajectory_3D,
            'mask_traj': mask_traj,
            'motion_2D_mean': motion_2D_mean,
            'motion_2D_std': motion_2D_std,
            'trajectory_3D_mean': trajectory_3D_mean,
            'trajectory_3D_std': trajectory_3D_std,
            'motion_3D': motion_3D,
            'motion_3D_mean': motion_3D_mean,
            'motion_3D_std': motion_3D_std,
            # 'motion_2D_input_mean': motion_2D_input_mean,
            # 'motion_2D_input_std': motion_2D_input_std,
            # 'm_len': m_len,
            # 'name': key
        }

        return meta_data

    
    def random_rotate_around_y(self, motion, theta):
        """
        将 motion 序列绕 y 轴进行随机旋转。
        
        参数:
            motion: numpy 数组，形状为 (T, 22, 3)，表示 T 帧，每帧 22 个点，每个点 3 个坐标 (x, y, z)。
        
        返回:
            旋转后的 motion 序列。
        """
        T, N, _ = motion.shape
        
        
        # 构造绕 y 轴的旋转矩阵
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        rotation_matrix = np.array([
            [cos_theta, 0, sin_theta],
            [0, 1, 0],
            [-sin_theta, 0, cos_theta]
        ])
        
        # 将 motion 序列 reshape 为 (T*N, 3)，方便批量矩阵乘法
        motion_reshaped = motion.reshape(-1, 3)
        
        # 应用旋转矩阵
        rotated_motion = np.dot(motion_reshaped, rotation_matrix.T)
        
        # 恢复原始形状 (T, N, 3)
        rotated_motion = rotated_motion.reshape(T, N, 3)
        
        return rotated_motion
    

    def random_rotate_around_z(self, motion, theta):
        """
        将 motion 序列绕 z 轴进行随机旋转。
        
        参数:
            motion: numpy 数组，形状为 (T, 22, 3)，表示 T 帧，每帧 22 个点，每个点 3 个坐标 (x, y, z)。
        
        返回:
            旋转后的 motion 序列。
        """
        T, N, _ = motion.shape
        
        
        # 构造绕 z 轴的旋转矩阵
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        rotation_matrix = np.array([
            [cos_theta, -sin_theta, 0],
            [sin_theta, cos_theta, 0],
            [0, 0, 1]
        ])
        
        # 将 motion 序列 reshape 为 (T*N, 3)，方便批量矩阵乘法
        motion_reshaped = motion.reshape(-1, 3)
        
        # 应用旋转矩阵
        rotated_motion = np.dot(motion_reshaped, rotation_matrix.T)
        
        # 恢复原始形状 (T, N, 3)
        rotated_motion = rotated_motion.reshape(T, N, 3)
        
        return rotated_motion
    

    def random_rotate_around_x(self, motion, theta):
        """
        将 motion 序列绕 x 轴进行随机旋转。

        参数:
            motion: numpy 数组，形状为 (T, 22, 3)，表示 T 帧，每帧 22 个点，每个点 3 个坐标 (x, y, z)。
        
        返回:
            旋转后的 motion 序列。
        """
        T, N, _ = motion.shape
        
        
        # 构造绕 x 轴的旋转矩阵
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        rotation_matrix = np.array([
            [1, 0, 0],
            [0, cos_theta, -sin_theta],
            [0, sin_theta, cos_theta]
        ])
        
        # 将 motion 序列 reshape 为 (T*N, 3)，方便批量矩阵乘法
        motion_reshaped = motion.reshape(-1, 3)
        
        # 应用旋转矩阵
        rotated_motion = np.dot(motion_reshaped, rotation_matrix.T)
        
        # 恢复原始形状 (T, N, 3)
        rotated_motion = rotated_motion.reshape(T, N, 3)
        
        return rotated_motion
    

    
    def cam2pixel(self, motion_data, f):

        x = motion_data[:,:,0:1] / (motion_data[:,:,2:3] + 25 + 1e-8) * f
        y = motion_data[:,:,1:2] / (motion_data[:,:,2:3] + 25 + 1e-8) * f

        return np.concatenate([x, y], axis=2)


    def xyz2vec2D(self, motion_data, skeletion, max_normalize=True):

        n_frame = motion_data.shape[0]

        motion_vec2D_data = np.zeros((n_frame, len(skeletion), 2))
        motion_vec2D_length = np.zeros((n_frame, len(skeletion), 1))

        motion_data_2D = self.cam2pixel(motion_data, f=1000)
        if max_normalize:
            for i, skel in enumerate(skeletion):
                motion_vec2D_data[:, i, :] = motion_data_2D[:, skel[1], :] - motion_data_2D[:, skel[0], :]
                vec_length = np.linalg.norm(motion_vec2D_data[:, i, :], ord=2, axis=1, keepdims=True)
                motion_vec2D_length[:, i, 0] = vec_length[:,0]
            vec_length = np.linalg.norm(motion_vec2D_data, ord=2, axis=2, keepdims=True)
            max_vec_length = np.max(vec_length, axis=1, keepdims=True)
            motion_vec2D_data = motion_vec2D_data / (max_vec_length + 1e-8)
        else:
            for i, skel in enumerate(skeletion):
                motion_vec2D_data[:, i, :] = motion_data_2D[:, skel[1], :] - motion_data_2D[:, skel[0], :]
                vec_length = np.linalg.norm(motion_vec2D_data[:, i, :], ord=2, axis=1, keepdims=True)
                motion_vec2D_data[:, i, :] = motion_vec2D_data[:, i, :] / (vec_length + 1e-8)
                motion_vec2D_length[:, i, 0] = vec_length[:,0]

        motion_root2D_data = motion_data_2D[:,0:1,:] - motion_data_2D[0:1,0:1,:]

        return motion_vec2D_data, motion_root2D_data, motion_vec2D_length
    

    def xyz2vec2D_weakly(self, motion_data, skeletion, max_normalize=True):
        '''
            motion_data: n_frame * 22 * 3
        '''
        n_frame = motion_data.shape[0]

        motion_vec2D_data = np.zeros((n_frame, len(skeletion), 2))

        

        # motion_vec_data_tmp = motion_vec_data.view(motion_vec_data.shape[0], motion_vec_data.shape[1], -1, 3)
        # motion_vec_data_2D = motion_vec_data_tmp[:,:,:,:2].clone()
        # vec_length = torch.norm(motion_vec_data_2D, p=2, dim=3, keepdim=True)
        if max_normalize:
            for i, skel in enumerate(skeletion):
                motion_vec3D_data = motion_data[:, skel[1], :] - motion_data[:, skel[0], :]
                motion_vec2D_data[:, i, :] = motion_vec3D_data[:, :2]
            vec_length = np.linalg.norm(motion_vec2D_data, ord=2, axis=2, keepdims=True)
            max_vec_length = np.max(vec_length, axis=1, keepdims=True)
            motion_vec2D_data = motion_vec2D_data / (max_vec_length + 1e-8)
        else:
            for i, skel in enumerate(skeletion):
                motion_vec3D_data = motion_data[:, skel[1], :] - motion_data[:, skel[0], :]
                motion_vec2D_data[:, i, :] = motion_vec3D_data[:, :2]
            vec_length = np.linalg.norm(motion_vec2D_data, ord=2, axis=2, keepdims=True)
            motion_vec2D_data = motion_vec2D_data / (vec_length + 1e-8)

        return motion_vec2D_data
