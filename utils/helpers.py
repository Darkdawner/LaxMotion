import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.animation import FuncAnimation
matplotlib.use('Agg')
from scipy.spatial.transform import Rotation
import random
import collections
import functools

def make_optimizer(cfg, parameters):

    optimizer = torch.optim.AdamW(parameters,
            lr=cfg.base_lr,
            betas=(0.9, 0.999), eps=1e-8,
            weight_decay=cfg.weight_decay)

    return optimizer

def make_lr_scheduler(cfg, optimizer):
    w_iters = cfg.warm_up_iters
    w_fac = cfg.warm_up_factor
    max_iter = cfg.max_iter
    lr_lambda = lambda iteration : w_fac + (1 - w_fac) * iteration / w_iters \
            if iteration < w_iters \
            else 1 - (iteration - w_iters) / (max_iter - w_iters)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch=-1)
    
    return scheduler

def plot_motion_2view(sampled_motion):
    
    skeletion = [[0,1], [0,2], [0, 3], [3, 4], [4, 5], [0, 6], [6, 7],\
                          [7, 8], [2, 9], [9, 10], [10, 11], [2, 12], [12, 13], [13, 14]]
    
    fig = plt.figure(figsize=(18, 18))
    data_pose = np.zeros((sampled_motion.shape[0], 2, cfg.n_frame_pre, cfg.joint_num, 3))
    for sampled_num in range(sampled_motion.shape[0]):
        data = sampled_motion[sampled_num].view(cfg.n_frame_pre,cfg.joint_num-1,3).detach().cpu().numpy()
        
        skeletion_len = sample_skeletion_length()
        for skel_num in range(2):
            for i, skel in enumerate(skeletion):
                data_pose[sampled_num, skel_num, :,skel[1],:] = data_pose[sampled_num, skel_num, :,skel[0],:] + skeletion_len[i] * data[:,i,:] / (np.linalg.norm(data[:,i,:], ord=2, axis=1, keepdims=True)+1e-6)
    
    def update_plot(frame):
        pose = data_pose[:,:,frame,:,:]
        pose = pose - pose[:, :, 2:3, :]
        for k in range(2):
            for j, sampled_pose in enumerate(pose):
                if k==1:
                    y_ang = np.pi/2
                    R_3D = Rotation.from_euler('xyz', [0,y_ang,0], degrees=False).as_matrix()
                    sampled_pose = np.matmul(R_3D, sampled_pose.transpose((0,2,1))).transpose((0,2,1))
                ax = fig.add_subplot(2, len(pose), len(pose)*k+j+1, projection='3d')
                ax.view_init(elev=90, azim=-90)
                ax.set_xlim3d([-0.5, 0.5])
                ax.set_ylim3d([-0.5, 0.5])
                ax.set_zlim3d([-0.5, 0.5])
                ax.set_axis_off()
                ax.scatter(sampled_pose[k,:,0], sampled_pose[k,:,1], sampled_pose[k,:,2], color='r')
                for i in range(len(skeletion)):
                    ax.plot(sampled_pose[k,skeletion[i],0], sampled_pose[k,skeletion[i],1], sampled_pose[k,skeletion[i],2], color='b')
    plt.tight_layout()
    anim = FuncAnimation(fig, update_plot, frames=range(cfg.n_frame_pre), interval=50)
    anim.save('motion_animation.gif', dpi=80, writer='pillow')
    plt.close()

def plot_motion(sampled_motion):
    
    skeletion = [[0,1], [0,2], [0, 3], [3, 4], [4, 5], [0, 6], [6, 7],\
                          [7, 8], [2, 9], [9, 10], [10, 11], [2, 12], [12, 13], [13, 14]]
    
    fig = plt.figure(figsize=(18, 18))
    data_pose = np.zeros((sampled_motion.shape[0], 3, cfg.n_frame_pre, cfg.joint_num, 3))
    for sampled_num in range(sampled_motion.shape[0]):
        data = sampled_motion[sampled_num].view(cfg.n_frame_pre,cfg.joint_num,3).detach().cpu().numpy()
        for skel_num in range(3):
            skeletion_len = sample_skeletion_length()
            for i, skel in enumerate(skeletion):
                data_pose[sampled_num, skel_num, :,skel[1],:] = data_pose[sampled_num, skel_num, :,skel[0],:] + skeletion_len[i] * data[:,i+1,:] / np.linalg.norm(data[:,i+1,:], ord=2, axis=1, keepdims=True)
    
    def update_plot(frame):
        pose = data_pose[:,:,frame,:,:]
        pose = pose - pose[:, :, 2:3, :]
        for k in range(3):
            for j, sampled_pose in enumerate(pose):
                y_ang = np.pi/2
                R_3D = Rotation.from_euler('xyz', [0,y_ang,0], degrees=False).as_matrix()
                sampled_pose = np.matmul(R_3D, sampled_pose.transpose((0,2,1))).transpose((0,2,1))
                ax = fig.add_subplot(3, len(pose), 3*k+j+1, projection='3d')
                ax.view_init(elev=90, azim=-90)
                ax.set_xlim3d([-0.5, 0.5])
                ax.set_ylim3d([-0.5, 0.5])
                ax.set_zlim3d([-0.5, 0.5])
                ax.set_axis_off()
                ax.scatter(sampled_pose[k,:,0], sampled_pose[k,:,1], sampled_pose[k,:,2], color='r')
                for i in range(len(skeletion)):
                    ax.plot(sampled_pose[k,skeletion[i],0], sampled_pose[k,skeletion[i],1], sampled_pose[k,skeletion[i],2], color='b')
    plt.tight_layout()
    anim = FuncAnimation(fig, update_plot, frames=range(cfg.n_frame_pre), interval=50)
    anim.save('motion_animation.gif', dpi=80, writer='pillow')
    plt.close()

def sample_skeletion_length():
    pelvis_2_hip = [0.055, 0.07]
    hip_2_knee = [0.17, 0.2]
    knee_2_ankle = [0.17, 0.25]
    ankle_2_foot = [0.07, 0.12]

    pelvis_2_spine1 = [0.06, 0.10]
    spine1_2_spine2 = [0.06, 0.10]
    spine2_2_spine3 = [0.06, 0.10]
    spine3_2_neck = [0.06, 0.10]
    neck_2_head = [0.06, 0.10]

    spine3_2_collar = [0.08, 0.13]
    collar_2_shoulder = [0.08, 0.13]
    shoulder_2_elbow = [0.12, 0.17]
    elbow_2_wrist = [0.13, 0.18]

    dice = random.random()
    hip_len = (pelvis_2_hip[0]+dice*(pelvis_2_hip[1]-pelvis_2_hip[0]))
    dice = random.random()
    spine1_len = (pelvis_2_spine1[0]+dice*(pelvis_2_spine1[1]-pelvis_2_spine1[0]))
    dice = random.random()
    knee_len = (hip_2_knee[0]+dice*(hip_2_knee[1]-hip_2_knee[0]))
    dice = random.random()
    spine2_len = (spine1_2_spine2[0]+dice*(spine1_2_spine2[1]-spine1_2_spine2[0]))
    dice = random.random()
    ankle_len = (knee_2_ankle[0]+dice*(knee_2_ankle[1]-knee_2_ankle[0]))
    dice = random.random()
    spine3_len = (spine2_2_spine3[0]+dice*(spine2_2_spine3[1]-spine2_2_spine3[0]))
    dice = random.random()
    foot_len = (ankle_2_foot[0]+dice*(ankle_2_foot[1]-ankle_2_foot[0]))
    dice = random.random()
    neck_len = (spine3_2_neck[0]+dice*(spine3_2_neck[1]-spine3_2_neck[0]))
    dice = random.random()
    collar_len = (spine3_2_collar[0]+dice*(spine3_2_collar[1]-spine3_2_collar[0]))
    dice = random.random()
    head_len = (neck_2_head[0]+dice*(neck_2_head[1]-neck_2_head[0]))
    dice = random.random()
    shoulder_len = (collar_2_shoulder[0]+dice*(collar_2_shoulder[1]-collar_2_shoulder[0]))
    dice = random.random()
    elbow_len = (shoulder_2_elbow[0]+dice*(shoulder_2_elbow[1]-shoulder_2_elbow[0]))
    dice = random.random()
    wrist_len = (elbow_2_wrist[0]+dice*(elbow_2_wrist[1]-elbow_2_wrist[0]))

    skele_len = [head_len, spine1_len+spine2_len+spine3_len+neck_len, shoulder_len, elbow_len, wrist_len, \
                 shoulder_len, elbow_len, wrist_len, hip_len, knee_len, ankle_len, hip_len, knee_len, ankle_len]

    return skele_len

def vec3D_2_vec2D(motion_vec_data):
    '''
        motion_vec_data: B * n_frame * (66-3)
    '''
    motion_vec_data_tmp = motion_vec_data.view(motion_vec_data.shape[0], motion_vec_data.shape[1], -1, 3)
    motion_vec_data_2D = motion_vec_data_tmp[:,:,:,:2]
    vec_length = torch.norm(motion_vec_data_2D, p=2, dim=3, keepdim=True)
    motion_vec_data_2D = motion_vec_data_2D / (vec_length + 1e-8)
    return motion_vec_data_2D.contiguous().view(motion_vec_data.shape[0], motion_vec_data.shape[1], -1)

def vec3D_2_vec2D_norm_vec(motion_vec_data):
    '''
        motion_vec_data: B * n_frame * (66-3)
    '''
    motion_vec_data_tmp = motion_vec_data.view(motion_vec_data.shape[0], motion_vec_data.shape[1], -1, 3)
    motion_vec_data_2D = motion_vec_data_tmp[:,:,:,:2]
    vec_length = torch.norm(motion_vec_data_2D[:,:,:,:], p=2, dim=3, keepdim=True)
    vec_length,_ = torch.max(vec_length, dim=2, keepdim=True)
    motion_vec_data_2D = motion_vec_data_2D / (vec_length + 1e-8)
    return motion_vec_data_2D.contiguous().view(motion_vec_data.shape[0], motion_vec_data.shape[1], -1)

def load_state(net, checkpoint):
    try:
        source_state = checkpoint['state_dict']
    except:
        try:
            source_state = checkpoint['t2m_transformer']
        except:
            try:
                source_state = checkpoint['res_transformer']
            except:
                try:
                    source_state = checkpoint['net']
                except:
                    source_state = checkpoint['vq_model']
    target_state = net.state_dict()
    new_target_state = collections.OrderedDict()
    for target_key, target_value in target_state.items():
        if target_key in source_state and source_state[target_key].size() == target_state[target_key].size():
            new_target_state[target_key] = source_state[target_key]
        else:
            new_target_state[target_key] = target_state[target_key]
            print('[WARNING] Not found pre-trained parameters for {}'.format(target_key))

    net.load_state_dict(new_target_state)

def _axis_angle_rotation(axis: str, angle):
    """
    Return the rotation matrices for one of the rotations about an axis
    of which Euler angles describe, for each value of the angle given.

    Args:
        axis: Axis label "X" or "Y or "Z".
        angle: any shape tensor of Euler angles in radians

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """

    cos = torch.cos(angle)
    sin = torch.sin(angle)
    one = torch.ones_like(angle)
    zero = torch.zeros_like(angle)

    if axis == "X":
        R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    if axis == "Y":
        R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    if axis == "Z":
        R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)

    return torch.stack(R_flat, -1).reshape(angle.shape + (3, 3))

def euler_angles_to_matrix(euler_angles, convention: str):
    """
    Convert rotations given as Euler angles in radians to rotation matrices.

    Args:
        euler_angles: Euler angles in radians as tensor of shape (..., 3).
        convention: Convention string of three uppercase letters from
            {"X", "Y", and "Z"}.

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    if euler_angles.dim() == 0 or euler_angles.shape[-1] != 3:
        raise ValueError("Invalid input euler angles.")
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    matrices = map(_axis_angle_rotation, convention, torch.unbind(euler_angles, -1))
    return functools.reduce(torch.matmul, matrices)

def rotate_motion_vec3D(motion_vec3D, R):
    """
    将人体姿态绕其姿态中心进行随机旋转
    Args:
        motion_vec3D (torch.Tensor): 形状为 (B, T, 14 * 3) 的人体姿态张量
        R (torch.Tensor or None): 绕 y 轴的旋转矩阵
    Returns:
        rotated_motion_vec3D (torch.Tensor): 旋转后的人体姿态张量
    """

    motion_vec3D = motion_vec3D.reshape((motion_vec3D.shape[0], motion_vec3D.shape[1], -1, 3))
    
    rotated_motion_vec3D = R.matmul(motion_vec3D.permute(1,0,3,2)).permute(1,0,3,2).reshape((motion_vec3D.shape[0], motion_vec3D.shape[1], -1))

    return rotated_motion_vec3D