from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mpl_toolkits.mplot3d.axes3d as p3
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from matplotlib.animation import FFMpegFileWriter
from matplotlib.animation import FFMpegWriter, PillowWriter

def plot_3d_motion(save_path, kinematic_tree, joints, title, figsize=(10, 10), fps=120, radius=1, view=120):
    matplotlib.use('Agg')

    title_sp = title.split(' ')
    if len(title_sp) > 20:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:20]), ' '.join(title_sp[20:])])
    elif len(title_sp) > 10:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:])])

    def init():
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([0, radius])
        # ax.set_xlim3d([-1, 1])
        # ax.set_ylim3d([0, 2])
        # ax.set_zlim3d([0, 2])
        # print(title)
        fig.suptitle(title, fontsize=20)
        ax.grid(b=False)
        ax.grid(False)
        ax.axis('off')

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)

    #         return ax

    # (seq_len, joints_num, 3)
    data = joints.copy().reshape(len(joints), -1, 3)
    fig = plt.figure(figsize=figsize)
    # ax = p3.Axes3D(fig)
    ax = fig.add_subplot(111, projection='3d')
    init()
    MINS = data.min(axis=0).min(axis=0)
    MAXS = data.max(axis=0).max(axis=0)
    # colors = ['red', 'blue', 'black', 'red', 'blue',
    #           'darkblue', 'darkblue', 'darkblue', 'darkblue', 'darkblue',
    #           'darkred', 'darkred', 'darkred', 'darkred', 'darkred']
    # colors = [[241/255,107/255,1/255], [0,180/255,0], [255/255,219/255,6/255], [241/255,107/255,1/255], [0,180/255,0]]
    colors = [[0,180/255,0], [241/255,107/255,1/255], [255/255,219/255,6/255], [0,180/255,0], [241/255,107/255,1/255]]
    frame_number = data.shape[0]
    #     print(data.shape)
    height_offset = MINS[1]
    data[:, :, 1] -= height_offset
    trajec = data[:, 0, [0, 2]]

    data[..., 0] -= data[:, 0:1, 0]
    data[..., 2] -= data[:, 0:1, 2]

    #     print(trajec.shape)

    def update(index):
        #         print(index)

        # y_ang = np.pi/2
        # R_3D = Rotation.from_euler('xyz', [0,y_ang,0], degrees=False).as_matrix()
        # data[index,...] = np.matmul(R_3D, data[index].T).T

        # ax.lines = []
        # ax.collections = []
        ax.clear() 
        init()
        # Clear previous plot elements (optional)

        ax.view_init(elev=view, azim=-90)
        # ax.dist = 7.5
                # ax =
        plot_xzPlane(MINS[0] - trajec[index, 0], MAXS[0] - trajec[index, 0], 0, MINS[2] - trajec[index, 1],
                     MAXS[2] - trajec[index, 1])
        ax.scatter(data[index, :, 0], data[index, :, 1], data[index, :, 2], color='black', s=3)

        if index > 1:
            ax.plot3D(trajec[:index, 0] - trajec[index, 0], np.zeros_like(trajec[:index, 0]),
                      trajec[:index, 1] - trajec[index, 1], linewidth=1.0,
                      color='blue')
        #             ax = plot_xzPlane(ax, MINS[0], MAXS[0], 0, MINS[2], MAXS[2])

        for i, (chain, color) in enumerate(zip(kinematic_tree, colors)):
            #             print(color)
            if i < 5:
                linewidth = 4.0
            else:
                linewidth = 2.0
            ax.plot3D(data[index, chain, 0], data[index, chain, 1], data[index, chain, 2], linewidth=linewidth,
                      color=color)

        plt.axis('off')
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.figure.canvas.draw()

    ani = FuncAnimation(fig, update, frames=frame_number, interval=1000 / fps, repeat=False)

    writer = PillowWriter(fps=fps)

    # writer = FFMpegFileWriter(fps=fps)
    # writer = FFMpegWriter(fps=30, metadata=dict(artist='Me'), bitrate=1800)
    ani.save(save_path, writer=writer)
    # ani.save(save_path, fps=fps)
    plt.close()

if __name__ == '__main__':
    motion = np.load('motion_tmp_two_model_multi_frames.npy')


    motion = motion - motion[0:1,0:1]


    kinematic = [[0,1,4,7, 10], [0,2,5,8,11], [0,3,6,9,12,15], [9,13,16,18,20],[9,14,17,19,21]]


    video_path = 'tmp_two_model_multi_frames.gif'
    plot_3d_motion(video_path, kinematic, motion, title='a man is walking', fps=5, radius=2)
