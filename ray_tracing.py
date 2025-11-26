import numpy as np
import matplotlib.pyplot as plt 

class HomeWork:

    def __init__(self, v, h, dz, angle):
        """
        v : (nLayers, 2) 数组，每层 [v1, v2] 线性增速
        h : (nLayers,)  数组，每层厚度
        dz : 垂向步长
        angle : 入射角（弧度）
        """
        self.v = v
        self.h = h
        self.dz = dz 
        self.angle = angle 

    def depth_max(self):
        """
        返回:
        dmax : 该射线到达的最大深度；如果射线无效，返回 -999
        """
        nLayers = len(self.h)
        p = np.sin(self.angle) / self.v[0, 0]   

        # 计算最大速度（位于最深处）
        if p > 0:
            vmax = 1.0 / p
        else:
            return -999.0

        # 找到“最深点”所在的深度
        h_max = -999.0
        dep_all_i = 0.0

        for i in range(nLayers):
            v1 = self.v[i, 0]
            v2 = self.v[i, 1]
            if (vmax >= v1) and (vmax < v2):
                # h_max = h(i)/(v2-v1)*(vmax-v1);
                h_max = self.h[i] / (v2 - v1) * (vmax - v1)
                break
            dep_all_i += self.h[i]

        if h_max >= 0:
            dmax = dep_all_i + h_max
        else:
            dmax = -999.0

        return dmax
    
    def ray_tracing(self):
        """
        返回:
            raypath : (N, 2) 数组，每行 [x, z]

            ## 一半  空间上：轴对称； 时间上：*2
            xp      : (N,)   水平增量（对应 x_i_copy）
            Tp      : 总走时
        """
        nLayers = len(self.h)
        p = np.sin(self.angle) / self.v[0, 0]

        # 先用 depth_max 算 dmax
        dmax = self.depth_max()
        if dmax < 0:
            return None, None, -999.0

        # 粗略估计最大步数：每个主层分成 h(i)/dz 个子层，往下+往上
        n_steps_est = int(2 * np.sum(np.floor(np.array(self.h) / self.dz)) + 2)

        raypath = np.zeros((n_steps_est, 2), dtype=float)
        xp = np.zeros(n_steps_est, dtype=float)  # 对应 x_i_copy
        Tp = 0.0
        k = 0  # 当前索引

        dep_all_i = 0.0

        # 向下走的部分
        for i in range(nLayers):              # for i = 1:nLayers
            v1 = self.v[i, 0]
            v2 = self.v[i, 1]
            nz = int(np.floor(self.h[i] / self.dz))
            if nz <= 0:
                dep_all_i += self.h[i]
                continue
            dv = (v2 - v1) / nz

            # Loop over the sublayers
            for j in range(1, nz + 1):        # for j = 1:nz
                depth = dep_all_i + j * self.dz
                v_i = v1 + (j - 1) * dv

                if depth <= dmax:
                    eta = np.sqrt(1.0 / (v_i * v_i) - p * p)
                    x_i = self.dz * p / eta       
                    xp[k] = x_i

                    raypath[k + 1, 0] = raypath[k, 0] + x_i   # horizontal
                    raypath[k + 1, 1] = raypath[k, 1] + self.dz    # vertical

                    Tp += np.sqrt(self.dz ** 2 + x_i * x_i) / v_i

                    k += 1
                else:
                    break

            dep_all_i += self.h[i]

        # 向上走的部分
        # for i = n:-1:1
        for i in range(k, -1, -1):
            raypath[i + 1, 0] = raypath[i, 0] + xp[i]
            raypath[i + 1, 1] = raypath[i, 1] - self.dz

        # 有可能预估的 n_steps_est 比真实用到的多，截断一下
        max_index = k + 1  # 最深点索引 + 回程一圈后的最后索引; 可按需要调整
        raypath = raypath[:max_index + 1]
        xp = xp[:k + 1]

        return raypath, xp, Tp

if __name__ == "__main__":
    v = np.array([[2.0, 5.0],
                  [5.0, 8.0],
                  [8.0, 6.0],
                  [6.0, 9.0],
                  [9.0,12.0],
                  [12.0,30.0]])
    h = np.array([40, 40, 40, 40, 40, 240])
    dz = 0.1
    angles = np.concatenate([
        np.arange(7, 15.0 + 1e-9, 0.1),  
        np.arange(15, 40 + 1e-9, 1.0)    
    ])

    angles = np.deg2rad(angles)

    raypath_list = []
    xp_list = []
    Tp_list = []
    
    v0 = v[0,0]
    p_list = []

    tau_list = []
    for angle in angles:
        p = np.sin(angle) / v0
        p_list.append(p)

        # 构词器语法进行实例化调用
        a = HomeWork(v, h, dz, angle)
        raypath, xp, Tp = a.ray_tracing()

        if raypath is not None:
            raypath_list.append(raypath)
            xp_list.append(xp)
            Tp_list.append(Tp * 2)
        
        tau = Tp * 2 - p * np.sum(xp) * 2
        tau_list.append(tau)

    

    fig, axes = plt.subplots(2, 2, figsize = (10, 8))

    for raypath in raypath_list:
        x_mid = raypath[-1, 0]
        axes[0,0].plot(raypath[:,0], raypath[:,1], 'b', linewidth = 0.2)
        axes[0,0].plot(2*x_mid - raypath[:,0], raypath[:,1], 'b', linewidth = 0.2)
    
    axes[0,0].axis([0, 550, 0, 300]) # 坐标轴两端都显示刻度值，需要设置坐标轴的范围  # 没matlab直接移动图形方便（交互）
    axes[0,0].invert_yaxis()
    axes[0,0].set_xlabel('Horizontal distance (x)')
    axes[0,0].set_ylabel('Depth (z)')
    axes[0,0].set_title('Ray paths for different take-off angles')
    # axes[0,0].grid(True)


    xp_sum = [np.sum(xp)*2 for xp in xp_list]
    axes[0,1].axis([0, 550, 0, 110])
    axes[0,1].plot(xp_sum, Tp_list, 'ro', ms=3) # marksize默认值 6
    axes[0,1].set_xlabel('distance')
    axes[0,1].set_ylabel('time')
    axes[0,1].set_title('T-x curve')

    axes[1,0].plot(xp_sum, p_list, 'bo', ms=3)
    axes[1,0].axis([0, 550, 0.05, 0.35])
    axes[1,0].set_xlabel('distance')
    axes[1,0].set_ylabel('p')
    axes[1,0].set_title('p-x curve')

    axes[1,1].plot(p_list, tau_list, 'go', ms=3)
    axes[1,1].axis([0.05, 0.35, 0, 70])
    axes[1,1].set_xlabel('p')
    axes[1,1].set_ylabel('tau')
    axes[1,1].set_title('tau-p curve')

    for ax in axes.flat:
        ax.grid(True)
    plt.tight_layout()

    plt.show()
