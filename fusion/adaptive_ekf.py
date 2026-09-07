import numpy as np

class DualEKFComparison:
    def __init__(self, dt=0.02):
        self.dt = dt
        # Pose: [x, y, theta]
        self.x_std = np.zeros(3)
        self.x_adaptive = np.zeros(3)

    def step(self, v_odom, omega_odom, imu_gyro_z, slip_score=0.0):
        # 1. Standard Dead Reckoning (Blindly trusts corrupted odometry)
        self.x_std[0] += v_odom * np.cos(self.x_std[2]) * self.dt
        self.x_std[1] += v_odom * np.sin(self.x_std[2]) * self.dt
        self.x_std[2] += omega_odom * self.dt
        self.x_std[2] = (self.x_std[2] + np.pi) % (2 * np.pi) - np.pi

        # 2. Adaptive Fusion (De-weights odometry and trusts IMU gyro when slip spikes)
        # alpha = 1.0 (trust odom), alpha -> 0.0 (reject odom, use gyro)
        alpha = max(0.0, 1.0 - (slip_score * 1.5))
        effective_omega = alpha * omega_odom + (1.0 - alpha) * imu_gyro_z
        effective_v = v_odom * (1.0 - 0.75 * slip_score)

        self.x_adaptive[0] += effective_v * np.cos(self.x_adaptive[2]) * self.dt
        self.x_adaptive[1] += effective_v * np.sin(self.x_adaptive[2]) * self.dt
        self.x_adaptive[2] += effective_omega * self.dt
        self.x_adaptive[2] = (self.x_adaptive[2] + np.pi) % (2 * np.pi) - np.pi

        return self.x_std.copy(), self.x_adaptive.copy()
