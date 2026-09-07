import numpy as np

class DifferentialDrivePlant:
    def __init__(self, wheelbase=0.25, wheel_radius=0.035, dt=0.02):
        self.W = wheelbase
        self.r = wheel_radius
        self.dt = dt

        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        self.odom_noise_std = 0.02
        self.imu_gyro_noise = 0.015
        self.imu_acc_noise = 0.05

    def step(self, v_target, omega_target, slip_active=False, slip_wheel='right', slip_ratio=2.6):
        w_L_ideal = (v_target - (omega_target * self.W / 2.0)) / self.r
        w_R_ideal = (v_target + (omega_target * self.W / 2.0)) / self.r

        w_L_encoder = w_L_ideal + np.random.normal(0, self.odom_noise_std)
        w_R_encoder = w_R_ideal + np.random.normal(0, self.odom_noise_std)

        if slip_active:
            if slip_wheel == 'right':
                w_R_encoder *= slip_ratio
            elif slip_wheel == 'left':
                w_L_encoder *= slip_ratio
            elif slip_wheel == 'both':
                w_L_encoder *= slip_ratio
                w_R_encoder *= slip_ratio

        v_true = self.r * (w_L_ideal + w_R_ideal) / 2.0
        omega_true = self.r * (w_R_ideal - w_L_ideal) / self.W

        self.x += v_true * np.cos(self.theta) * self.dt
        self.y += v_true * np.sin(self.theta) * self.dt
        self.theta += omega_true * self.dt
        self.theta = (self.theta + np.pi) % (2 * np.pi) - np.pi

        imu_accel_x = 0.0 + np.random.normal(0, self.imu_acc_noise)
        imu_gyro_z = omega_true + np.random.normal(0, self.imu_gyro_noise)

        return {
            "gt_pose": (self.x, self.y, self.theta),
            "v_true": v_true,
            "omega_true": omega_true,
            "encoders": (w_L_encoder, w_R_encoder),
            "imu": (imu_accel_x, imu_gyro_z),
            "slip_active": slip_active
        }
