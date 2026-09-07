import numpy as np

class KinematicFeatureExtractor:
    def __init__(self, wheelbase=0.25, wheel_radius=0.035, dt=0.02):
        self.W = wheelbase
        self.r = wheel_radius
        self.dt = dt
        self.prev_v_odom = 0.0

    def compute_features(self, w_L_enc, w_R_enc, imu_accel_x, imu_gyro_z):
        v_odom = self.r * (w_L_enc + w_R_enc) / 2.0
        omega_odom = self.r * (w_R_enc - w_L_enc) / self.W

        a_odom = (v_odom - self.prev_v_odom) / self.dt
        self.prev_v_odom = v_odom

        residual_omega = abs(omega_odom - imu_gyro_z)
        residual_accel = abs(a_odom - imu_accel_x)
        wheel_ratio = abs(w_R_enc - w_L_enc) / (abs(w_R_enc + w_L_enc) + 1e-5)

        return {
            "v_odom": v_odom,
            "omega_odom": omega_odom,
            "residual_omega": residual_omega,
            "residual_accel": residual_accel,
            "wheel_ratio": wheel_ratio,
            "feature_vector": np.array([[v_odom, omega_odom, residual_omega, residual_accel, wheel_ratio]])
        }
