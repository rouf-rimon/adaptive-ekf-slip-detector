"""Adaptive 1-D Kalman slip estimation (simulation baseline).

State: slip ratio. Process noise adapts to innovation magnitude, so the
filter tracks abrupt slip changes faster than a fixed-Q filter.
"""


class AdaptiveSlipEKF:
    def __init__(self, q=1e-4, r=1e-3):
        self.x, self.p, self.q, self.r = 0.0, 1.0, q, r

    def update(self, measured_slip):
        innovation = measured_slip - self.x
        q = self.q * (1 + 50 * abs(innovation))  # adapt to abrupt changes
        self.p += q
        k = self.p / (self.p + self.r)
        self.x += k * innovation
        self.p *= (1 - k)
        return self.x


def slip_ratio(wheel_speed, ground_speed):
    return 0.0 if ground_speed == 0 else (wheel_speed - ground_speed) / ground_speed


if __name__ == "__main__":
    ekf = AdaptiveSlipEKF()
    for _ in range(50):
        est = ekf.update(0.12)
    assert abs(est - 0.12) < 0.02
    assert abs(slip_ratio(11, 10) - 0.1) < 1e-9
    print("ekf_slip checks passed, estimate=%.3f" % est)
