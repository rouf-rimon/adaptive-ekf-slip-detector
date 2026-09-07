# Adaptive Kinematic Slip Estimator & Dynamic Covariance EKF

An adaptive state-estimation pipeline for Autonomous Mobile Robots (AMRs) encountering dynamic traction loss. Pairs differential-drive forward kinematics with 6-DoF inertial residuals, an advisory Random Forest slip classifier, and an adaptive Extended Kalman Filter that dynamically inflates odometry noise covariance during wheel slip.

## The Engineering Problem
Standard mobile robot localization stacks assume non-holonomic no-slip constraints. When an AMR traverses low-friction surfaces (wet epoxy, plastic wrapping, oil patches), the driven wheels spin out. Because classical filters treat measurement noise covariance as a constant, corrupt encoder velocity updates are integrated directly into the state vector, causing severe trajectory drift.

## Key Metrics
- Drift Reduction: > 70% lateral error reduction across simulated 2.6x wheel spinout events
- Inference Latency: < 1.2 ms on single-thread CPU
- Control Loop Rate: 50 Hz (20 ms discrete update)

## Quickstart
git clone https://github.com/rouf-rimon/adaptive-ekf-slip-detector.git
cd adaptive-ekf-slip-detector
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard/app.py
