import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sys
import os

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from simulation.robot_plant import DifferentialDrivePlant
from fusion.kinematics import KinematicFeatureExtractor
from fusion.adaptive_ekf import DualEKFComparison
from ml.slip_classifier import SlipClassifier

st.set_page_config(page_title="Adaptive EKF Slip Estimator", layout="wide")

st.markdown("""
    <h2 style='margin-bottom: 0px;'>Adaptive EKF Kinematic Slip Estimator</h2>
    <p style='color: #888; font-family: monospace; font-size: 13px;'>
        Real-time traction loss classification & dynamic covariance state estimation for mobile robotics.
    </p>
""", unsafe_allow_html=True)

# Sidebar controls
st.sidebar.header("Simulation Parameters")
duration = st.sidebar.slider("Trajectory Duration (s)", 5, 25, 12)
v_cmd = st.sidebar.slider("Target Speed (m/s)", 0.2, 1.2, 0.5)
omega_cmd = st.sidebar.slider("Target Turn Rate (rad/s)", -1.0, 1.0, 0.2)

st.sidebar.header("Slip Fault Injection")
inject_slip = st.sidebar.checkbox("Inject Wheel Slip Zone", value=True)
slip_start = st.sidebar.slider("Slip Zone Start (s)", 2.0, float(duration - 2), 4.0)
slip_duration = st.sidebar.slider("Slip Zone Length (s)", 1.0, 5.0, 2.5)
slip_severity = st.sidebar.slider("Slip Over-spin Ratio", 1.5, 4.0, 2.6)

dt = 0.02
steps = int(duration / dt)

plant = DifferentialDrivePlant(dt=dt)
extractor = KinematicFeatureExtractor(dt=dt)
fusion_engine = DualEKFComparison(dt=dt)
classifier = SlipClassifier()

records = []

for step in range(steps):
    t = step * dt
    is_slipping = inject_slip and (slip_start <= t <= slip_start + slip_duration)

    step_data = plant.step(v_cmd, omega_cmd, slip_active=is_slipping, slip_ratio=slip_severity)
    w_L, w_R = step_data["encoders"]
    acc_x, gyro_z = step_data["imu"]

    feats = extractor.compute_features(w_L, w_R, acc_x, gyro_z)
    slip_score = classifier.predict_slip_score(feats["feature_vector"])
    x_std, x_adapt = fusion_engine.step(feats["v_odom"], feats["omega_odom"], gyro_z, slip_score=slip_score)

    gt_x, gt_y, _ = step_data["gt_pose"]

    records.append({
        "time": t,
        "gt_x": gt_x,
        "gt_y": gt_y,
        "std_x": x_std[0],
        "std_y": x_std[1],
        "adapt_x": x_adapt[0],
        "adapt_y": x_adapt[1],
        "slip_score": slip_score,
        "slip_active": is_slipping,
        "residual_omega": feats["residual_omega"]
    })

df = pd.DataFrame(records)

# Top Metrics Row
col1, col2, col3, col4 = st.columns(4)
std_error = np.sqrt((df["std_x"].iloc[-1] - df["gt_x"].iloc[-1])**2 + (df["std_y"].iloc[-1] - df["gt_y"].iloc[-1])**2)
adapt_error = np.sqrt((df["adapt_x"].iloc[-1] - df["gt_x"].iloc[-1])**2 + (df["adapt_y"].iloc[-1] - df["gt_y"].iloc[-1])**2)
improvement = max(0.0, ((std_error - adapt_error) / (std_error + 1e-6)) * 100.0)

col1.metric("Standard Dead-Reckoning Drift", f"{std_error:.2f} m")
col2.metric("Adaptive EKF Drift", f"{adapt_error:.2f} m", delta=f"-{improvement:.1f}% error", delta_color="inverse")
col3.metric("Max Kinematic Residual", f"{df['residual_omega'].max():.2f} rad/s")
col4.metric("Inference Engine", "RandomForest (20 T)")

# Main Trajectory Plot
fig_traj = go.Figure()
fig_traj.add_trace(go.Scatter(x=df["gt_x"], y=df["gt_y"], mode='lines', name='Ground Truth Path', line=dict(color='#10b981', width=3)))
fig_traj.add_trace(go.Scatter(x=df["std_x"], y=df["std_y"], mode='lines', name='Standard EKF (Drifts on Slip)', line=dict(color='#ef4444', dash='dot', width=2)))
fig_traj.add_trace(go.Scatter(x=df["adapt_x"], y=df["adapt_y"], mode='lines', name='Adaptive EKF (Slip-Aware)', line=dict(color='#d9a05b', width=2.5)))

fig_traj.update_layout(
    title="2D Robot Trajectory: Ground Truth vs. Standard vs. Adaptive Filter",
    xaxis_title="Global X (meters)",
    yaxis_title="Global Y (meters)",
    template="plotly_dark",
    height=450
)
st.plotly_chart(fig_traj, use_container_width=True)

# Telemetry Charts
col_a, col_b = st.columns(2)

with col_a:
    fig_slip = go.Figure()
    fig_slip.add_trace(go.Scatter(x=df["time"], y=df["slip_score"], mode='lines', name='ML Slip Probability', line=dict(color='#f59e0b', width=2)))
    fig_slip.add_trace(go.Scatter(x=df["time"], y=df["slip_active"].astype(int), mode='lines', name='Ground Truth Slip Zone', line=dict(color='#6b7280', dash='dash')))
    fig_slip.update_layout(title="Traction State & ML Classification Score", xaxis_title="Time (s)", yaxis_title="Probability", template="plotly_dark", height=300)
    st.plotly_chart(fig_slip, use_container_width=True)

with col_b:
    fig_res = go.Figure()
    fig_res.add_trace(go.Scatter(x=df["time"], y=df["residual_omega"], mode='lines', name='|ω_odom - ω_imu|', line=dict(color='#38bdf8', width=2)))
    fig_res.update_layout(title="Kinematic Residual (Encoder vs. Gyro Discrepancy)", xaxis_title="Time (s)", yaxis_title="Delta rad/s", template="plotly_dark", height=300)
    st.plotly_chart(fig_res, use_container_width=True)
