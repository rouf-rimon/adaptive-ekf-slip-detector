import numpy as np
from sklearn.ensemble import RandomForestClassifier

class SlipClassifier:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=42)
        self._train_baseline_model()

    def _train_baseline_model(self):
        # Generate synthetic calibration runs: [v_odom, omega_odom, res_omega, res_accel, wheel_ratio]
        X_clean = np.random.normal(loc=[0.5, 0.0, 0.02, 0.05, 0.05], scale=[0.1, 0.05, 0.01, 0.02, 0.02], size=(300, 5))
        y_clean = np.zeros(300)

        X_slip = np.random.normal(loc=[0.8, 0.7, 0.85, 0.75, 0.45], scale=[0.2, 0.2, 0.15, 0.15, 0.1], size=(300, 5))
        y_slip = np.ones(300)

        X = np.vstack([X_clean, X_slip])
        y = np.concatenate([y_clean, y_slip])
        self.model.fit(X, y)

    def predict_slip_score(self, feature_vector):
        probs = self.model.predict_proba(feature_vector)[0]
        # Return probability of slip (class 1)
        return float(probs[1]) if len(probs) > 1 else 0.0
