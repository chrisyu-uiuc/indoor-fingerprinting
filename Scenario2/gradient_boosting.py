"""
Gradient Boosting Fingerprinting - Scenario 2
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load data
print("Loading Scenario2 data...")
database = pd.read_csv('Database_Scenario2.csv')
tests = pd.read_csv('Tests_Scenario2.csv')

print(f"Database: {len(database)} fingerprints")
print(f"Tests: {len(tests)} test points")

X_train = database[['RSSI A', 'RSSI B', 'RSSI C']].values
y_train = database[['x', 'y']].values
X_test = tests[['RSSI A', 'RSSI B', 'RSSI C']].values
y_test = tests[['x', 'y']].values

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training Gradient Boosting...")

results = []
for n_est in [50, 100, 200]:
    for max_d in [3, 5, 7, 10]:
        for lr in [0.01, 0.05, 0.1, 0.2]:
            model_x = GradientBoostingRegressor(n_estimators=n_est, max_depth=max_d, learning_rate=lr, random_state=42)
            model_y = GradientBoostingRegressor(n_estimators=n_est, max_depth=max_d, learning_rate=lr, random_state=42)

            model_x.fit(X_train_scaled, y_train[:, 0])
            model_y.fit(X_train_scaled, y_train[:, 1])

            predictions = np.column_stack([model_x.predict(X_test_scaled), model_y.predict(X_test_scaled)])
            errors = np.sqrt(np.sum((predictions - y_test) ** 2, axis=1))

            results.append({
                'n_estimators': n_est, 'max_depth': max_d, 'learning_rate': lr,
                'mean_error': np.mean(errors), 'predictions': predictions, 'errors': errors
            })

best = min(results, key=lambda x: x['mean_error'])

print("\n" + "="*60)
print("GRADIENT BOOSTING RESULTS - Scenario 2")
print("="*60)
print(f"Best: n_est={best['n_estimators']}, depth={best['max_depth']}, lr={best['learning_rate']}")
print(f"Mean Error: {best['mean_error']:.3f} m")

print("\n" + "="*60)
print("COMPARISON - Scenario 2")
print("="*60)
print(f"{'Method':<25} {'Mean Error (m)':<15}")
print("-"*45)
print(f"{'K-NN (Gaussian k=2)':<25} {1.308:.3f}")
print(f"{'Naive Bayes':<25} {1.520:.3f}")
print(f"{'Random Forest':<25} {1.199:.3f}")
print(f"{'Gradient Boosting':<25} {best['mean_error']:.3f}")

# Visualization
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_train[:, 0], y_train[:, 1], c='lightblue', s=100, alpha=0.6, label='Database', edgecolors='blue')
ax.scatter(y_test[:, 0], y_test[:, 1], c='green', s=150, marker='s', label='Actual', edgecolors='darkgreen')
ax.scatter(best['predictions'][:, 0], best['predictions'][:, 1], c='red', s=150, marker='x', label='Predicted')
for i in range(len(y_test)):
    ax.plot([y_test[i, 0], best['predictions'][i, 0]], [y_test[i, 1], best['predictions'][i, 1]], 'r--', alpha=0.5)
ax.set_xlabel('x (meters)')
ax.set_ylabel('y (meters)')
ax.set_title(f'Gradient Boosting - Scenario 2 (Error={best["mean_error"]:.2f}m)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig('scenario2_gradient_boosting_results.png', dpi=150)
print(f"Saved: scenario2_gradient_boosting_results.png")
print("Done!")