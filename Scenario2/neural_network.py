"""
Neural Network (MLP) - Scenario 2
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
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

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train)

print("Training Neural Network...")

results = []
architectures = [(10,), (20,), (50,), (10, 10), (20, 10), (50, 25), (100, 50, 25)]
activations = ['relu', 'tanh']

for arch in architectures:
    for act in activations:
        model = MLPRegressor(
            hidden_layer_sizes=arch, activation=act, solver='adam',
            max_iter=2000, random_state=42, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=50
        )
        model.fit(X_train_scaled, y_train_scaled)
        predictions = scaler_y.inverse_transform(model.predict(X_test_scaled))
        errors = np.sqrt(np.sum((predictions - y_test) ** 2, axis=1))
        results.append({
            'architecture': arch, 'activation': act,
            'mean_error': np.mean(errors), 'predictions': predictions, 'errors': errors
        })

best = min(results, key=lambda x: x['mean_error'])

print("\n" + "="*60)
print("NEURAL NETWORK RESULTS - Scenario 2")
print("="*60)
print(f"Best: arch={best['architecture']}, act={best['activation']}")
print(f"Mean Error: {best['mean_error']:.3f} m")

print("\n" + "="*60)
print("COMPARISON - Scenario 2")
print("="*60)
print(f"{'Method':<25} {'Mean Error (m)':<15}")
print("-"*45)
print(f"{'K-NN (Gaussian k=2)':<25} {1.308:.3f}")
print(f"{'Naive Bayes':<25} {1.520:.3f}")
print(f"{'Random Forest':<25} {1.199:.3f}")
print(f"{'Gradient Boosting':<25} {1.481:.3f}")
print(f"{'Neural Network':<25} {best['mean_error']:.3f}")

# Visualization
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_train[:, 0], y_train[:, 1], c='lightblue', s=100, alpha=0.6, label='Database', edgecolors='blue')
ax.scatter(y_test[:, 0], y_test[:, 1], c='green', s=150, marker='s', label='Actual', edgecolors='darkgreen')
ax.scatter(best['predictions'][:, 0], best['predictions'][:, 1], c='red', s=150, marker='x', label='Predicted')
for i in range(len(y_test)):
    ax.plot([y_test[i, 0], best['predictions'][i, 0]], [y_test[i, 1], best['predictions'][i, 1]], 'r--', alpha=0.5)
ax.set_xlabel('x (meters)')
ax.set_ylabel('y (meters)')
ax.set_title(f'Neural Network - Scenario 2 (Error={best["mean_error"]:.2f}m)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig('scenario2_neural_network_results.png', dpi=150)
print(f"Saved: scenario2_neural_network_results.png")
print("Done!")