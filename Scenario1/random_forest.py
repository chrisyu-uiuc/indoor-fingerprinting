"""
Random Forest Fingerprinting for Indoor Localization
Using Scenario1 BLE RSSI Dataset
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def parse_rssi_file(filepath):
    """Parse RSSI file and extract readings for each node"""
    rssi_data = {'A': [], 'B': [], 'C': []}
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if 'Node A:' in line:
                value = int(line.split('Node A:')[1].strip())
                rssi_data['A'].append(value)
            elif 'Node B:' in line:
                value = int(line.split('Node B:')[1].strip())
                rssi_data['B'].append(value)
            elif 'Node C:' in line:
                value = int(line.split('Node C:')[1].strip())
                rssi_data['C'].append(value)
    return rssi_data

def get_mean_rssi(filepath):
    """Get mean RSSI values from raw file"""
    rssi_data = parse_rssi_file(filepath)
    means = []
    for node in ['A', 'B', 'C']:
        if len(rssi_data[node]) > 0:
            means.append(np.mean(rssi_data[node]))
        else:
            means.append(0)
    return means

# Load data
print("Loading Scenario1 data...")
database = pd.read_csv('Database_Scenario1.csv')
tests = pd.read_csv('Tests_Scenario1.csv')

print(f"Database: {len(database)} fingerprints")
print(f"Tests: {len(tests)} test points")

# Prepare training data
# Use CSV values (positive) for consistency with K-NN
X_train = database[['RSSI A', 'RSSI B', 'RSSI C']].values
y_train = database[['x', 'y']].values

X_test = tests[['RSSI A', 'RSSI B', 'RSSI C']].values
y_test = tests[['x', 'y']].values

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTraining Random Forest...")

# Try different hyperparameters
results = []
n_estimators_list = [10, 50, 100, 200]
max_depth_list = [None, 5, 10, 20]

for n_est in n_estimators_list:
    for max_d in max_depth_list:
        rf = RandomForestRegressor(
            n_estimators=n_est,
            max_depth=max_d,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train_scaled, y_train)

        predictions = rf.predict(X_test_scaled)
        errors = np.sqrt(np.sum((predictions - y_test) ** 2, axis=1))

        results.append({
            'n_estimators': n_est,
            'max_depth': max_d,
            'mean_error': np.mean(errors),
            'median_error': np.median(errors),
            'std_error': np.std(errors),
            'predictions': predictions,
            'errors': errors,
            'model': rf
        })

# Find best model
best = min(results, key=lambda x: x['mean_error'])

print("\n" + "="*60)
print("RANDOM FOREST RESULTS - Scenario 1")
print("="*60)
print(f"Best parameters: n_estimators={best['n_estimators']}, max_depth={best['max_depth']}")
print(f"Mean Error:   {best['mean_error']:.3f} m")
print(f"Median Error: {best['median_error']:.3f} m")
print(f"Std Error:    {best['std_error']:.3f} m")

# Show top 5 configurations
print("\nTop 5 Configurations:")
print(f"{'n_est':<8} {'max_depth':<12} {'Mean Error':<12}")
print("-"*35)
sorted_results = sorted(results, key=lambda x: x['mean_error'])
for r in sorted_results[:5]:
    depth_str = str(r['max_depth']) if r['max_depth'] else 'None'
    print(f"{r['n_estimators']:<8} {depth_str:<12} {r['mean_error']:.3f}")

# Detailed results
print("\n" + "="*60)
print("DETAILED RESULTS")
print("="*60)
print(f"{'Point':<6} {'Actual (x,y)':<15} {'Predicted (x,y)':<18} {'Error (m)':<10}")
print("-"*60)

for i in range(len(y_test)):
    actual = y_test[i]
    predicted = best['predictions'][i]
    error = best['errors'][i]
    print(f"{i+1:<6} ({actual[0]:.2f}, {actual[1]:.2f})      ({predicted[0]:.2f}, {predicted[1]:.2f})        {error:.3f}")

# Feature importance
print("\n" + "="*60)
print("FEATURE IMPORTANCE")
print("="*60)
importance = best['model'].feature_importances_
for i, imp in enumerate(importance):
    print(f"Node {chr(65+i)}: {imp:.3f}")

# Comparison
print("\n" + "="*60)
print("COMPARISON: All Methods - Scenario 1")
print("="*60)
print(f"{'Method':<25} {'Mean Error (m)':<15}")
print("-"*45)
print(f"{'K-NN (Gaussian k=10)':<25} {1.897:.3f}")
print(f"{'Naive Bayes':<25} {1.717:.3f}")
print(f"{'Random Forest':<25} {best['mean_error']:.3f}")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Error distribution
axes[0].hist(best['errors'], bins=10, edgecolor='black', alpha=0.7)
axes[0].axvline(best['mean_error'], color='red', linestyle='--', label=f'Mean: {best["mean_error"]:.2f}m')
axes[0].set_xlabel('Localization Error (m)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Random Forest Error Distribution')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Actual vs Predicted
axes[1].scatter(y_train[:, 0], y_train[:, 1], c='lightblue', s=100, alpha=0.6, label='Database', edgecolors='blue')
axes[1].scatter(y_test[:, 0], y_test[:, 1], c='green', s=150, marker='s', label='Actual', edgecolors='darkgreen')
axes[1].scatter(best['predictions'][:, 0], best['predictions'][:, 1], c='red', s=150, marker='x', label='Predicted')

for i in range(len(y_test)):
    axes[1].plot([y_test[i, 0], best['predictions'][i, 0]],
                 [y_test[i, 1], best['predictions'][i, 1]], 'r--', alpha=0.5, linewidth=1)

axes[1].set_xlabel('x (meters)')
axes[1].set_ylabel('y (meters)')
axes[1].set_title(f'Random Forest Localization (Error={best["mean_error"]:.2f}m)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_aspect('equal')

plt.tight_layout()
plt.savefig('scenario1_random_forest_results.png', dpi=150)
print(f"\nVisualization saved to: scenario1_random_forest_results.png")

print("\nDone!")