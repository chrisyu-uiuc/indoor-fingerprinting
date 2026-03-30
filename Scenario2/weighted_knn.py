"""
Weighted K-NN Fingerprinting for Indoor Localization
Using Scenario2 BLE RSSI Dataset
With Feature Scaling and Gaussian Kernel
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load data
print("Loading Scenario2 data...")
database = pd.read_csv('Database_Scenario2.csv')
tests = pd.read_csv('Tests_Scenario2.csv')

print(f"Database: {len(database)} fingerprints")
print(f"Tests: {len(tests)} test points")

# Extract features (RSSI values) and labels (coordinates)
# Database
db_rssi_raw = database[['RSSI A', 'RSSI B', 'RSSI C']].values
db_coords = database[['x', 'y']].values

# Tests
test_rssi_raw = tests[['RSSI A', 'RSSI B', 'RSSI C']].values
test_coords = tests[['x', 'y']].values

# Feature Scaling
print("\nApplying Feature Scaling (StandardScaler)...")
scaler = StandardScaler()
scaler.fit(db_rssi_raw)

db_rssi = scaler.transform(db_rssi_raw)
test_rssi = scaler.transform(test_rssi_raw)

print(f"Original RSSI range: [{db_rssi_raw.min()}, {db_rssi_raw.max()}]")

def weighted_knn(test_sample, db_rssi, db_coords, k=3, kernel='gaussian', sigma=1.0):
    """
    Weighted K-NN for indoor localization with Gaussian or Inverse distance kernel
    """
    distances = np.sqrt(np.sum((db_rssi - test_sample) ** 2, axis=1))
    k_indices = np.argsort(distances)[:k]
    k_distances = distances[k_indices]
    k_coords = db_coords[k_indices]

    if kernel == 'gaussian':
        weights = np.exp(-(k_distances ** 2) / (2 * sigma ** 2))
    else:
        epsilon = 1e-10
        weights = 1.0 / (k_distances + epsilon)

    weights = weights / np.sum(weights)
    predicted_coords = np.sum(k_coords * weights[:, np.newaxis], axis=0)

    return predicted_coords, k_indices, k_distances

def evaluate_knn(db_rssi, db_coords, test_rssi, test_coords, k_values, kernel='gaussian', sigma=1.0):
    results = []
    for k in k_values:
        predictions = []
        for test_sample in test_rssi:
            pred_coords, _, _ = weighted_knn(test_sample, db_rssi, db_coords, k, kernel, sigma)
            predictions.append(pred_coords)
        predictions = np.array(predictions)

        errors = np.sqrt(np.sum((predictions - test_coords) ** 2, axis=1))
        results.append({
            'k': k,
            'mean_error': np.mean(errors),
            'median_error': np.median(errors),
            'max_error': np.max(errors),
            'min_error': np.min(errors),
            'std_error': np.std(errors),
            'predictions': predictions,
            'errors': errors
        })
    return results

# Test parameters
k_values = [1, 2, 3, 4, 5, 7, 10]
sigma_values = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

print(f"\nEvaluating Gaussian K-NN with k values: {k_values}")
print(f"Testing sigma values: {sigma_values}")

# Find best sigma
best_overall = {'mean_error': float('inf')}

for sigma in sigma_values:
    results = evaluate_knn(db_rssi, db_coords, test_rssi, test_coords, k_values, 'gaussian', sigma)
    best_for_sigma = min(results, key=lambda x: x['mean_error'])
    if best_for_sigma['mean_error'] < best_overall['mean_error']:
        best_overall = best_for_sigma
        best_overall['sigma'] = sigma

print(f"\nBest sigma = {best_overall['sigma']}")
results = evaluate_knn(db_rssi, db_coords, test_rssi, test_coords, k_values, 'gaussian', best_overall['sigma'])

# Print results
print("\n" + "="*60)
print("WEIGHTED K-NN RESULTS (Gaussian Kernel) - Scenario 2")
print("="*60)
print(f"{'k':<5} {'Mean Error (m)':<15} {'Median (m)':<12} {'Std (m)':<10} {'Max (m)':<10}")
print("-"*60)

for r in results:
    print(f"{r['k']:<5} {r['mean_error']:<15.3f} {r['median_error']:<12.3f} {r['std_error']:<10.3f} {r['max_error']:<10.3f}")

best_result = min(results, key=lambda x: x['mean_error'])
print("-"*60)
print(f"\nBest k = {best_result['k']} with mean error = {best_result['mean_error']:.3f} m (sigma={best_overall['sigma']})")

# Detailed results
print("\n" + "="*60)
print(f"DETAILED RESULTS FOR k={best_result['k']}")
print("="*60)
print(f"{'Point':<6} {'Actual (x,y)':<15} {'Predicted (x,y)':<18} {'Error (m)':<10}")
print("-"*60)

for i in range(len(test_coords)):
    actual = test_coords[i]
    predicted = best_result['predictions'][i]
    error = best_result['errors'][i]
    print(f"{i+1:<6} ({actual[0]:.2f}, {actual[1]:.2f})      ({predicted[0]:.2f}, {predicted[1]:.2f})        {error:.3f}")

# Compare with inverse distance
print("\n" + "="*60)
print("COMPARISON: Gaussian vs Inverse Distance")
print("="*60)

results_inv = evaluate_knn(db_rssi, db_coords, test_rssi, test_coords, k_values, 'inverse', 1.0)
best_inv = min(results_inv, key=lambda x: x['mean_error'])

print(f"{'Method':<20} {'k':<5} {'Mean Error (m)':<15}")
print("-"*40)
print(f"{'Gaussian':<20} {best_result['k']:<5} {best_result['mean_error']:<15.3f}")
print(f"{'Inverse Distance':<20} {best_inv['k']:<5} {best_inv['mean_error']:<15.3f}")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Error vs k
k_list = [r['k'] for r in results]
mean_errors = [r['mean_error'] for r in results]
std_errors = [r['std_error'] for r in results]

axes[0].errorbar(k_list, mean_errors, yerr=std_errors, marker='o', capsize=5, capthick=2)
axes[0].set_xlabel('k (Number of Neighbors)')
axes[0].set_ylabel('Mean Localization Error (m)')
axes[0].set_title('Weighted K-NN Performance (Scenario 2)')
axes[0].grid(True, alpha=0.3)

# Plot 2: Actual vs Predicted
axes[1].scatter(db_coords[:, 0], db_coords[:, 1], c='lightblue', s=100, alpha=0.6, label='Database', edgecolors='blue')
axes[1].scatter(test_coords[:, 0], test_coords[:, 1], c='green', s=150, marker='s', label='Actual', edgecolors='darkgreen')
predictions = best_result['predictions']
axes[1].scatter(predictions[:, 0], predictions[:, 1], c='red', s=150, marker='x', label='Predicted')

for i in range(len(test_coords)):
    axes[1].plot([test_coords[i, 0], predictions[i, 0]],
                 [test_coords[i, 1], predictions[i, 1]], 'r--', alpha=0.5, linewidth=1)

axes[1].set_xlabel('x (meters)')
axes[1].set_ylabel('y (meters)')
axes[1].set_title(f'Scenario 2: Room 5.8×5.3m (Error={best_result["mean_error"]:.2f}m)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_aspect('equal')

plt.tight_layout()
plt.savefig('scenario2_knn_results.png', dpi=150)
print(f"\nVisualization saved to: scenario2_knn_results.png")

print("\nDone!")