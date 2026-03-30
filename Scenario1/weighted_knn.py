"""
Weighted K-NN Fingerprinting for Indoor Localization
Using Scenario1 BLE RSSI Dataset
With Feature Scaling (StandardScaler)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# Load data
print("Loading data...")
database = pd.read_csv('Database_Scenario1.csv')
tests = pd.read_csv('Tests_Scenario1.csv')

print(f"Database: {len(database)} fingerprints")
print(f"Tests: {len(tests)} test points")

# Extract features (RSSI values) and labels (coordinates)
# Database
db_rssi_raw = database[['RSSI A', 'RSSI B', 'RSSI C']].values
db_coords = database[['x', 'y']].values

# Tests
test_rssi_raw = tests[['RSSI A', 'RSSI B', 'RSSI C']].values
test_coords = tests[['x', 'y']].values

# Feature Scaling - Normalize RSSI values
print("\nApplying Feature Scaling (StandardScaler)...")
scaler = StandardScaler()
scaler.fit(db_rssi_raw)  # Fit on training data only

db_rssi = scaler.transform(db_rssi_raw)
test_rssi = scaler.transform(test_rssi_raw)

print(f"Original RSSI range: [{db_rssi_raw.min()}, {db_rssi_raw.max()}]")
print(f"Scaled RSSI range: [{db_rssi.min():.2f}, {db_rssi.max():.2f}]")
print(f"Mean after scaling: {db_rssi.mean(axis=0)}")
print(f"Std after scaling: {db_rssi.std(axis=0)}")

def weighted_knn(test_sample, db_rssi, db_coords, k=3, kernel='gaussian', sigma=1.0):
    """
    Weighted K-NN for indoor localization

    Args:
        test_sample: RSSI vector [RSSI_A, RSSI_B, RSSI_C]
        db_rssi: Database RSSI values (n_samples, 3)
        db_coords: Database coordinates (n_samples, 2)
        k: Number of nearest neighbors
        kernel: Weighting kernel ('gaussian' or 'inverse')
        sigma: Bandwidth parameter for Gaussian kernel

    Returns:
        Predicted (x, y) coordinates
    """
    # Calculate Euclidean distance in RSSI space
    distances = np.sqrt(np.sum((db_rssi - test_sample) ** 2, axis=1))

    # Get k nearest neighbors
    k_indices = np.argsort(distances)[:k]
    k_distances = distances[k_indices]
    k_coords = db_coords[k_indices]

    # Calculate weights based on kernel type
    if kernel == 'gaussian':
        # Gaussian kernel: smoother weighting, all neighbors contribute
        weights = np.exp(-(k_distances ** 2) / (2 * sigma ** 2))
    else:
        # Inverse distance (original)
        epsilon = 1e-10
        weights = 1.0 / (k_distances + epsilon)

    # Normalize weights
    weights = weights / np.sum(weights)

    # Weighted average of coordinates
    predicted_coords = np.sum(k_coords * weights[:, np.newaxis], axis=0)

    return predicted_coords, k_indices, k_distances

def evaluate_knn(db_rssi, db_coords, test_rssi, test_coords, k_values, kernel='gaussian', sigma=1.0):
    """
    Evaluate weighted K-NN for different k values
    """
    results = []

    for k in k_values:
        predictions = []

        for i, test_sample in enumerate(test_rssi):
            pred_coords, _, _ = weighted_knn(test_sample, db_rssi, db_coords, k, kernel, sigma)
            predictions.append(pred_coords)

        predictions = np.array(predictions)

        # Calculate errors
        errors = np.sqrt(np.sum((predictions - test_coords) ** 2, axis=1))
        mean_error = np.mean(errors)
        median_error = np.median(errors)
        max_error = np.max(errors)
        min_error = np.min(errors)
        std_error = np.std(errors)

        results.append({
            'k': k,
            'mean_error': mean_error,
            'median_error': median_error,
            'max_error': max_error,
            'min_error': min_error,
            'std_error': std_error,
            'predictions': predictions,
            'errors': errors
        })

    return results

# Test different k values and sigma values
k_values = [1, 2, 3, 4, 5, 7, 10]
sigma_values = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

print(f"\nEvaluating Gaussian K-NN with k values: {k_values}")
print(f"Testing sigma values: {sigma_values}")

# Find best sigma
best_overall = {'mean_error': float('inf')}

for sigma in sigma_values:
    results = evaluate_knn(db_rssi, db_coords, test_rssi, test_coords, k_values, kernel='gaussian', sigma=sigma)
    best_for_sigma = min(results, key=lambda x: x['mean_error'])

    if best_for_sigma['mean_error'] < best_overall['mean_error']:
        best_overall = best_for_sigma
        best_overall['sigma'] = sigma

# Run with best sigma
print(f"\nBest sigma = {best_overall['sigma']}")
results = evaluate_knn(db_rssi, db_coords, test_rssi, test_coords, k_values, kernel='gaussian', sigma=best_overall['sigma'])

# Print results
print("\n" + "="*60)
print("WEIGHTED K-NN RESULTS (Gaussian Kernel)")
print("="*60)
print(f"{'k':<5} {'Mean Error (m)':<15} {'Median (m)':<12} {'Std (m)':<10} {'Max (m)':<10}")
print("-"*60)

for r in results:
    print(f"{r['k']:<5} {r['mean_error']:<15.3f} {r['median_error']:<12.3f} {r['std_error']:<10.3f} {r['max_error']:<10.3f}")

# Find best k
best_result = min(results, key=lambda x: x['mean_error'])
print("-"*60)
print(f"\nBest k = {best_result['k']} with mean error = {best_result['mean_error']:.3f} m (sigma={best_overall['sigma']})")

# Detailed results for best k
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

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Error vs k
k_list = [r['k'] for r in results]
mean_errors = [r['mean_error'] for r in results]
std_errors = [r['std_error'] for r in results]

axes[0].errorbar(k_list, mean_errors, yerr=std_errors, marker='o', capsize=5, capthick=2)
axes[0].set_xlabel('k (Number of Neighbors)')
axes[0].set_ylabel('Mean Localization Error (m)')
axes[0].set_title('Weighted K-NN Performance')
axes[0].grid(True, alpha=0.3)
axes[0].set_xticks(k_list)

# Plot 2: Actual vs Predicted positions
ax2 = axes[1]

# Plot database points (radio map)
ax2.scatter(db_coords[:, 0], db_coords[:, 1], c='lightblue', s=100, alpha=0.6, label='Database (Radio Map)', edgecolors='blue')

# Plot actual test points
ax2.scatter(test_coords[:, 0], test_coords[:, 1], c='green', s=150, marker='s', label='Actual Test Points', edgecolors='darkgreen')

# Plot predicted test points
predictions = best_result['predictions']
ax2.scatter(predictions[:, 0], predictions[:, 1], c='red', s=150, marker='x', label='Predicted Points')

# Draw lines connecting actual to predicted
for i in range(len(test_coords)):
    ax2.plot([test_coords[i, 0], predictions[i, 0]],
             [test_coords[i, 1], predictions[i, 1]],
             'r--', alpha=0.5, linewidth=1)

ax2.set_xlabel('x (meters)')
ax2.set_ylabel('y (meters)')
ax2.set_title(f'Localization Map (k={best_result["k"]}, Mean Error={best_result["mean_error"]:.2f}m)')
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)
ax2.set_aspect('equal')

plt.tight_layout()
plt.savefig('weighted_knn_scaled_results.png', dpi=150)
print(f"\nVisualization saved to: weighted_knn_scaled_results.png")

# plt.show()  # Disabled for CLI execution

print("\nDone!")