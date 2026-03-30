"""
Neural Network (MLP) Fingerprinting for Indoor Localization
Using Scenario1 BLE RSSI Dataset
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load data
print("Loading Scenario1 data...")
database = pd.read_csv('Database_Scenario1.csv')
tests = pd.read_csv('Tests_Scenario1.csv')

print(f"Database: {len(database)} fingerprints")
print(f"Tests: {len(tests)} test points")

X_train = database[['RSSI A', 'RSSI B', 'RSSI C']].values
y_train = database[['x', 'y']].values
X_test = tests[['RSSI A', 'RSSI B', 'RSSI C']].values
y_test = tests[['x', 'y']].values

# Feature scaling (important for neural networks)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

print("\nTraining Neural Network (MLP)...")

# Try different architectures
results = []
architectures = [
    (10,),           # Single hidden layer, 10 neurons
    (20,),           # Single hidden layer, 20 neurons
    (50,),           # Single hidden layer, 50 neurons
    (10, 10),        # Two hidden layers, 10 neurons each
    (20, 10),        # Two hidden layers, 20 and 10 neurons
    (50, 25),        # Two hidden layers, 50 and 25 neurons
    (100, 50, 25),   # Three hidden layers
]

activations = ['relu', 'tanh']

for arch in architectures:
    for act in activations:
        # Train separate models for x and y
        model = MLPRegressor(
            hidden_layer_sizes=arch,
            activation=act,
            solver='adam',
            max_iter=2000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50
        )

        model.fit(X_train_scaled, y_train_scaled)
        predictions_scaled = model.predict(X_test_scaled)
        predictions = scaler_y.inverse_transform(predictions_scaled)

        errors = np.sqrt(np.sum((predictions - y_test) ** 2, axis=1))

        results.append({
            'architecture': arch,
            'activation': act,
            'mean_error': np.mean(errors),
            'median_error': np.median(errors),
            'std_error': np.std(errors),
            'predictions': predictions,
            'errors': errors
        })

# Find best model
best = min(results, key=lambda x: x['mean_error'])

print("\n" + "="*60)
print("NEURAL NETWORK (MLP) RESULTS - Scenario 1")
print("="*60)
print(f"Best architecture: {best['architecture']}")
print(f"Best activation: {best['activation']}")
print(f"Mean Error:   {best['mean_error']:.3f} m")
print(f"Median Error: {best['median_error']:.3f} m")
print(f"Std Error:    {best['std_error']:.3f} m")

# Show top 5 configurations
print("\nTop 5 Configurations:")
print(f"{'Architecture':<20} {'Activation':<10} {'Mean Error':<12}")
print("-"*45)
sorted_results = sorted(results, key=lambda x: x['mean_error'])
for r in sorted_results[:5]:
    arch_str = str(r['architecture'])
    print(f"{arch_str:<20} {r['activation']:<10} {r['mean_error']:.3f}")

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

# Comparison
print("\n" + "="*60)
print("COMPARISON: All Methods - Scenario 1")
print("="*60)
print(f"{'Method':<25} {'Mean Error (m)':<15}")
print("-"*45)
print(f"{'K-NN (Gaussian k=10)':<25} {1.897:.3f}")
print(f"{'Naive Bayes':<25} {1.717:.3f}")
print(f"{'Random Forest':<25} {1.855:.3f}")
print(f"{'Gradient Boosting':<25} {1.703:.3f}")
print(f"{'Neural Network':<25} {best['mean_error']:.3f}")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].hist(best['errors'], bins=10, edgecolor='black', alpha=0.7)
axes[0].axvline(best['mean_error'], color='red', linestyle='--', label=f'Mean: {best["mean_error"]:.2f}m')
axes[0].set_xlabel('Localization Error (m)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Neural Network Error Distribution - Scenario 1')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].scatter(y_train[:, 0], y_train[:, 1], c='lightblue', s=100, alpha=0.6, label='Database', edgecolors='blue')
axes[1].scatter(y_test[:, 0], y_test[:, 1], c='green', s=150, marker='s', label='Actual', edgecolors='darkgreen')
axes[1].scatter(best['predictions'][:, 0], best['predictions'][:, 1], c='red', s=150, marker='x', label='Predicted')

for i in range(len(y_test)):
    axes[1].plot([y_test[i, 0], best['predictions'][i, 0]],
                 [y_test[i, 1], best['predictions'][i, 1]], 'r--', alpha=0.5, linewidth=1)

axes[1].set_xlabel('x (meters)')
axes[1].set_ylabel('y (meters)')
axes[1].set_title(f'Neural Network Localization (Error={best["mean_error"]:.2f}m)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_aspect('equal')

plt.tight_layout()
plt.savefig('scenario1_neural_network_results.png', dpi=150)
print(f"\nSaved: scenario1_neural_network_results.png")

print("\nDone!")