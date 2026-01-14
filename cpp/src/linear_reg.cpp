#include "linear_reg.hpp"
#include <random>
#include <cmath>
#include <stdexcept>
#include <iostream>

LinearRegressor::LinearRegressor() : __is_fitted(false) {}

matrix LinearRegressor::add_bias(const matrix& _features) const {
    matrix x_bias = _features;
    x_bias.insert_col(1, 1.0);
    return x_bias;
}

void LinearRegressor::fit(const matrix& _features, const matrix& _ground_truth, double _learning_rate, size_t _epochs) {
    matrix x_bias = add_bias(_features);
    size_t m = x_bias.get_dim().rows;
    size_t n = x_bias.get_dim().cols;

    this->__theta = matrix({n, 1});
    for (size_t i = 0; i < n; ++i) {
        this->__theta.set(i, 0, 0.0);  // initialize weights to 0
    }

    for (size_t epoch = 0; epoch < _epochs; ++epoch) {

        matrix y_pred = matrix::mat_mul(x_bias, this->__theta); // (m x 1)
        matrix error = matrix::addition(y_pred, matrix::negate(_ground_truth)); // (m x 1)

        // Compute gradient: (X transpose x error) / m
        matrix grad = matrix::mat_mul(matrix::transpose(x_bias), error); // (n x 1)
        grad = matrix::scalar_mul(grad, 1.0 / static_cast<double>(m));

        // Update theta: theta = theta - learning_rate x grad
        matrix update = matrix::scalar_mul(grad, _learning_rate);
        this->__theta = matrix::addition(this->__theta, matrix::negate(update));

        if (epoch % 100 == 0) {
            matrix y_pred = matrix::mat_mul(x_bias, this->__theta);
            double loss = mse(_ground_truth, y_pred);
            std::cout << "Epoch " << epoch << " | MSE: " << loss << "\n";
        }
        
    }

    this->__is_fitted = true;
}

matrix LinearRegressor::predict(const matrix& _features) const {
    if (!this->__is_fitted) {
        throw std::logic_error("Model is not fitted yet.");
    }
    matrix x_bias = add_bias(_features);
    return matrix::mat_mul(x_bias, this->__theta);
}

double LinearRegressor::mse(const matrix& _ground_truth, const matrix& _predictions) const {
    if (_ground_truth.get_dim() != _predictions.get_dim()) {
        throw std::invalid_argument("Dimension mismatch for MSE");
    }

    double error_sum = 0.0;
    for (size_t i = 0; i < _ground_truth.get_dim().rows; ++i) {
        double diff = _ground_truth.get(i, 0) - _predictions.get(i, 0);
        error_sum += diff * diff;
    }

    return error_sum / _ground_truth.get_dim().rows;
}

double LinearRegressor::r2_score(const matrix& _ground_truth, const matrix& _predictions) const {
    double mean = 0.0;
    size_t n = _ground_truth.get_dim().rows;

    for (size_t i = 0; i < n; ++i) {
        mean += _ground_truth.get(i, 0);
    }
    mean /= static_cast<double>(n);

    double ss_tot = 0.0, ss_res = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double true_val = _ground_truth.get(i, 0);
        double pred_val = _predictions.get(i, 0);
        ss_tot += (true_val - mean) * (true_val - mean);
        ss_res += (true_val - pred_val) * (true_val - pred_val);
    }

    return 1.0 - (ss_res / ss_tot);
}
