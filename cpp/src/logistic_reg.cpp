#include "logistic_reg.hpp"
#include <math.h>

LogisticRegressor::LogisticRegressor() : __is_fitted(false) {}

matrix LogisticRegressor::add_bias(const matrix& _features) const {
    matrix x_bias = _features;
    x_bias.insert_col(0, 1.0);
    return x_bias;
}

matrix LogisticRegressor::sigmoid(const matrix& _features) const {
    matrix x_bias = add_bias(_features);
    matrix prod = matrix::mat_mul(x_bias, this->__theta);

    for (size_t i = 0; i < prod.get_dim().rows; ++i) {
        double data = 1 / (1 + std::exp(-prod.get(i, 0)));
        prod.set(i, 0, data);
    }
    return prod;
}

matrix LogisticRegressor::predict(const matrix& _features) const {
    if (!(this->__is_fitted)) throw std::logic_error("The model has not yet been fitted");
    matrix prob = sigmoid(_features);
    matrix res(prob.get_dim());

    for (size_t i = 0; i < prob.get_dim().rows; ++i) {
        double p = prob.get(i, 0);
        res.set(i, 0, p >= 0.5 ? 1.0 : 0.0);
    }

    return res;
}

matrix LogisticRegressor::cost_gradient(const matrix& _features, const matrix& _ground_truth) const {
    matrix predictions = sigmoid(_features);
    matrix prediction_ground_truth = matrix::addition(predictions, matrix::negate(_ground_truth));
    matrix x_bias = add_bias(_features);
    matrix gradient = matrix::mat_mul(matrix::transpose(x_bias), prediction_ground_truth);
    return gradient;
}

matrix LogisticRegressor::compute_hessian(const matrix& _features) const {
    matrix predictions = sigmoid(_features);
    matrix x_bias = add_bias(_features);
    matrix diag_R = matrix({predictions.get_dim().rows, predictions.get_dim().rows});
    for (size_t i = 0; i < diag_R.get_dim().rows; ++i) {
        double data = predictions.get(i, 0) * (1 - predictions.get(i, 0));
        diag_R.set(i, i, data);
    }
    matrix hessian = matrix::mat_mul(matrix::mat_mul(matrix::transpose(x_bias), diag_R), x_bias);
    for (size_t i = 0; i < hessian.get_dim().rows; ++i) hessian.set(i, i, hessian.get(i, i) + 1e-6);
    return hessian;
}

void LogisticRegressor::fit(const matrix& _features, const matrix& _ground_truth, size_t _max_iter, double _tolerence) {
    matrix x_bias = add_bias(_features);
    size_t feature_count = x_bias.get_dim().cols;
    this->__theta = matrix({feature_count, 1}, 0.0);
    for (size_t i = 0; i < _max_iter; ++i) {
        matrix grad = cost_gradient(_features, _ground_truth);
        matrix hessian = compute_hessian(_features);

        matrix hess_inv = matrix::inverse(hessian);
        matrix step = matrix::mat_mul(hess_inv, grad);
        this->__theta = matrix::addition(this->__theta, matrix::negate(step));
        if (step.norm() < _tolerence) break;
    }
    this->__is_fitted = true;
}

LogisticRegressor::metrics LogisticRegressor::get_metrics(const matrix& _predictions, const matrix& _ground_truth) {
    if (_predictions.get_dim() != _ground_truth.get_dim()) throw std::invalid_argument("The dimensions of the pedictions and ground truth must match");
    size_t TP = 0, TN = 0, FP = 0, FN = 0;
    LogisticRegressor::metrics res = {0.0, 0.0, 0.0, 0.0, 0.0};
    for (size_t i = 0; i < _predictions.get_dim().rows; ++i) {
        for (size_t j = 0; j < _predictions.get_dim().cols; ++j) {
            if (_predictions.get(i, j) == _ground_truth.get(i, j) && _predictions.get(i, j) == 1) {
                ++TP;
            } else if (_predictions.get(i, j) == _ground_truth.get(i, j) && _predictions.get(i, j) == 0) {
                ++TN;
            } else if (_predictions.get(i, j) != _ground_truth.get(i, j) && _predictions.get(i, j) == 1) {
                ++FP;
            } else if (_predictions.get(i, j) != _ground_truth.get(i, j) && _predictions.get(i, j) == 0) {
                ++FN;
            }
        }
    }

    res.accuracy   = static_cast<double>(TP + TN) / static_cast<double>(TP + FN + TN + FP);
    res.precesion  = (TP + FP) ? static_cast<double>(TP) / static_cast<double>(TP + FP) : 0.0;
    res.recall     = (TP + FN) ? static_cast<double>(TP) / static_cast<double>(TP + FN) : 0.0;
    res.f1_score   = (res.precesion + res.recall) ? (2.0 * res.precesion * res.recall) / (res.precesion + res.recall) : 0.0;
    res.specificity= (TN + FP) ? static_cast<double>(TN) / static_cast<double>(TN + FP) : 0.0;

    return res;
}
