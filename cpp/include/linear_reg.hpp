#pragma once

#include "matrix.hpp"

class LinearRegressor {
    public:
        LinearRegressor();

        void fit(const matrix& _features, const matrix& _ground_truth, double _learning_rate = 0.01, size_t _epochs = 1000);
        matrix predict(const matrix& _features) const;

        double mse(const matrix& _ground_truth, const matrix& _predictions) const;
        double r2_score(const matrix& _ground_truth, const matrix& _predictions) const;

    private:
        matrix __theta;
        bool __is_fitted;
        
        matrix add_bias(const matrix& _features) const;
};
