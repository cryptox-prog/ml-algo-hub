#pragma once

#include <stddef.h>

#include "matrix.hpp"

class LogisticRegressor {
    public:
        typedef struct {
            double accuracy; double precesion; double recall; double f1_score; double specificity;
            void display(std::ostream& _out_stream) const {
                _out_stream << "Accuracy: " << this->accuracy << std::endl;
                _out_stream << "Precesion: " << this->precesion << std::endl;
                _out_stream << "Recall: " << this->recall << std::endl;
                _out_stream << "F1 Score: " << this->f1_score << std::endl;
                _out_stream << "Specificity: " << this->specificity << std::endl;   
            }
        } metrics;

        LogisticRegressor();

        void fit(const matrix& _features, const matrix& _ground_truth, size_t _max_iter, double _tolerence);
        matrix predict(const matrix& _features) const;
        static metrics get_metrics(const matrix& _predictions, const matrix& _ground_truth);
    private:
        matrix __theta;
        bool __is_fitted;

        matrix add_bias(const matrix& _features) const;
        matrix sigmoid(const matrix& _features) const;
        matrix cost_gradient(const matrix& _features, const matrix& _ground_truth) const;
        matrix compute_hessian(const matrix& _features) const;
};
