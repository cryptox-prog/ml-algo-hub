#pragma once

#include "matrix.hpp"
#include <stddef.h>
#include <vector>

#define INVALID_LARGE 99999999

class DecesionTree {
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
        matrix predict(matrix& _features);
        void build_tree(matrix& _features, matrix& _ground_truth);
        static metrics get_metrics(const matrix& _predictions, const matrix& _ground_truth);
    private:
        struct node {
            bool is_leaf;
            double value;
            size_t feature_idx;
            double threshold;
            node* left; // <
            node* right; // >=
            node(bool _is_leaf, size_t _feature_idx = -1, double _threshold = INVALID_LARGE, double _value = INVALID_LARGE) : is_leaf(_is_leaf), feature_idx(_feature_idx), threshold(_threshold) {
                if (this->is_leaf) value = _value;
            };
        };
        node __root;
        bool __is_built;
        double entropy(matrix& _classes);
};
