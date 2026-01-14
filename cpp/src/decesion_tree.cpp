#include "decesion_tree.hpp"
#include <stdexcept>
#include <unordered_map>
#include <cmath>

double majority_class(matrix& y) {
    std::unordered_map<double, size_t> freq;
    for (size_t i = 0; i < y.get_dim().rows; ++i)
        freq[y.get(i, 0)]++;

    double best_class = y.get(0, 0);
    size_t best_count = 0;
    for (auto& p : freq) {
        if (p.second > best_count) {
            best_class = p.first;
            best_count = p.second;
        }
    }
    return best_class;
}


void DecesionTree::build_tree(matrix& _features, matrix& _ground_truth) {
    size_t feature_count = _features.get_dim().cols;
    size_t sample_count  = _features.get_dim().rows;

    if (_ground_truth.get_dim().rows != sample_count)
        throw std::invalid_argument("Ground truth must match number of samples");

    double base_entropy = entropy(_ground_truth);

    // Pure node thus leaf
    if (base_entropy == 0.0) {
        this->__root = node(true, -1, INVALID_LARGE, _ground_truth.get(0, 0));
        return;
    }

    double best_gain = -1.0;
    size_t best_feature = 0;
    double best_threshold = 0.0;

    // Try splitting on each feature
    for (size_t col = 0; col < feature_count; ++col) {
        matrix feature_col = matrix::slice(_features, {}, {col, col + 1});
        double threshold = feature_col.get_col_means().get(0, 0);

        std::vector<size_t> left_idx, right_idx;

        for (size_t i = 0; i < sample_count; ++i) {
            if (_features.get(i, col) <= threshold)
                left_idx.push_back(i);
            else
                right_idx.push_back(i);
        }

        if (left_idx.empty() || right_idx.empty())
            continue;

        matrix y_left({left_idx.size(), 1});
        matrix y_right({right_idx.size(), 1});

        for (size_t i = 0; i < left_idx.size(); ++i)
            y_left.set(i, 0, _ground_truth.get(left_idx[i], 0));

        for (size_t i = 0; i < right_idx.size(); ++i)
            y_right.set(i, 0, _ground_truth.get(right_idx[i], 0));

        double weighted_entropy =
            (left_idx.size()  / (double)sample_count) * entropy(y_left) +
            (right_idx.size() / (double)sample_count) * entropy(y_right);

        double info_gain = base_entropy - weighted_entropy;

        if (info_gain > best_gain) {
            best_gain = info_gain;
            best_feature = col;
            best_threshold = threshold;
        }
    }

    // No useful split thus leaf
    if (best_gain <= 0.0) {
        this->__root = node(
            true,
            -1,
            INVALID_LARGE,
            majority_class(_ground_truth)
        );
        return;
    }

    // Create internal node
    this->__root = node(false, best_feature, best_threshold, INVALID_LARGE);
}

