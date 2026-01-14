#include <filesystem>
#include <iostream>

#include "matrix.hpp"
#include "logistic_reg.hpp"

int main() {
    std::filesystem::path cwd = std::filesystem::current_path();
    std::filesystem::path filename = cwd / "datasets/breast_cancer.csv";
    matrix data = matrix(filename);

    matrix train_x, train_y, test_x, test_y;
    matrix::split_dataset(data, train_x, train_y, test_x, test_y);

    train_x.normalize();
    test_x.normalize();

    LogisticRegressor model;
    model.fit(train_x, train_y, 1000, 1e-12);

    matrix y_train_pred = model.predict(train_x);
    matrix y_test_pred = model.predict(test_x);

    LogisticRegressor::metrics train_score = LogisticRegressor::get_metrics(y_train_pred, train_y);
    LogisticRegressor::metrics test_score = LogisticRegressor::get_metrics(y_test_pred, test_y);

    train_score.display(std::cout);
    test_score.display(std::cout);
}
