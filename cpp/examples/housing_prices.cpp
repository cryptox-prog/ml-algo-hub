#include <filesystem>
#include <iostream>

#include "matrix.hpp"
#include "linear_reg.hpp"

int main() {
    std::filesystem::path cwd = std::filesystem::current_path();
    std::filesystem::path filename = cwd / "datasets/california_housing.csv";
    matrix data = matrix(filename);

    matrix train_x, train_y, test_x, test_y;
    matrix::split_dataset(data, train_x, train_y, test_x, test_y);

    test_x.normalize();
    train_x.normalize();

    // Train the model
    LinearRegressor model;
    model.fit(train_x, train_y, 0.05, 3000);

    // Predict
    matrix y_train_pred = model.predict(train_x);
    matrix y_test_pred = model.predict(test_x);

    // Metrics
    double train_mse = model.mse(train_y, y_train_pred);
    double test_mse = model.mse(test_y, y_test_pred);

    double train_r2 = model.r2_score(train_y, y_train_pred);
    double test_r2 = model.r2_score(test_y, y_test_pred);

    std::cout << "Train MSE: " << train_mse << std::endl;
    std::cout << "Test MSE: " << test_mse << std::endl;
    std::cout << "Train R2 Score: " << train_r2 << std::endl;
    std::cout << "Test R2 Score: " << test_r2 << std::endl;

    return 0;
}
