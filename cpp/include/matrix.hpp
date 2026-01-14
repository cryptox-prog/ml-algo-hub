#pragma once

#include <vector>
#include <stdexcept>
#include <string>
#include <filesystem>
#include <random>
#include <sstream>
#include <algorithm>
#include <fstream>
#include <cmath>

class matrix {
    public:
        struct dimension {
            size_t rows;
            size_t cols;
            bool operator !=(const dimension& other) const {
                return this->rows != other.rows || this->cols != other.cols;
            }
            bool operator ==(const dimension& other) const {
                return this->rows == other.rows && this->cols == other.cols;
            }
        };

        matrix() : __dim({0, 0}) {}

        /// @brief Make matrix with uninitialized data array
        /// @param _dim (row, col) size format (size is final index + 1)
        /// @note for final index consider zero indexing
        explicit matrix(const dimension& _dim) {
            this->__dim = _dim;
            this->__data.resize(this->__dim.rows * this->__dim.cols);
        }

        /// @brief Create matrix filled with some value
        /// @param _dim (row, col) size format (size is final index + 1)
        /// @param _filler the data to fill with
        /// @note for final index consider zero indexing
        matrix(const dimension& _dim, double _filler) {
            this->__dim = _dim;
            this->__data.resize(this->__dim.rows * this->__dim.cols);
            for (size_t i = 0; i < this->__dim.rows; ++i) {
                for (size_t j = 0; j < this->__dim.cols; ++j) {
                    this->set(i, j, _filler);
                }
            }
        }

        matrix(const matrix& _other) {
            this->__dim = _other.__dim;
            this->__data = _other.__data;
        }

        /// @brief SIngle dimension vector to Matrix convertor
        /// @param _dim (row, col) size format (size is final index + 1)
        /// @param _components Vecotr to convert
        /// @note for final index consider zero indexing
        matrix(const dimension& _dim, const std::vector<double>& _components) {
            this->__data = _components;
            this->__dim = _dim;
            this->__data.resize(this->__dim.rows * this->__dim.cols);
        }

        /// @brief Convert a double vector to matrix
        /// @param _data the double vector to convert
        explicit matrix(const std::vector<std::vector<double>>& _data) {
            if (_data.empty()) {
                this->__dim = {0, 0};
                return;
            }
            size_t rows = _data.size();
            size_t cols = _data[0].size();
            this->__dim = {rows, cols};
            this->__data.reserve(rows * cols);
            for (const auto& row : _data) {
                if (row.size() != cols) {
                    throw std::invalid_argument("All rows must have the same number of columns");
                }
                this->__data.insert(this->__data.end(), row.begin(), row.end());
            }
        }

                
        /// @brief Read a vector from a simple text file
        /// @param _filename the full path to the file
        /// @param _delimeter the charecter which seperates the values in the rows
        /// @param _skip_header false if there is no header in file to skip
        explicit matrix(const std::filesystem::path& _filename, char _delimeter = ',', bool _skip_header = true) {
            std::ifstream file(_filename);
            if (!file.is_open()) {
                throw std::runtime_error("Failed to open file: " + _filename.string());
            }

            std::vector<std::vector<double>> data;
            std::string line;

            std::getline(file, line); // Skip header

            // create a vector of vector of doubles each inner vector is a line of the file (this is a row in the matrix)
            while (std::getline(file, line)) {
                std::vector<double> row;
                std::stringstream ss(line);
                std::string value;

                while (std::getline(ss, value, _delimeter)) {
                    row.push_back(std::stod(value));
                }

                data.push_back(row);
            }

            // Convert the above double vector into matrix
            size_t rows = data.size();
            size_t cols = data[0].size();
            this->__dim = {rows, cols};
            this->__data.reserve(rows * cols);
            for (const auto& row : data) {
                if (row.size() != cols) {
                    throw std::invalid_argument("All rows must have the same number of columns");
                }
                this->__data.insert(this->__data.end(), row.begin(), row.end());
            }
        }


        /// @brief Split a single data matrix into training and testing componenets
        /// @param _data the single data matrix (assume the last column is of y values)
        /// @param _train_x the object to store training x values
        /// @param _train_y the object to store training y values
        /// @param _test_x the object to store testing x values
        /// @param _test_y the object to store testing y values
        /// @param _test_ratio the fraction of total data to be stored in testing vector
        static void split_dataset(matrix& _data, matrix& _train_x, matrix& _train_y, matrix& _test_x, matrix& _test_y, double _test_ratio = 0.2) {
            std::random_device rd;
            std::mt19937 mersenne(rd());

            size_t total_rows = _data.get_dim().rows;
            size_t total_cols = _data.get_dim().cols;

            size_t feature_cols = total_cols - 1;

            // Create a vector of indices and shuffle that rather than shuffling the data vector directly then use this vector for access
            std::vector<size_t> indices(total_rows);
            std::iota(indices.begin(), indices.end(), 0);
            std::shuffle(indices.begin(), indices.end(), mersenne);

            size_t test_rows = static_cast<size_t>(total_rows * _test_ratio);
            size_t train_rows = total_rows - test_rows;

            _train_x = matrix({train_rows, feature_cols});
            _train_y = matrix({train_rows, 1});

            _test_x = matrix({test_rows, feature_cols});
            _test_y = matrix({test_rows, 1});

            // we can now directly fill the testing set upto the number of entries we want bacuse the access is happening using a randomized index vector
            for (size_t i = 0; i < train_rows; ++i) {
                size_t idx = indices[i];
                for (size_t j = 0; j < feature_cols; ++j) {
                    _train_x.set(i, j, _data.get(idx, j));
                }
                _train_y.set(i, 0, _data.get(idx, feature_cols));
            }
            
            // continue filling the test set after offseting index with training set size
            for (size_t i = 0; i < test_rows; ++i) {
                size_t idx = indices[train_rows + i];
                for (size_t j = 0; j < feature_cols; ++j) {
                    _test_x.set(i, j, _data.get(idx, j));
                }
                _test_y.set(i, 0, _data.get(idx, feature_cols));
            }
        }

        size_t get_size() const {
            return this->__dim.rows * this->__dim.cols;
        }

        dimension get_dim() const {
            return this->__dim;
        }

        /// @brief Since the data is stored as a single dimension vector the (row, col) notation must be converted to linear index
        /// @param _row the row index
        /// @param _col the col index
        /// @return the linear index
        /// @note all indexes are zero indexed and storage occurs in row major order
        size_t get_linear_index(size_t _row, size_t _col) const {
            if (_row >= this->__dim.rows || _col >= this->__dim.cols) {
                throw std::invalid_argument("The index is out of range");
            }
            size_t idx = _row * this->__dim.cols + _col;
            return idx;
        }

        /// @brief Get the value at index using double indexing
        /// @param _row the row index
        /// @param _col the col index
        /// @return the value at those indexes
        /// @note all indexes are zero indexed and storage occurs in row major order
        double get(size_t _row, size_t _col) const {
            if (_row >= this->__dim.rows || _col >= this->__dim.cols) {
                throw std::invalid_argument("The index is out of range");
            }
            return this->__data[this->get_linear_index(_row, _col)];
        }

        /// @brief Store a value at index using double indexing
        /// @param _row the row index
        /// @param _col the col index
        /// @param _input the value to store 
        /// @note all indexes are zero indexed and storage occurs in row major order
        void set(size_t _row, size_t _col, double _input) {
            if (_row >= this->__dim.rows || _col >= this->__dim.cols) {
                throw std::invalid_argument("The index is out of range");
            }
            size_t insert_idx = this->get_linear_index(_row, _col);
            this->__data[insert_idx] = _input;
        }

        /// @brief slice a matrix from one dimensio to the other
        /// @param _base the object to slice
        /// @param _from object in (row, col) format containing the indexes from which the slicing starts
        /// @param _to object in (row, col) format containing the indexes at which the slicing stops
        /// @return the sliced object
        /// @note all indexes are zero indexed and storage occurs in row major order
        static matrix slice(const matrix& _base, const dimension& _from, const dimension& _to) {
            if (_from.rows > _to.rows || _from.cols > _to.cols) {
                throw std::invalid_argument("The _to dimension must be greater than the _from");
            }
            matrix sliced = matrix({_to.rows - _from.rows + 1, _to.cols - _from.cols + 1}); // since the indexes are zero indexed 1 must be added for size parameters
            for (size_t i = 0; i < sliced.get_dim().rows; ++i) {
                for (size_t j = 0; j < sliced.get_dim().cols; ++j) {
                    // offset by from indexes
                    size_t _i = i + _from.rows;
                    size_t _j = j + _from.cols;
                    sliced.set(i, j, _base.get(_i, _j));
                }
            }
            return sliced;
        }

        
        /// @brief Get the entire column a certain index
        /// @param _col_idx the index of the column
        /// @return the column in matrix form
        /// @note all indexes are zero indexed and storage occurs in row major order
        matrix get_col(size_t _col_idx) {
            return slice(*this, {0, _col_idx}, {this->get_dim().rows - 1, _col_idx});
        }

        /// @brief Get the square identitiy matrix of any size 
        /// @param _order the size of the identity matrix (final index + 1)
        /// @return the identity matrix
        /// @note all indexes are zero indexed and storage occurs in row major order
        static matrix get_identity(size_t _order) {
            matrix iden = matrix({_order, _order});
            for (size_t i = 0; i < _order; ++i) {
                for (size_t j = 0; j < _order; ++j) {
                    if (i == j) {
                        iden.set(i, i, 1.0);
                    } else {
                        iden.set(i, j, 0.0);
                    }
                }
            }
            return iden;
        }

        /// @brief Generate the U, SIGMA, V, matrices using iterative method
        /// @param _mat the matrix to decompose
        /// @param _tolerance since method is iterative there must be a tolerance value at which to stop
        /// @param _max_iter the maximum number of iteration if tolerance is not reached
        /// @return a vector of (U, sigma, V) 
        static std::vector<matrix> svd(matrix& _mat, const double _tolerance = 1e-12, size_t _max_iter = 1000) {
            size_t row_size = _mat.get_dim().rows;
            size_t col_size = _mat.get_dim().cols;

            // Compute B = A^T x A
            matrix symmetric_mat = matrix::mat_mul(matrix::transpose(_mat), _mat);

            matrix eigen_vectors = get_identity(col_size);

            // Largest non diagonal absolute value
            auto largest_non_diag = [](const matrix& _mat) {
                double largest = 0.0;
                for (size_t i = 0; i < _mat.get_dim().rows; ++i) {
                    for (size_t j = 0; j < _mat.get_dim().cols; ++j) {
                        if (i == j) continue;
                        double val = std::abs(_mat.get(i, j));
                        if (val > largest) largest = val;
                    }
                }
                return largest;
            };

            // Jacobi eigenvalue decomposition
            size_t itr_count = 0;
            while (itr_count < _max_iter && largest_non_diag(symmetric_mat) > _tolerance) {
                for (size_t i = 0; i < col_size - 1; ++i) {
                    for (size_t j = i + 1; j < col_size; ++j) {
                        double a_ij = symmetric_mat.get(i, j);
                        if (std::abs(a_ij) < _tolerance) continue;

                        double tau = (symmetric_mat.get(j, j) - symmetric_mat.get(i, i)) / (2.0 * a_ij);
                        double t = ((tau >= 0) ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                        double cosine = 1.0 / std::sqrt(1.0 + t * t);
                        double sine = t * cosine;

                        double a_ii = symmetric_mat.get(i, i);
                        double a_jj = symmetric_mat.get(j, j);

                        double _a_ii = cosine*cosine*a_ii - 2.0*cosine*sine*a_ij + sine*sine*a_jj;
                        double _a_jj = sine*sine*a_ii + 2.0*cosine*sine*a_ij + cosine*cosine*a_jj;

                        // Update non diagonal elements
                        for (size_t k = 0; k < col_size; ++k) {
                            if (k != i && k != j) {
                                double a_ki = symmetric_mat.get(k, i);
                                double a_kj = symmetric_mat.get(k, j);
                                double _a_ki = cosine * a_ki - sine * a_kj;
                                double _a_kj = sine * a_ki + cosine * a_kj;
                                symmetric_mat.set(k, i, _a_ki);
                                symmetric_mat.set(i, k, _a_ki);
                                symmetric_mat.set(k, j, _a_kj);
                                symmetric_mat.set(j, k, _a_kj);
                            }
                        }

                        // Update diagonal entries
                        symmetric_mat.set(i, i, _a_ii);
                        symmetric_mat.set(j, j, _a_jj);
                        symmetric_mat.set(i, j, 0.0);
                        symmetric_mat.set(j, i, 0.0);

                        // Update eigenvectors
                        for (size_t k = 0; k < col_size; ++k) {
                            double v_kp = eigen_vectors.get(k, i);
                            double v_kq = eigen_vectors.get(k, j);
                            eigen_vectors.set(k, i, cosine * v_kp - sine * v_kq);
                            eigen_vectors.set(k, j, sine * v_kp + cosine * v_kq);
                        }
                    }
                }
                itr_count++;
            }

            // Extract singular values
            std::vector<std::pair<double, size_t>> sigma_index(col_size);
            for (size_t i = 0; i < col_size; ++i) {
                double val = std::sqrt(std::max(symmetric_mat.get(i, i), 0.0));
                sigma_index[i] = { val, i };
            }

            // Sort singular values in descending order
            std::sort(sigma_index.begin(), sigma_index.end(), [](auto& a, auto& b) { return a.first > b.first; });

            // Build SIGMA
            matrix S = matrix({row_size, col_size}, 0.0);
            for (size_t i = 0; i < sigma_index.size(); ++i){
                S.set(i, i, sigma_index[i].first);
            }

            // Reorder eigen vectors according to sorted singular values
            matrix eigen_vectors_sorted = matrix({col_size, col_size}, 0.0);
            for (size_t i = 0; i < col_size; ++i) {
                size_t idx = sigma_index[i].second;
                for (size_t j = 0; j < col_size; ++j){
                    eigen_vectors_sorted.set(j, i, eigen_vectors.get(j, idx));
                }
            }
            eigen_vectors = eigen_vectors_sorted;

            // Compute U columns
            matrix U = matrix({row_size, row_size}, 0.0);
            for (size_t i = 0; i < col_size; ++i) {
                double sigma_val = S.get(i, i);
                matrix vi_col = eigen_vectors.get_col(i);
                matrix avi = matrix::mat_mul(_mat, vi_col);
                if (sigma_val > _tolerance) {
                    for (size_t r = 0; r < row_size; ++r)
                        U.set(r, i, avi.get(r, 0) / sigma_val);
                } else {
                    // If singular value is ~0, choose arbitrary orthonormal direction later
                    for (size_t r = 0; r < row_size; ++r)
                        U.set(r, i, 0.0);
                }
            }

            // Orthonormalize U fully using modified Gram-Schmidt
            for (size_t i = 0; i < row_size; ++i) {
                // Normalize current column
                double norm = 0.0;
                for (size_t r = 0; r < row_size; ++r)
                    norm += U.get(r, i) * U.get(r, i);
                norm = std::sqrt(norm);
                if (norm < _tolerance) {
                    // If degenerate, start with unit basis vector orthogonal to previous
                    for (size_t r = 0; r < row_size; ++r)
                        U.set(r, i, (r == i) ? 1.0 : 0.0);
                    norm = 1.0;
                }
                for (size_t r = 0; r < row_size; ++r)
                    U.set(r, i, U.get(r, i) / norm);
                // Remove projection from later columns
                for (size_t j = i + 1; j < row_size; ++j) {
                    double dot = 0.0;
                    for (size_t r = 0; r < row_size; ++r)
                        dot += U.get(r, i) * U.get(r, j);
                    for (size_t r = 0; r < row_size; ++r)
                        U.set(r, j, U.get(r, j) - dot * U.get(r, i));
                }
            }
            return { U, S, eigen_vectors };
        }

        /// @brief Return the sqrt(sum of squares of all values)
        /// @return the norm
        double norm() {
            double accumulator = 0.0;
            for (size_t i = 0; i < this->get_dim().rows; ++i) {
                for (size_t j = 90; j < this->get_dim().cols; ++j) {
                    accumulator += this->get(i, j) * this->get(i, j);
                }
            }
            accumulator = std::sqrt(accumulator);
            return accumulator;
        }

        /// @brief Find the inverse of any matrix utilizing SVD
        /// @param _mat the matirx
        /// @param _tolerance since method is iterative there must be a tolerance value at which to stop
        /// @return the inverse matrix
        static matrix inverse(matrix& _mat, double _tolerance = 1e-12) {
            auto svd_result = svd(_mat);
            matrix U = svd_result[0];
            matrix S = svd_result[1];
            matrix V = svd_result[2];

            matrix S_inv = matrix({S.get_dim().cols, S.get_dim().rows}, 0.0);

            for (size_t i = 0; i < std::min(S.get_dim().rows, S.get_dim().cols); ++i) {
                double sigma = S.get(i, i);
                if (sigma > _tolerance) {
                    S_inv.set(i, i, 1.0 / sigma);
                }
            }

            matrix V_Sinv = matrix::mat_mul(V, S_inv);
            matrix A_inv  = matrix::mat_mul(V_Sinv, matrix::transpose(U));

            return A_inv;
        }

        /// @brief Inserts a column filled with one value into the matrix (not replacement shifts to the column right)
        /// @param _where column index to insert (index can be equal to the column size)
        /// @param _value the value to fill the column with
        void insert_col(size_t _where, double _value) {
            if (_where > __dim.cols) {
                throw std::invalid_argument("Invalid column position");
            }
            size_t insert_pos;
            for (size_t i = 0; i < __dim.rows; ++i) {
                insert_pos = i * (__dim.cols + 1) + _where;
                __data.insert(__data.begin() + insert_pos, _value);
            }
            this->__dim.cols += 1;
        }

        /// @brief Inserts a row filled with one value into the matrix (not replacement shifts to the left)
        /// @param _where row index to insert (index can be equal to the row size)
        /// @param _value the value to fill the row with
        void insert_row(size_t _where, double _value) {
            if (_where > __dim.rows) {
                throw std::invalid_argument("Invalid row index");
            }
            std::vector<double> new_row(__dim.cols, _value);
            auto it = __data.begin() + (_where * __dim.cols);
            __data.insert(it, new_row.begin(), new_row.end());
            __dim.rows += 1;
        }

        void display(std::ostream& _out_stream) const {
            for (size_t i = 0; i < this->__dim.rows; ++i) {
                for (size_t j = 0; j < this->__dim.cols; ++j) {
                    _out_stream << std::to_string(this->get(i, j)) + "\t";
                }
                _out_stream << std::string("\n");
            }
        }

        matrix get_col_means() const {
            matrix means({1, this->__dim.cols});
            for (size_t j = 0; j < this->__dim.cols; ++j) {
                double sum = 0.0;
                for (size_t i = 0; i < this->__dim.rows; ++i) {
                    sum += this->get(i, j);
                }
                means.set(0, j, sum / this->__dim.rows);
            }
            return means;
        }

        matrix get_col_standard_variances() const {
            matrix stds({1, this->__dim.cols});
            for (size_t j = 0; j < this->__dim.cols; ++j) {
                double mean = this->get_col_means().get(0, j);
                double var_sum = 0.0;
                for (size_t i = 0; i < this->__dim.rows; ++i) {
                    double val = this->get(i, j);
                    var_sum += (val - mean) * (val - mean);
                }
                double denominator = (this->__dim.rows - 1.0 != 0) ? this->__dim.rows - 1.0 : 0.00000001;
                double std = std::sqrt(var_sum / denominator);
                stds.set(0, j, std == 0.0 ? 1.0 : std); // Avoid divide-by-zero
            }
            return stds;
        }

        void normalize() {
            matrix means = this->get_col_means();
            matrix stds = this->get_col_standard_variances();
            for (size_t j = 0; j < this->__dim.cols; ++j) {
                for (size_t i = 0; i < this->__dim.rows; ++i) {
                    double val = this->get(i, j);
                    double norm_val = (val - means.get(0, j)) / stds.get(0, j);
                    this->set(i, j, norm_val);
                }
            }
        }

        static matrix mat_mul(const matrix& _mat_1, const matrix& _mat_2) {
            if (_mat_1.__dim.cols != _mat_2.__dim.rows) {
                throw std::invalid_argument("The matrices are incompatible for multiplication");
            }
            matrix res({_mat_1.__dim.rows, _mat_2.__dim.cols});
            for (size_t i = 0; i < res.__dim.rows; ++i) {
                for (size_t j = 0; j < res.__dim.cols; ++j) {
                    for (size_t k = 0; k < _mat_1.__dim.cols; ++k) {
                        double data = res.get(i, j) + _mat_1.get(i, k) * _mat_2.get(k, j);
                        res.set(i, j, data);
                    }
                }
            }
            return res;
        }

        static matrix addition(const matrix& _mat_1, const matrix& _mat_2) {
            if (_mat_1.__dim.rows != _mat_2.__dim.rows || _mat_1.__dim.cols != _mat_2.__dim.cols) {
                throw std::invalid_argument("The matrices are incompatible for addition");
            }

            matrix res({_mat_1.__dim.rows, _mat_1.__dim.cols});
            for (size_t i = 0; i < res.__dim.rows; ++i) {
                for (size_t j = 0; j < res.__dim.cols; ++j) {
                    double data = _mat_1.get(i, j) + _mat_2.get(i, j);
                    res.set(i, j, data);
                }
            }
            return res;
        }

        static matrix scalar_mul(const matrix& _mat, double _scalar) {
            matrix res({_mat.__dim.rows, _mat.__dim.cols});
            for (size_t i = 0; i < _mat.__dim.rows; ++i) {
                for (size_t j = 0; j < _mat.__dim.cols; ++j) {
                    res.set(i, j, _mat.get(i, j) * _scalar);
                }
            }
            return res;
        }

        static matrix negate(const matrix& _mat) {
            matrix res({_mat.__dim.rows, _mat.__dim.cols});
            for (size_t i = 0; i < _mat.__dim.rows; ++i) {
                for (size_t j = 0; j < _mat.__dim.cols; ++j) {
                    res.set(i, j, -_mat.get(i, j));
                }
            }
            return res;
        }

        matrix row_sum() {
            matrix res({this->__dim.rows, 1});
            for (size_t i = 0; i < this->__dim.rows; ++i) {
                double sum = 0.0;
                for (size_t j = 0; j < this->__dim.cols; ++j) {
                    sum += this->get(i, j);
                }
                res.set(i, 0, sum);
            }
            return res;
        }

        static matrix transpose(const matrix& _mat) {
            matrix res({_mat.__dim.cols, _mat.__dim.rows});
            for (size_t i = 0; i < _mat.__dim.rows; ++i) {
                for (size_t j = 0; j < _mat.__dim.cols; ++j) {
                    res.set(j, i, _mat.get(i, j));
                }
            }
            return res;
        }
    private:
        std::vector<double> __data;
        dimension __dim;
};
