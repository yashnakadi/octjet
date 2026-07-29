#pragma once

#include <stdexcept>

namespace oct {

// Thrown by processing stages for invalid inputs and GPU failures.
class ProcessingError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

} // namespace oct
