#pragma once
#include <string>

namespace trex {

// "--doctor": says whether this PC can run the engine, without loading the model.
// Returns 0 when nothing is wrong enough to stop it.
int run_doctor(const std::string& model_path, int device);

} // namespace trex
