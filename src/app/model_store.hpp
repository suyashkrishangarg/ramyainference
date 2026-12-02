#pragma once
// Finding and downloading models, for people who have never done it before.
//
//   ramyainfer pull                 list the models we know work, with what fits this computer
//   ramyainfer pull qwen3.5-4b      download one into ./models (resumes if interrupted)
//   ramyainfer chat / web           with no -m: use the model in ./models (or ask which one)

#include <cstdint>
#include <string>
#include <vector>

namespace winfer {

struct CatalogModel {
    const char* name;        // what people type: qwen3.5-4b
    const char* repo;        // Hugging Face repo
    const char* file;        // .gguf file in that repo
    double      size_gb;     // download size
    double      ram_gb;      // memory for a comfortable chat (smaller works for MoE models, more slowly)
    const char* about;
};

const std::vector<CatalogModel>& model_catalog();
const CatalogModel* find_catalog_model(const std::string& name);

// Total physical memory in GB (0 if unknown).
double total_ram_gb();

struct LocalModel {
    std::string path; // UTF-8
    std::string name; // file name
    double size_gb = 0.0;
};
// Models (.packed preferred over a .gguf of the same name) in ./models, <exe dir>/models, . and <exe dir>.
std::vector<LocalModel> find_local_models();

// Picks the model for chat/web when -m was not given. Prints guidance and returns "" if there is none or
// the user cancelled.
std::string choose_model_interactively(bool explain_if_none = true);

int cmd_pull(int argc, char** argv);

} // namespace winfer
