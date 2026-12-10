#pragma once
// Finding and downloading models, for people who have never done it before.
//
//   ramyainfer pull                 list the models we know work, with what fits this computer
//   ramyainfer pull qwen3.5-4b      download one into ./models (resumes if interrupted)
//   ramyainfer chat / web           with no -m: use the model in ./models (or ask which one)

#include <cstdint>
#include <cctype>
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
    const char* mmproj = nullptr; // vision projector in the same repo (image input), or none
    double      mmproj_gb = 0.0;
};

// "Qwen3.6-35B-A3B-UD-Q4_K_M" -> "Qwen3.6-35B-A3B": the file name without its quantization tags.
inline std::string model_base_name(std::string stem) {
    auto is_tag = [](std::string t) {
        for (char& c : t) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        auto num_after = [&](const char* p) {
            const size_t n = std::char_traits<char>::length(p);
            return t.size() > n && t.compare(0, n, p) == 0 && std::isdigit(static_cast<unsigned char>(t[n]));
        };
        return num_after("Q") || num_after("IQ") || num_after("TQ") || num_after("PQ") || num_after("PTQ") ||
               t == "F16" || t == "BF16" || t == "F32" || t == "UD" || t == "MTP" || t == "MXFP4" || t == "NVFP4" ||
               t == "GGUF";
    };
    for (;;) {
        const size_t d = stem.find_last_of('-');
        if (d == std::string::npos || d == 0 || !is_tag(stem.substr(d + 1))) return stem;
        stem.resize(d);
    }
}

const std::vector<CatalogModel>& model_catalog();

// The draft head (MTP) of a Qwen3.5 model of 4B or more: GGUF files leave it out, so it is fetched from the original
// checkpoint (Qwen/<base>, only its mtp.* tensors, by byte ranges) into models/<base>.mtp.safetensors. `chat`,
// `web` and `serve` use it automatically for faster answers (same output). Returns true if the file is there.
bool mtp_head_eligible(const std::string& base);
bool fetch_mtp_head(const std::string& base);
// ramyainfer pull-mtp <model file or base name>
int cmd_pull_mtp(int argc, char** argv);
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
