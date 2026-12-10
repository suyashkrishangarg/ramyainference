#pragma once
// Finding and downloading models, for people who have never done it before.
//
//   ramyainfer pull                 list the models we know work, with what fits this computer
//   ramyainfer pull qwen3.5-4b      download one into ./models (resumes if interrupted)
//   ramyainfer chat / web           with no -m: use the model in ./models (or ask which one)

#include <cstdint>
#include <cctype>
#include <atomic>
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
// ramyainfer pull-dflash <model file or base name>: z-lab's DFlash drafter into <base>-DFlash/ next to the model
int cmd_pull_dflash(int argc, char** argv);
const CatalogModel* find_catalog_model(const std::string& name);

// Total physical memory in GB (0 if unknown).
double total_ram_gb();

struct LocalModel {
    std::string path; // UTF-8
    std::string name; // file name
    double size_gb = 0.0;
    // "models": the models folder (or next to the program); "added": in the model library (you added the file or
    // its folder); "found": a folder other apps download to (LM Studio, Hugging Face, Downloads, ...).
    std::string source = "models";
};
// Every model on this computer that we know of (.packed preferred over a .gguf of the same name in the same folder):
// ./models, <exe dir>/models, . and <exe dir>; the files and folders in the model library; and the folders other
// apps download models to. Vision projectors, later parts of split models and files under 100 MB are left out.
std::vector<LocalModel> find_local_models();

// The model library: model files and folders you added (`ramyainfer models add`, or Models in the web page), kept in
// %APPDATA%\ramyainfer\library.json (~/.config/ramyainfer/library.json on Linux).
struct ModelLibrary { std::vector<std::string> files, folders; }; // UTF-8 absolute paths
ModelLibrary load_model_library();
// Adds a model file (.gguf / .packed) or a folder to search. Returns "" or what is wrong with `path`.
std::string model_library_add(const std::string& path);
// Removes a file or folder from the library (the file itself is not touched). False if it was not in it.
bool model_library_remove(const std::string& path);
// True for a .gguf / .packed chat model file (not a vision projector).
bool is_model_file_path(const std::string& path);
// The system's file picker, on this computer's screen (Windows): a model file, or a folder. "" if cancelled or
// not available.
std::string pick_model_path_dialog(bool folder);
// Opens the file manager at `path` (the file selected), or at the folder itself.
bool reveal_in_file_manager(const std::string& path);
// Hugging Face access token (for private and gated repositories). Looked up in this order: the HF_TOKEN (or
// HUGGING_FACE_HUB_TOKEN) environment variable, the one saved with `ramyainfer login` / the web page
// (%APPDATA%\ramyainfer\hf_token), and the Hugging Face CLI's own (~/.cache/huggingface/token). It is only ever sent
// to huggingface.co, and never on a command line. `source` gets "env", "saved", "hf-cli" or "".
std::string hf_token(std::string* source = nullptr);
// Saves (or with "" removes) the token in %APPDATA%\ramyainfer\hf_token. Returns "" or the error.
std::string hf_token_save(const std::string& token);
// The Hugging Face account name the token belongs to ("" if there is no token or it is not valid).
std::string hf_whoami(long* http_code = nullptr);
// Extra curl arguments that send the token, for huggingface.co URLs only ("" otherwise or without a token).
std::string curl_hf_auth(const std::string& url);
// GET https://huggingface.co<api_path> (an /api/ path) with the token; "" on failure.
std::string hf_api_get(const std::string& api_path, long* http_code = nullptr);
// ramyainfer login [token] / ramyainfer logout
int cmd_login(int argc, char** argv);
int cmd_logout();

// Downloading a model file chosen in the web page's Hugging Face browser.
struct HfFile {
    std::string url;   // https://huggingface.co/<repo>/resolve/main/<file>
    std::string dest;  // UTF-8 path in the models folder
    std::string label; // file name shown while it downloads
    double size = 0.0; // bytes (0 = unknown)
    bool optional = false; // the vision projector: the model works without it
};
// The files to fetch for `file` of `repo` (every part of a split model, plus the vision projector when `vision` and the
// repository has one). Returns "" or what went wrong.
std::string hf_plan(const std::string& repo, const std::string& file, bool vision, std::vector<HfFile>& out);
// Downloads one file through a .part file (continued by a later try); stops early when `cancel` becomes true.
// `part_path` is set to the .part file being written (its size is the progress). Returns "" or the error.
std::string hf_download(const HfFile& f, const std::atomic<bool>& cancel, std::string& part_path);

// ramyainfer models [add <file or folder> | remove <path>]
int cmd_models(int argc, char** argv);

// Picks the model for chat/web when -m was not given. Prints guidance and returns "" if there is none or
// the user cancelled.
std::string choose_model_interactively(bool explain_if_none = true);

int cmd_pull(int argc, char** argv);

} // namespace winfer
