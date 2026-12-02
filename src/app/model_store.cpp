#include "app/model_store.hpp"

#include "platform/os.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace winfer {

const std::vector<CatalogModel>& model_catalog() {
    // Every entry is a file this engine has been tested with (see README "Supported models").
    static const std::vector<CatalogModel> cat = {
        {"qwen3-0.6b", "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", 0.64, 2,
         "tiny and very fast; good for a first try, simple answers"},
        {"qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q8_0.gguf", 0.81, 2,
         "tiny, newer family"},
        {"qwen3.5-4b", "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", 2.74, 6,
         "good everyday assistant for 8 GB computers"},
        {"qwen3-8b", "unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf", 5.03, 8,
         "smarter, needs 8 GB or more"},
        {"bonsai-27b", "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", 6.23, 10,
         "27B model squeezed to 1.6 bits; strong, slow on laptops"},
        {"qwen3-30b-a3b", "unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf", 18.56, 16,
         "large mixture-of-experts; runs on 16 GB by streaming from disk"},
        {"inkling-2-mini", "unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q4_K_M.gguf", 16.61, 16,
         "Inkling 2 Mini mixture-of-experts; runs on 16 GB by streaming from disk"},
        {"qwen3.6-35b-a3b", "unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", 22.13, 16,
         "largest; best quality, slowest; 16 GB minimum"},
    };
    return cat;
}

const CatalogModel* find_catalog_model(const std::string& name) {
    std::string n;
    for (char c : name) n.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    for (const auto& m : model_catalog()) if (n == m.name) return &m;
    return nullptr;
}

double total_ram_gb() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return static_cast<double>(ms.ullTotalPhys) / 1e9;
    return 0.0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return (pages > 0 && page > 0) ? static_cast<double>(pages) * static_cast<double>(page) / 1e9 : 0.0;
#endif
}

namespace {

fs::path exe_dir() {
#ifdef _WIN32
    wchar_t buf[4096];
    const DWORD n = GetModuleFileNameW(nullptr, buf, 4096);
    if (n == 0 || n >= 4096) return fs::current_path();
    return fs::path(std::wstring(buf, n)).parent_path();
#else
    std::error_code ec;
    fs::path p = fs::read_symlink("/proc/self/exe", ec);
    return ec ? fs::current_path() : p.parent_path();
#endif
}

std::string path_utf8(const fs::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

bool is_model_file(const fs::path& p) {
    const std::string ext = p.extension().string();
    if (ext != ".gguf" && ext != ".packed") return false;
    const std::string stem = p.stem().string();
    // Not chat models: vision projectors, partial downloads.
    return stem.find("mmproj") == std::string::npos;
}

} // namespace

std::vector<LocalModel> find_local_models() {
    std::vector<fs::path> dirs = {fs::current_path() / "models", exe_dir() / "models", fs::current_path(), exe_dir()};
    std::set<fs::path> seen_dirs;
    std::map<std::string, LocalModel> by_stem; // stem -> best file
    std::vector<std::string> order;
    for (const auto& d : dirs) {
        std::error_code ec;
        const fs::path cd = fs::weakly_canonical(d, ec);
        if (ec || !seen_dirs.insert(cd).second || !fs::is_directory(cd, ec)) continue;
        for (const auto& e : fs::directory_iterator(cd, ec)) {
            if (!e.is_regular_file(ec) || !is_model_file(e.path())) continue;
            if (e.file_size(ec) < (100ull << 20)) continue; // test fixtures and stubs, not chat models
            const std::string stem = path_utf8(e.path().stem());
            LocalModel lm{path_utf8(e.path()), path_utf8(e.path().filename()),
                          static_cast<double>(e.file_size(ec)) / 1e9};
            auto it = by_stem.find(stem);
            if (it == by_stem.end()) {
                by_stem.emplace(stem, lm);
                order.push_back(stem);
            } else if (e.path().extension() == ".packed" && !it->second.path.ends_with(".packed")) {
                it->second = lm; // the packed copy loads faster
            }
        }
    }
    std::vector<LocalModel> out;
    for (const auto& s : order) out.push_back(by_stem[s]);
    std::sort(out.begin(), out.end(), [](const LocalModel& a, const LocalModel& b) { return a.size_gb < b.size_gb; });
    return out;
}

std::string choose_model_interactively(bool explain_if_none) {
    const auto models = find_local_models();
    if (models.empty()) {
        if (!explain_if_none) return {};
        std::fprintf(stderr,
            "\nNo model found yet. A model is the \"brain\" file; you download it once.\n"
            "Get a small one (about 0.6 GB) by typing:\n\n"
            "    ramyainfer pull qwen3-0.6b\n\n"
            "or see all choices with:  ramyainfer pull\n\n");
        return {};
    }
    if (models.size() == 1) return models[0].path;
    std::fprintf(stderr, "\nModels on this computer:\n");
    for (size_t i = 0; i < models.size(); ++i)
        std::fprintf(stderr, "  %zu) %-50s %6.1f GB\n", i + 1, models[i].name.c_str(), models[i].size_gb);
    std::fprintf(stderr, "Type a number and press Enter (just Enter = 1): ");
    std::string line;
    if (!std::getline(std::cin, line)) return {};
    size_t pick = 1;
    // Ignore anything before the digits (a byte-order mark from a pipe, spaces, a ')' ...).
    const size_t digit = line.find_first_of("0123456789");
    const bool blank = line.find_first_not_of(" \t\r\n\xEF\xBB\xBF") == std::string::npos;
    if (!blank) pick = (digit == std::string::npos) ? 0 : static_cast<size_t>(std::strtoul(line.c_str() + digit, nullptr, 10));
    if (pick < 1 || pick > models.size()) {
        std::fprintf(stderr, "Not a number from the list.\n");
        return {};
    }
    return models[pick - 1].path;
}

namespace {

void print_catalog() {
    const double ram = total_ram_gb();
    std::printf("Models you can download (tested with this program):\n\n");
    std::printf("  %-17s %8s %9s  %s\n", "NAME", "DOWNLOAD", "MEMORY", "WHAT IT IS");
    for (const auto& m : model_catalog()) {
        const bool fits = ram <= 0.0 || m.ram_gb <= ram + 0.5;
        std::printf("  %-17s %6.1f GB %6.0f GB  %s%s\n", m.name, m.size_gb, m.ram_gb, m.about,
                    fits ? "" : "  (too big for this computer)");
    }
    std::printf("\nThis computer has %.0f GB of memory.\n", ram);
    std::printf("Download one with:   ramyainfer pull <NAME>      for example:  ramyainfer pull qwen3.5-4b\n");
}

bool have_command(const char* name) {
#ifdef _WIN32
    std::string cmd = std::string("where ") + name + " >nul 2>nul";
#else
    std::string cmd = std::string("command -v ") + name + " >/dev/null 2>&1";
#endif
    return std::system(cmd.c_str()) == 0;
}

} // namespace

int cmd_pull(int argc, char** argv) {
    if (argc < 3 || std::string(argv[2]) == "--list" || std::string(argv[2]) == "list") {
        print_catalog();
        return 0;
    }
    const CatalogModel* m = find_catalog_model(argv[2]);
    if (!m) {
        std::fprintf(stderr, "Unknown model '%s'.\n\n", argv[2]);
        print_catalog();
        return 1;
    }
    const double ram = total_ram_gb();
    if (ram > 0.0 && m->ram_gb > ram + 0.5)
        std::fprintf(stderr, "Warning: %s wants about %.0f GB of memory and this computer has %.0f GB. "
                             "It may not run. Downloading anyway.\n", m->name, m->ram_gb, ram);

    std::error_code ec;
    fs::create_directories("models", ec);
    const fs::path final_path = fs::path("models") / m->file;
    if (fs::exists(final_path, ec)) {
        std::printf("Already downloaded: %s\nStart chatting with:  ramyainfer chat\n", path_utf8(final_path).c_str());
        return 0;
    }
    const std::string part = "models/" + std::string(m->file) + ".part";
    const std::string url = std::string("https://huggingface.co/") + m->repo + "/resolve/main/" + m->file + "?download=true";
    std::printf("Downloading %s (%.1f GB) into the 'models' folder.\n"
                "If it stops (internet drops, window closed), run the same command again: it continues where it left off.\n\n",
                m->file, m->size_gb);
    std::string cmd;
    if (have_command("curl")) {
        cmd = "curl -L --fail --retry 5 --retry-delay 3 -C - -o \"" + part + "\" \"" + url + "\"";
    } else if (have_command("wget")) {
        cmd = "wget -c -O \"" + part + "\" \"" + url + "\"";
    } else {
        std::fprintf(stderr, "Neither curl nor wget is installed. Download this file in your browser and put it in the "
                             "'models' folder:\n  %s\n", url.c_str());
        return 1;
    }
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
        std::fprintf(stderr, "\nThe download did not finish (code %d). Check the internet connection and run the same "
                             "command again to continue.\n", rc);
        return 1;
    }
    const uintmax_t got = fs::file_size(part, ec);
    const double want = m->size_gb * 1e9;
    if (ec || static_cast<double>(got) < want * 0.99) {
        std::fprintf(stderr, "\nThe file is smaller than expected (%.2f of %.2f GB). Run the same command again to "
                             "continue the download.\n", static_cast<double>(got) / 1e9, m->size_gb);
        return 1;
    }
    fs::rename(part, final_path, ec);
    if (ec) {
        std::fprintf(stderr, "Could not rename %s: %s\n", part.c_str(), ec.message().c_str());
        return 1;
    }
    std::printf("\nDone: %s\nStart chatting with:   ramyainfer chat\n"
                "or in your web browser: ramyainfer web\n", path_utf8(final_path).c_str());
    return 0;
}

} // namespace winfer
