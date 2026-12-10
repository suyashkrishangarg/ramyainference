#include "app/model_store.hpp"

#include "core/json_min.hpp"
#include "platform/os.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>

#ifdef _WIN32
#include <shellapi.h>
#include <shobjidl.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace winfer {

const std::vector<CatalogModel>& model_catalog() {
    // Every entry is a file this engine has been tested with (see README "Supported models").
    static const std::vector<CatalogModel> cat = {
        {"qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q8_0.gguf", 0.81, 2,
         "tiny and very fast; good for a first try, simple answers; sees images", "mmproj-F16.gguf", 0.205},
        {"qwen3.5-2b", "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q8_0.gguf", 2.01, 4,
         "small and fast; follows instructions and JSON formats well; sees images", "mmproj-F16.gguf", 0.668},
        {"qwen3.5-4b", "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", 2.74, 6,
         "good everyday assistant for 8 GB computers; sees images", "mmproj-F16.gguf", 0.672},
        {"qwen3.5-9b", "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", 5.68, 8,
         "smarter, needs 8 GB or more; sees images", "mmproj-F16.gguf", 0.918},
        {"nanbeige4.3-3b", "Nanbeige/Nanbeige4.3-3B-GGUF", "Nanbeige4.3-3B-Q4_K_M.gguf", 2.79, 6,
         "Nanbeige 4.3 3B: strong reasoning for its size, thinks before answering"},
        {"nanbeige4.3-3b-bf16", "Nanbeige/Nanbeige4.3-3B-GGUF", "Nanbeige4.3-3B-BF16.gguf", 8.34, 12,
         "the same model at full (BF16) quality; slower, 12 GB or more"},
        {"bonsai-27b", "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", 6.23, 10,
         "27B model squeezed to 1.6 bits; strong, slow on laptops"},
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
    std::string ext = p.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext != ".gguf" && ext != ".packed") return false;
    std::string stem = p.stem().string();
    for (char& c : stem) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    // Not chat models: vision projectors, temporary join files, the 2nd.. parts of a split model.
    if (stem.find("mmproj") != std::string::npos || stem.ends_with(".merged")) return false;
    const size_t of = stem.rfind("-of-");
    if (of != std::string::npos && of >= 6 && stem.compare(of - 6, 6, "-00001") != 0 && stem[of - 6] == '-') return false;
    return true;
}

fs::path u8path(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }

fs::path env_path(const char* name) {
#ifdef _WIN32
    std::wstring w(name, name + std::strlen(name));
    const wchar_t* v = _wgetenv(w.c_str());
    return (v && *v) ? fs::path(v) : fs::path();
#else
    const char* v = std::getenv(name);
    return (v && *v) ? fs::path(v) : fs::path();
#endif
}

fs::path library_file() {
#ifdef _WIN32
    const fs::path base = env_path("APPDATA");
    return base.empty() ? fs::path() : base / "ramyainfer" / "library.json";
#else
    fs::path base = env_path("XDG_CONFIG_HOME");
    if (base.empty() && !env_path("HOME").empty()) base = env_path("HOME") / ".config";
    return base.empty() ? fs::path() : base / "ramyainfer" / "library.json";
#endif
}

fs::path config_dir() { const fs::path f = library_file(); return f.empty() ? fs::path() : f.parent_path(); }

std::string trim_ws(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return s.substr(i);
}

std::string read_small_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return s.size() > 4096 ? std::string() : trim_ws(s);
}

std::string read_whole_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return f ? std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()) : std::string();
}

// A file only this user can read (Windows: new files in %APPDATA% / %LOCALAPPDATA% inherit the user-only folder ACL).
bool write_private_file(const fs::path& p, const std::string& body) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    {
        std::ofstream o(p, std::ios::binary | std::ios::trunc);
        o << body;
        if (!o.flush()) return false;
    }
#ifndef _WIN32
    fs::permissions(p, fs::perms::owner_read | fs::perms::owner_write, ec);
#endif
    return true;
}

bool save_library(const ModelLibrary& lib) {
    const fs::path f = library_file();
    if (f.empty()) return false;
    std::error_code ec;
    fs::create_directories(f.parent_path(), ec);
    auto list = [](const std::vector<std::string>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) s += (i ? ",\n    \"" : "\n    \"") + json_escape(v[i]) + "\"";
        return s + (v.empty() ? "]" : "\n  ]");
    };
    const std::string body = "{\n  \"files\": " + list(lib.files) + ",\n  \"folders\": " + list(lib.folders) + "\n}\n";
    const fs::path tmp = fs::path(f.wstring() + L".tmp");
    {
        std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
        o << body;
        if (!o.flush()) return false;
    }
    fs::rename(tmp, f, ec);
    return !ec;
}

// Folders other apps download models to (searched only if they exist).
std::vector<std::pair<fs::path, int>> app_model_dirs() { // {folder, how deep to look}
    std::vector<std::pair<fs::path, int>> v;
#ifdef _WIN32
    const fs::path home = env_path("USERPROFILE");
#else
    const fs::path home = env_path("HOME");
#endif
    if (!home.empty()) {
        v.push_back({home / ".lmstudio" / "models", 4});                 // LM Studio
        v.push_back({home / ".cache" / "lm-studio" / "models", 4});      // LM Studio (older)
        v.push_back({home / ".cache" / "huggingface" / "hub", 5});       // Hugging Face downloads
        v.push_back({home / ".cache" / "llama.cpp", 2});                 // llama.cpp -hf downloads
        v.push_back({home / "models", 3});
        v.push_back({home / "Downloads", 2});
        v.push_back({home / "Documents" / "models", 3});
    }
    if (const fs::path hf = env_path("HF_HOME"); !hf.empty()) v.push_back({hf / "hub", 5});
#ifdef _WIN32
    if (const fs::path la = env_path("LOCALAPPDATA"); !la.empty()) {
        v.push_back({la / "nomic.ai" / "GPT4All", 2});                   // GPT4All
        v.push_back({la / "llama.cpp", 2});
    }
    if (const fs::path ad = env_path("APPDATA"); !ad.empty()) v.push_back({ad / "Jan" / "data" / "models", 4}); // Jan
#endif
    return v;
}

} // namespace

bool is_model_file_path(const std::string& path) { return is_model_file(u8path(path)); }

std::string hf_token(std::string* source) {
    auto ok = [](const std::string& t) { return t.size() >= 8 && t.size() <= 512 && t.find_first_of(" \t\r\n\"'") == std::string::npos; };
    for (const char* v : {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}) {
        const std::string t = trim_ws(path_utf8(env_path(v)));
        if (ok(t)) { if (source) *source = "env"; return t; }
    }
    if (const fs::path d = config_dir(); !d.empty())
        if (const std::string t = read_small_file(d / "hf_token"); ok(t)) { if (source) *source = "saved"; return t; }
    fs::path hf = env_path("HF_HOME");
    if (hf.empty()) {
#ifdef _WIN32
        const fs::path home = env_path("USERPROFILE");
#else
        const fs::path home = env_path("HOME");
#endif
        if (!home.empty()) hf = home / ".cache" / "huggingface";
    }
    if (!hf.empty())
        if (const std::string t = read_small_file(hf / "token"); ok(t)) { if (source) *source = "hf-cli"; return t; }
    if (source) source->clear();
    return {};
}

std::string hf_token_save(const std::string& token) {
    const fs::path d = config_dir();
    if (d.empty()) return "no settings folder";
    std::error_code ec;
    if (token.empty()) {
        fs::remove(d / "hf_token", ec);
        fs::remove(d / "hf_auth_header", ec);
        return {};
    }
    const std::string t = trim_ws(token);
    if (t.size() < 8 || t.size() > 512 || t.find_first_of(" \t\r\n\"'") != std::string::npos) return "that does not look like a token";
    return write_private_file(d / "hf_token", t + "\n") ? std::string() : "cannot save the token";
}

std::string curl_hf_auth(const std::string& url) {
    if (url.rfind("https://huggingface.co/", 0) != 0) return {}; // the token goes to Hugging Face only
    const std::string t = hf_token();
    const fs::path d = config_dir();
    if (t.empty() || d.empty()) return {};
    // curl reads the header from a file (-H @file), so the token is not visible in the list of running programs.
    // curl does not forward it when Hugging Face redirects the download to its file servers.
    const fs::path hdr = d / "hf_auth_header";
    if (read_small_file(hdr) != "Authorization: Bearer " + t && !write_private_file(hdr, "Authorization: Bearer " + t + "\n"))
        return {};
    return " -H @\"" + path_utf8(hdr) + "\"";
}

int cmd_logout() {
    std::string src;
    hf_token(&src);
    hf_token_save("");
    if (src == "env") std::printf("The token comes from the HF_TOKEN environment variable; remove it there.\n");
    else if (src == "hf-cli") std::printf("The token comes from the Hugging Face CLI; run `hf auth logout` to remove it.\n");
    else std::printf("Signed out (the saved Hugging Face token was deleted).\n");
    return 0;
}

ModelLibrary load_model_library() {
    ModelLibrary lib;
    const fs::path f = library_file();
    std::ifstream in(f, std::ios::binary);
    if (!in) return lib;
    const std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto j = parse_json(body);
    if (!j) return lib;
    auto read = [&](const char* key, std::vector<std::string>& out) {
        if (const JsonValue* a = j->get(key); a && a->as_array())
            for (const JsonValue& v : *a->as_array()) if (v.as_string()) out.push_back(*v.as_string());
    };
    read("files", lib.files);
    read("folders", lib.folders);
    return lib;
}

std::string model_library_add(const std::string& path) {
    std::error_code ec;
    fs::path p = u8path(path);
    if (path.empty() || !fs::exists(p, ec)) return "not found: " + path;
    p = fs::weakly_canonical(fs::absolute(p, ec), ec);
    const std::string u = path_utf8(p);
    ModelLibrary lib = load_model_library();
    if (fs::is_directory(p, ec)) {
        if (std::find(lib.folders.begin(), lib.folders.end(), u) == lib.folders.end()) lib.folders.push_back(u);
    } else if (is_model_file(p)) {
        if (std::find(lib.files.begin(), lib.files.end(), u) == lib.files.end()) lib.files.push_back(u);
    } else {
        return "not a model file (.gguf or .packed): " + path;
    }
    return save_library(lib) ? std::string() : "cannot save the model list in " + path_utf8(library_file());
}

bool model_library_remove(const std::string& path) {
    ModelLibrary lib = load_model_library();
    std::error_code ec;
    const std::string canon = path_utf8(fs::weakly_canonical(fs::absolute(u8path(path), ec), ec));
    bool hit = false;
    for (auto* v : {&lib.files, &lib.folders}) {
        const size_t n = v->size();
        v->erase(std::remove_if(v->begin(), v->end(), [&](const std::string& s) { return s == path || s == canon; }), v->end());
        hit = hit || v->size() != n;
    }
    return hit && save_library(lib);
}

std::vector<LocalModel> find_local_models() {
    struct Root { fs::path dir; int depth; const char* source; };
    std::vector<Root> roots;
    for (const fs::path& d : {fs::current_path() / "models", exe_dir() / "models", fs::current_path(), exe_dir()})
        roots.push_back({d, 0, "models"});
    const ModelLibrary lib = load_model_library();
    for (const std::string& d : lib.folders) roots.push_back({u8path(d), 4, "added"});
    for (const auto& [d, depth] : app_model_dirs()) roots.push_back({d, depth, "found"});

    std::vector<LocalModel> out;
    std::set<std::string> seen_files;                      // canonical paths
    std::map<std::string, size_t> by_dir_stem;             // folder|stem -> index in out (.packed beats .gguf)
    std::set<std::pair<std::string, uint64_t>> seen_copy;  // the same file in two places: list it once
    auto consider = [&](const fs::path& file, const char* source) {
        std::error_code ec;
        if (!is_model_file(file)) return;
        const uint64_t size = fs::file_size(file, ec);
        if (ec || size < (100ull << 20)) return; // test fixtures and stubs, not chat models
        const fs::path canon = fs::weakly_canonical(file, ec);
        const std::string cpath = path_utf8(ec ? file : canon);
        if (!seen_files.insert(cpath).second) return;
        const std::string stem = path_utf8(file.stem());
        // The path as found (a Hugging Face cache entry is a link to a file named by its hash: keep the readable name).
        const fs::path shown = fs::absolute(file, ec);
        LocalModel lm{path_utf8(ec ? file : shown), path_utf8(file.filename()), static_cast<double>(size) / 1e9, source};
        const std::string key = path_utf8(canon.parent_path()) + "|" + stem;
        if (auto it = by_dir_stem.find(key); it != by_dir_stem.end()) {
            if (file.extension() == ".packed") out[it->second] = lm; // the packed copy loads faster
            return;
        }
        if (!seen_copy.insert({stem, size}).second) return;
        by_dir_stem[key] = out.size();
        out.push_back(lm);
    };
    std::set<fs::path> seen_dirs;
    for (const Root& r : roots) {
        std::error_code ec;
        const fs::path cd = fs::weakly_canonical(r.dir, ec);
        if (ec || !fs::is_directory(cd, ec)) continue;
        if (r.depth == 0) {
            if (!seen_dirs.insert(cd).second) continue;
            for (const auto& e : fs::directory_iterator(cd, fs::directory_options::skip_permission_denied, ec))
                if (e.is_regular_file(ec)) consider(e.path(), r.source);
            continue;
        }
        size_t visited = 0;
        for (auto it = fs::recursive_directory_iterator(cd, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (++visited > 20000) break; // a huge folder: stop rather than hang
            if (it->is_directory(ec)) {
                const std::string n = path_utf8(it->path().filename());
                if (it.depth() >= r.depth || (!n.empty() && n[0] == '.' && n != ".lmstudio")) it.disable_recursion_pending();
                continue;
            }
            if (it->is_regular_file(ec)) consider(it->path(), r.source);
        }
    }
    for (const std::string& f : lib.files) consider(u8path(f), "added");
    std::stable_sort(out.begin(), out.end(), [](const LocalModel& a, const LocalModel& b) {
        const int ra = a.source == std::string("models") ? 0 : 1, rb = b.source == std::string("models") ? 0 : 1;
        return ra != rb ? ra < rb : a.size_gb < b.size_gb;
    });
    return out;
}

std::string pick_model_path_dialog(bool folder) {
#ifdef _WIN32
    const HRESULT hi = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    std::string out;
    IFileOpenDialog* dlg = nullptr;
    if (SUCCEEDED(CoCreateInstance(__uuidof(FileOpenDialog), nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg)))) {
        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | (folder ? FOS_PICKFOLDERS : FOS_FILEMUSTEXIST));
        dlg->SetTitle(folder ? L"ramyainfer: choose a folder with models" : L"ramyainfer: choose a model file");
        if (!folder) {
            const COMDLG_FILTERSPEC spec[] = {{L"Models (*.gguf, *.packed)", L"*.gguf;*.packed"}, {L"All files", L"*.*"}};
            dlg->SetFileTypes(2, spec);
        }
        // The program runs behind the browser: an invisible always-on-top owner keeps the picker in front.
        HWND owner = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, L"STATIC", L"ramyainfer", WS_POPUP | WS_VISIBLE,
                                     0, 0, 0, 0, nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
        if (owner) SetForegroundWindow(owner);
        if (SUCCEEDED(dlg->Show(owner))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dlg->GetResult(&item))) {
                PWSTR p = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &p))) {
                    out = path_utf8(fs::path(p));
                    CoTaskMemFree(p);
                }
                item->Release();
            }
        }
        if (owner) DestroyWindow(owner);
        dlg->Release();
    }
    if (SUCCEEDED(hi)) CoUninitialize();
    return out;
#else
    (void)folder;
    return {};
#endif
}

bool reveal_in_file_manager(const std::string& path) {
    std::error_code ec;
    const fs::path p = u8path(path);
    if (path.empty() || !fs::exists(p, ec)) return false;
    const bool dir = fs::is_directory(p, ec);
#ifdef _WIN32
    const std::wstring args = dir ? L"\"" + p.wstring() + L"\"" : L"/select,\"" + p.wstring() + L"\"";
    return reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", L"explorer.exe", args.c_str(), nullptr, SW_SHOWNORMAL)) > 32;
#else
    std::string d = path_utf8(dir ? p : p.parent_path()), q;
    for (char c : d) q += (c == '\'' ? std::string("'\\''") : std::string(1, c));
    return std::system(("xdg-open '" + q + "' >/dev/null 2>&1 &").c_str()) == 0;
#endif
}

int cmd_models(int argc, char** argv) {
    const std::string sub = argc >= 3 ? argv[2] : "";
    if ((sub == "add" || sub == "remove") && argc < 4) {
        std::fprintf(stderr, "Use: ramyainfer models %s <model file or folder>\n", sub.c_str());
        return 1;
    }
    if (sub == "add") {
        const std::string err = model_library_add(argv[3]);
        if (!err.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::printf("Added. It now shows up in `ramyainfer chat`, the web page and the server's model list.\n");
        return 0;
    }
    if (sub == "remove") {
        if (!model_library_remove(argv[3])) { std::fprintf(stderr, "Not in your model list: %s\n", argv[3]); return 1; }
        std::printf("Removed from the list (the file itself was not touched).\n");
        return 0;
    }
    if (!sub.empty() && sub != "list") {
        std::fprintf(stderr, "Use: ramyainfer models [list | add <file or folder> | remove <file or folder>]\n");
        return 1;
    }
    const auto models = find_local_models();
    if (models.empty()) std::printf("No models found. Download one with `ramyainfer pull`, or add one with "
                                    "`ramyainfer models add <file or folder>`.\n");
    for (const auto& m : models)
        std::printf("  %-55s %6.1f GB  %-6s %s\n", m.name.c_str(), m.size_gb, m.source.c_str(),
                    path_utf8(u8path(m.path).parent_path()).c_str());
    const ModelLibrary lib = load_model_library();
    if (!lib.folders.empty()) {
        std::printf("\nFolders you added (searched for models):\n");
        for (const auto& f : lib.folders) std::printf("  %s\n", f.c_str());
    }
    std::printf("\nRun any of them:  ramyainfer chat -m \"<path>\"    Add more:  ramyainfer models add <file or folder>\n");
    return 0;
}

std::string choose_model_interactively(bool explain_if_none) {
    const auto models = find_local_models();
    if (models.empty()) {
        if (!explain_if_none) return {};
        std::fprintf(stderr,
            "\nNo model found yet. A model is the \"brain\" file; you download it once.\n"
            "Get a small one (about 0.8 GB) by typing:\n\n"
            "    ramyainfer pull qwen3.5-0.8b\n\n"
            "or see all choices with:  ramyainfer pull\n\n");
        return {};
    }
    if (models.size() == 1) return models[0].path;
    std::fprintf(stderr, "\nModels on this computer:\n");
    for (size_t i = 0; i < models.size(); ++i) {
        std::fprintf(stderr, "  %zu) %-50s %6.1f GB", i + 1, models[i].name.c_str(), models[i].size_gb);
        if (models[i].source != "models") std::fprintf(stderr, "  in %s", path_utf8(u8path(models[i].path).parent_path()).c_str());
        std::fprintf(stderr, "\n");
    }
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

static bool g_pull_mtp = true; // --no-mtp

namespace {

bool safe_hf_part(const std::string& v, bool allow_slash) {
    if (v.empty() || v.size() > 200 || v.find("..") != std::string::npos) return false;
    for (char c : v)
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.' || (allow_slash && c == '/')))
            return false;
    return true;
}

// Downloads `url` to `dest` through a .part file that a later run continues. expect_bytes 0 = unknown.
bool download(const std::string& url, const fs::path& dest, double expect_bytes, const char* what) {
    std::error_code ec;
    if (fs::exists(dest, ec)) { std::printf("Already downloaded: %s\n", path_utf8(dest).c_str()); return true; }
    const std::string part = path_utf8(dest) + ".part";
    if (expect_bytes > 0) std::printf("Downloading %s (%.2f GB) into the 'models' folder.\n", what, expect_bytes / 1e9);
    else std::printf("Downloading %s into the 'models' folder.\n", what);
    std::string cmd;
    if (have_command("curl")) {
        cmd = "curl -L --fail --retry 5 --retry-delay 3 -C -" + curl_hf_auth(url) + " -o \"" + part + "\" \"" + url + "\"";
    } else if (have_command("wget")) {
        cmd = "wget -c -O \"" + part + "\" \"" + url + "\"";
    } else {
        std::fprintf(stderr, "Neither curl nor wget is installed. Download this file in your browser and put it in the "
                             "'models' folder:\n  %s\n", url.c_str());
        return false;
    }
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
        std::fprintf(stderr, "\nThe download did not finish (code %d). Check the internet connection and run the same "
                             "command again to continue.\n", rc);
        return false;
    }
    const uintmax_t got = fs::file_size(part, ec);
    if (ec || (expect_bytes > 0 && static_cast<double>(got) < expect_bytes * 0.99)) {
        std::fprintf(stderr, "\nThe file is smaller than expected (%.2f of %.2f GB). Run the same command again to "
                             "continue the download.\n", static_cast<double>(got) / 1e9, expect_bytes / 1e9);
        return false;
    }
    fs::rename(part, dest, ec);
    if (ec) { std::fprintf(stderr, "Could not rename %s: %s\n", part.c_str(), ec.message().c_str()); return false; }
    return true;
}

// Writes bytes [first, last] of `url` (or the whole file when first < 0) to `out`; returns its contents.
bool http_get(const std::string& url, const fs::path& out, long long first, long long last, std::string& body) {
    if (!have_command("curl")) return false;
    std::string cmd = "curl -s -L --fail --retry 5 --retry-delay 3" + curl_hf_auth(url) + " ";
    if (first >= 0) cmd += "-r " + std::to_string(first) + "-" + std::to_string(last) + " ";
    cmd += "-o \"" + path_utf8(out) + "\" \"" + url + "\"";
    const int rc = std::system(cmd.c_str());
    std::ifstream f(out, std::ios::binary);
    body.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    f.close();
    std::error_code ec;
    fs::remove(out, ec);
    return rc == 0 && (first < 0 || body.size() == static_cast<size_t>(last - first + 1));
}

std::string upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

// pull owner/repo[:QUANT] - any GGUF repository on Hugging Face.
int pull_from_hf(const std::string& spec, bool vision) {
    std::string repo = spec, quant;
    if (const size_t c = spec.find(':'); c != std::string::npos) { repo = spec.substr(0, c); quant = spec.substr(c + 1); }
    if (repo.starts_with("https://huggingface.co/")) repo = repo.substr(23);
    if (repo.starts_with("hf.co/")) repo = repo.substr(6);
    while (!repo.empty() && repo.back() == '/') repo.pop_back();
    if (std::count(repo.begin(), repo.end(), '/') != 1 || !safe_hf_part(repo, true) || (!quant.empty() && !safe_hf_part(quant, false))) {
        std::fprintf(stderr, "Use: ramyainfer pull <owner>/<repo>[:QUANT], for example: ramyainfer pull unsloth/Qwen3.5-4B-GGUF:Q8_0\n");
        return 1;
    }
    std::error_code ec;
    fs::create_directories("models", ec);
    std::printf("Looking up %s on Hugging Face ...\n", repo.c_str());
    long code = 0;
    const std::string body = hf_api_get("/api/models/" + repo + "?blobs=true", &code);
    if (body.empty()) {
        if (code == 0) std::fprintf(stderr, "Could not reach Hugging Face (is curl installed and the internet on?).\n");
        else if (hf_token().empty())
            std::fprintf(stderr, "Could not find %s on Hugging Face. Check the name; if it is private, sign in first with "
                                 "`ramyainfer login`.\n", repo.c_str());
        else std::fprintf(stderr, "Could not find %s on Hugging Face, or your token cannot see it.\n", repo.c_str());
        return 1;
    }
    if (const auto g = parse_json(body); g && g->get("gated") && !(g->get("gated")->as_bool() && !*g->get("gated")->as_bool()))
        std::printf("%s is gated. If the download fails, %s and accept its terms at https://huggingface.co/%s\n", repo.c_str(),
                    hf_token().empty() ? "sign in with `ramyainfer login`" : "make sure your account", repo.c_str());
    auto js = parse_json(body);
    const JsonValue* sib = js ? js->get("siblings") : nullptr;
    if (!sib || !sib->as_array()) { std::fprintf(stderr, "Unexpected answer from Hugging Face for %s.\n", repo.c_str()); return 1; }
    struct F { std::string name; double size; };
    std::vector<F> models, projectors;
    for (const JsonValue& e : *sib->as_array()) {
        const JsonValue* n = e.get("rfilename");
        if (!n || !n->as_string()) continue;
        const std::string name = *n->as_string();
        const JsonValue* sz = e.get("size");
        const double size = sz && sz->as_double() ? *sz->as_double() : 0.0;
        if (!name.ends_with(".gguf") || !safe_hf_part(name, true)) continue;
        (name.find("mmproj") != std::string::npos ? projectors : models).push_back({name, size});
    }
    if (models.empty()) { std::fprintf(stderr, "%s has no .gguf model files.\n", repo.c_str()); return 1; }
    auto list = [&] {
        std::fprintf(stderr, "Files in %s:\n", repo.c_str());
        for (const F& f : models) std::fprintf(stderr, "  %-60s %6.2f GB\n", f.name.c_str(), f.size / 1e9);
        std::fprintf(stderr, "Pick one with  ramyainfer pull %s:<QUANT>   for example  :Q4_K_M\n", repo.c_str());
    };
    std::vector<F> pick;
    const std::vector<std::string> wanted = quant.empty() ? std::vector<std::string>{"Q4_K_M", "Q8_0"} : std::vector<std::string>{quant};
    for (const std::string& q : wanted) {
        for (const F& f : models) if (upper(f.name).find(upper(q)) != std::string::npos) pick.push_back(f);
        if (!pick.empty()) break;
    }
    if (pick.empty() && quant.empty() && models.size() == 1) pick = models;
    if (pick.empty()) { if (!quant.empty()) std::fprintf(stderr, "No file matches '%s'.\n", quant.c_str()); list(); return 1; }
    // Prefer the plain variant (Q4_K_M over UD-Q4_K_M): the shortest name.
    std::sort(pick.begin(), pick.end(), [](const F& a, const F& b) { return a.name.size() < b.name.size(); });
    F model = pick.front();
    // A model split into parts (name-00001-of-00003.gguf): download every part; packing joins them.
    std::vector<F> parts{model};
    std::string split_prefix;
    {
        const std::string& n = model.name;
        const size_t L = n.size();
        auto digits = [&](size_t a) { for (size_t i = a; i < a + 5; ++i) if (n[i] < '0' || n[i] > '9') return false; return true; };
        if (L > 20 && n.compare(L - 5, 5, ".gguf") == 0 && n[L - 20] == '-' && n.compare(L - 14, 4, "-of-") == 0 &&
            digits(L - 19) && digits(L - 10)) {
            const int count = std::atoi(n.substr(L - 10, 5).c_str());
            split_prefix = n.substr(0, L - 20);
            parts.clear();
            for (int i = 1; i <= count; ++i) {
                char suf[32];
                std::snprintf(suf, sizeof(suf), "-%05d-of-%05d.gguf", i, count);
                const std::string want = split_prefix + suf;
                auto it = std::find_if(models.begin(), models.end(), [&](const F& f) { return f.name == want; });
                if (it == models.end()) { std::fprintf(stderr, "Part %s is missing from %s.\n", want.c_str(), repo.c_str()); return 1; }
                parts.push_back(*it);
            }
            model = parts.front();
        }
    }
    double total_size = 0.0;
    for (const F& f : parts) total_size += f.size;
    const std::string file = model.name.substr(model.name.find_last_of('/') + 1);
    const double ram = total_ram_gb();
    if (ram > 0.0 && total_size / 1e9 > ram * 0.9)
        std::fprintf(stderr, "Warning: %s (%.1f GB) is about as large as this computer's memory (%.0f GB). It may run "
                             "slowly or not at all.\n", file.c_str(), total_size / 1e9, ram);
    if (parts.size() > 1)
        std::printf("This model comes in %zu parts (%.1f GB in all). The first start joins and packs them, which needs about "
                    "as much free disk space again.\n", parts.size(), total_size / 1e9);
    const std::string base = "https://huggingface.co/" + repo + "/resolve/main/";
    for (const F& part : parts) {
        const std::string pf = part.name.substr(part.name.find_last_of('/') + 1);
        if (!download(base + part.name + "?download=true", fs::path("models") / pf, part.size, pf.c_str())) return 1;
    }
    if (vision && !projectors.empty()) {
        const F* pj = nullptr;
        for (const F& f : projectors) if (upper(f.name).find("F16") != std::string::npos && upper(f.name).find("BF16") == std::string::npos) pj = &f;
        if (!pj) pj = &projectors.front();
        const std::string stem = split_prefix.empty() ? fs::path(file).stem().string()
                                                      : split_prefix.substr(split_prefix.find_last_of('/') + 1);
        const std::string dest = "mmproj-" + model_base_name(stem) + "-F16.gguf";
        std::printf("\nThis model can also look at pictures; downloading its vision file too (skip with --no-vision).\n");
        if (!download(base + pj->name + "?download=true", fs::path("models") / dest, pj->size, dest.c_str()))
            std::fprintf(stderr, "(the model works without it; only image input needs it)\n");
    }
    if (g_pull_mtp && split_prefix.empty() && mtp_head_eligible(model_base_name(fs::path(file).stem().string())))
        fetch_mtp_head(model_base_name(fs::path(file).stem().string()));
    std::printf("\nDone: models/%s\nStart chatting with:   ramyainfer chat -m models/%s\n", file.c_str(), file.c_str());
    return 0;
}

} // namespace

std::string hf_api_get(const std::string& api_path, long* http_code) {
    if (http_code) *http_code = 0;
    if (api_path.rfind("/api/", 0) != 0 || api_path.find_first_of(" \"'\\<>|^`\r\n") != std::string::npos ||
        !have_command("curl"))
        return {};
    std::error_code ec;
    static std::atomic<int> seq{0};
    const fs::path dir = config_dir().empty() ? fs::temp_directory_path(ec) : config_dir();
    fs::create_directories(dir, ec);
    const fs::path out = dir / (".api-" + std::to_string(++seq) + ".json"), hdr = dir / (".api-" + std::to_string(seq) + ".hdr");
    const std::string url = "https://huggingface.co" + api_path;
    const std::string cmd = "curl -s -L --max-time 30" + curl_hf_auth(url) + " -D \"" + path_utf8(hdr) + "\" -o \"" +
                            path_utf8(out) + "\" \"" + url + "\"";
    const int rc = std::system(cmd.c_str());
    std::string body = read_whole_file(out), heads = read_whole_file(hdr);
    fs::remove(out, ec);
    fs::remove(hdr, ec);
    long code = 0;
    for (size_t p = heads.find("HTTP/"); p != std::string::npos; p = heads.find("HTTP/", p + 1)) // the last status line
        if (const size_t sp = heads.find(' ', p); sp != std::string::npos) code = std::atol(heads.c_str() + sp + 1);
    if (http_code) *http_code = code;
    return rc == 0 && code >= 200 && code < 300 ? body : std::string();
}

std::string hf_whoami(long* http_code) {
    if (http_code) *http_code = 0;
    if (hf_token().empty()) return {};
    auto js = parse_json(hf_api_get("/api/whoami-v2", http_code));
    const JsonValue* n = js ? js->get("name") : nullptr;
    return n && n->as_string() ? *n->as_string() : std::string();
}

int cmd_login(int argc, char** argv) {
    std::string token = argc >= 3 ? argv[2] : "";
    if (token.empty()) {
        std::printf("Paste your Hugging Face access token (make one at https://huggingface.co/settings/tokens, \"Read\" "
                    "access is enough), then press Enter:\n> ");
        std::fflush(stdout);
        char buf[600] = {};
        if (!std::fgets(buf, sizeof(buf), stdin)) return 1;
        token = trim_ws(buf);
    }
    if (const std::string e = hf_token_save(token); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    std::string src;
    hf_token(&src);
    if (src == "env") std::printf("Saved, but the HF_TOKEN environment variable is set and is used first.\n");
    long code = 0;
    const std::string who = hf_whoami(&code);
    if (who.empty()) {
        if (code == 401 && src == "saved") {
            hf_token_save("");
            std::fprintf(stderr, "Hugging Face did not accept this token, so it was not saved.\n");
        } else std::fprintf(stderr, "Saved, but Hugging Face could not be reached to check it.\n");
        return 1;
    }
    std::printf("Signed in to Hugging Face as %s. Private and gated models can now be downloaded.\n", who.c_str());
    return 0;
}

std::string hf_plan(const std::string& repo, const std::string& file, bool vision, std::vector<HfFile>& out) {
    out.clear();
    if (std::count(repo.begin(), repo.end(), '/') != 1 || !safe_hf_part(repo, true) || !safe_hf_part(file, true) ||
        !file.ends_with(".gguf"))
        return "not a Hugging Face model file: " + repo + " / " + file;
    std::error_code ec;
    fs::create_directories("models", ec);
    static std::atomic<int> seq{0};
    const fs::path tmp = fs::path("models") / (".hf-info-" + std::to_string(++seq) + ".json");
    long code = 0;
    const std::string body = hf_api_get("/api/models/" + repo + "?blobs=true", &code);
    if (body.empty()) {
        if (code == 401 || code == 404)
            return hf_token().empty() ? repo + " was not found. If it is private, sign in with a Hugging Face token first"
                                      : repo + " was not found, or your Hugging Face token cannot see it";
        return "cannot reach Hugging Face for " + repo + (code ? " (HTTP " + std::to_string(code) + ")" : std::string());
    }
    auto js = parse_json(body);
    const JsonValue* sib = js ? js->get("siblings") : nullptr;
    if (!sib || !sib->as_array()) return "unexpected answer from Hugging Face for " + repo;
    std::map<std::string, double> sizes;
    std::vector<std::string> projectors;
    for (const JsonValue& e : *sib->as_array()) {
        const JsonValue* n = e.get("rfilename");
        if (!n || !n->as_string() || !n->as_string()->ends_with(".gguf")) continue;
        const JsonValue* sz = e.get("size");
        sizes[*n->as_string()] = sz && sz->as_double() ? *sz->as_double() : 0.0;
        if (n->as_string()->find("mmproj") != std::string::npos) projectors.push_back(*n->as_string());
    }
    if (!sizes.count(file)) return file + " is not in " + repo;
    const std::string base = "https://huggingface.co/" + repo + "/resolve/main/";
    // A gated model: its files need a token whose account accepted the model's terms. Ask for one byte to check.
    if (const JsonValue* g = js->get("gated"); g && !(g->as_bool() && !*g->as_bool())) {
        std::string probe;
        if (!http_get(base + file, tmp, 0, 0, probe))
            return hf_token().empty()
                       ? repo + " is gated: sign in with a Hugging Face token, and accept its terms at https://huggingface.co/" + repo
                       : "your Hugging Face account has no access to " + repo +
                             " yet: accept its terms at https://huggingface.co/" + repo;
    }
    auto add = [&](const std::string& name, const std::string& dest_name, bool optional) {
        out.push_back({base + name + "?download=true", path_utf8(fs::path("models") / u8path(dest_name)), dest_name,
                       sizes[name], optional});
    };
    // A split model (name-00001-of-00003.gguf): every part; packing joins them.
    const size_t L = file.size();
    auto digits = [&](size_t a) { for (size_t i = a; i < a + 5; ++i) if (file[i] < '0' || file[i] > '9') return false; return true; };
    std::string stem = fs::path(file).stem().string();
    if (L > 20 && file[L - 20] == '-' && file.compare(L - 14, 4, "-of-") == 0 && digits(L - 19) && digits(L - 10)) {
        const int count = std::atoi(file.substr(L - 10, 5).c_str());
        const std::string prefix = file.substr(0, L - 20);
        for (int i = 1; i <= count; ++i) {
            char suf[32];
            std::snprintf(suf, sizeof(suf), "-%05d-of-%05d.gguf", i, count);
            if (!sizes.count(prefix + suf)) return "part " + prefix + suf + " is missing from " + repo;
            add(prefix + suf, fs::path(prefix + suf).filename().string(), false);
        }
        stem = fs::path(prefix).filename().string();
    } else {
        add(file, fs::path(file).filename().string(), false);
    }
    if (vision && !projectors.empty()) {
        std::string pj = projectors.front();
        for (const std::string& p : projectors)
            if (upper(p).find("F16") != std::string::npos && upper(p).find("BF16") == std::string::npos) pj = p;
        add(pj, "mmproj-" + model_base_name(stem) + "-F16.gguf", true);
    }
    return {};
}

std::string hf_download(const HfFile& f, const std::atomic<bool>& cancel, std::string& part_path) {
    std::error_code ec;
    const fs::path dest = u8path(f.dest);
    if (fs::exists(dest, ec)) return {};
    const fs::path part = fs::path(dest.wstring() + L".part");
    part_path = path_utf8(part);
    if (!have_command("curl")) return "curl is not installed";
#ifdef _WIN32
    // A child of a job object that closes with us: closing the server also stops the download.
    static HANDLE job = [] {
        HANDLE j = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (j) SetInformationJobObject(j, JobObjectExtendedLimitInformation, &li, sizeof(li));
        return j;
    }();
    std::wstring cmd = L"curl.exe -s -L --fail --retry 5 --retry-delay 3 -C -" + u8path(curl_hf_auth(f.url)).wstring() +
                       L" -o \"" + part.wstring() + L"\" \"" +
                       fs::path(u8path(f.url)).wstring() + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &si, &pi))
        return "cannot start curl";
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    while (WaitForSingleObject(pi.hProcess, 250) == WAIT_TIMEOUT) {
        if (cancel.load()) { TerminateProcess(pi.hProcess, 1); WaitForSingleObject(pi.hProcess, 5000); break; }
    }
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    if (cancel.load()) return "cancelled";
    if (code != 0) return "the download stopped (curl code " + std::to_string(code) + "); try again to continue it";
#else
    std::string q = path_utf8(part), u = f.url;
    const int rc = std::system(("curl -s -L --fail --retry 5 --retry-delay 3 -C -" + curl_hf_auth(u) + " -o '" + q + "' '" + u + "'").c_str());
    if (cancel.load()) return "cancelled";
    if (rc != 0) return "the download stopped; try again to continue it";
#endif
    const uintmax_t got = fs::file_size(part, ec);
    if (ec || (f.size > 0 && static_cast<double>(got) < f.size * 0.99)) return "the file is smaller than expected; try again";
    fs::rename(part, dest, ec);
    return ec ? "cannot rename " + path_utf8(part) + ": " + ec.message() : std::string();
}

bool mtp_head_eligible(const std::string& base) {
    if (base.rfind("Qwen3.5-", 0) != 0 || base.size() < 10 || base.back() != 'B') return false;
    for (size_t i = 8; i + 1 < base.size(); ++i)
        if (!std::isdigit(static_cast<unsigned char>(base[i])) && base[i] != '.') return false; // dense: Qwen3.5-<n>B
    return std::atof(base.c_str() + 8) >= 4.0;
}

bool fetch_mtp_head(const std::string& base) {
    std::error_code ec;
    const fs::path dest = fs::path("models") / (base + ".mtp.safetensors");
    if (fs::exists(dest, ec)) return true;
    if (!mtp_head_eligible(base) || !safe_hf_part(base, false)) return false;
    fs::create_directories("models", ec);
    const std::string url = "https://huggingface.co/Qwen/" + base + "/resolve/main/";
    const fs::path tmp = fs::path("models") / (base + ".mtp.tmp");
    std::printf("\nDownloading the model's own draft head from Qwen/%s (only its MTP part, a few hundred MB): it makes\n"
                "answers faster with exactly the same text (skip with --no-mtp).\n", base.c_str());
    std::string body;
    if (!http_get(url + "model.safetensors.index.json", tmp, -1, -1, body)) {
        std::fprintf(stderr, "Could not read the original checkpoint's index; the model works without the head.\n");
        return false;
    }
    auto idx = parse_json(body);
    const JsonValue* wm = idx ? idx->get("weight_map") : nullptr;
    if (!wm || !wm->as_object()) return false;
    struct T { std::string name, dtype, shape; long long a, b; std::string shard; };
    std::vector<T> ts;
    std::map<std::string, std::pair<long long, JsonValue>> heads; // shard -> (data start, header)
    for (const auto& [name, shard_v] : *wm->as_object()) {
        if (name.rfind("mtp.", 0) != 0 || !shard_v.as_string()) continue;
        const std::string shard = *shard_v.as_string();
        if (!safe_hf_part(shard, false)) return false;
        if (!heads.count(shard)) {
            if (!http_get(url + shard, tmp, 0, 7, body)) return false;
            uint64_t n = 0;
            std::memcpy(&n, body.data(), 8);
            if (n == 0 || n > (64ull << 20)) return false;
            if (!http_get(url + shard, tmp, 8, 8 + static_cast<long long>(n) - 1, body)) return false;
            auto h = parse_json(body);
            if (!h) return false;
            heads[shard] = {8 + static_cast<long long>(n), std::move(*h)};
        }
        const JsonValue* ti = heads[shard].second.get(name);
        const JsonValue* off = ti ? ti->get("data_offsets") : nullptr;
        const JsonValue* dt = ti ? ti->get("dtype") : nullptr;
        const JsonValue* sh = ti ? ti->get("shape") : nullptr;
        if (!off || !off->as_array() || off->as_array()->size() != 2 || !dt || !dt->as_string() || !sh || !sh->as_array()) return false;
        std::string shape = "[";
        for (const JsonValue& d : *sh->as_array()) shape += (shape.size() > 1 ? "," : "") + std::to_string(d.as_int().value_or(0));
        shape += "]";
        ts.push_back({name, *dt->as_string(), shape, (*off->as_array())[0].as_int().value_or(0),
                      (*off->as_array())[1].as_int().value_or(0), shard});
    }
    if (ts.empty()) { std::fprintf(stderr, "Qwen/%s has no MTP tensors.\n", base.c_str()); return false; }
    std::string data, hdr = "{";
    for (const T& t : ts) {
        if (!http_get(url + t.shard, tmp, heads[t.shard].first + t.a, heads[t.shard].first + t.b - 1, body)) {
            std::fprintf(stderr, "The download of %s did not finish; run the same command again.\n", t.name.c_str());
            return false;
        }
        hdr += (hdr.size() > 1 ? "," : "") + ("\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + t.shape +
               ",\"data_offsets\":[" + std::to_string(data.size()) + "," + std::to_string(data.size() + body.size()) + "]}");
        data += body;
    }
    hdr += "}";
    while (hdr.size() % 8) hdr += ' ';
    const fs::path part = fs::path(path_utf8(dest) + ".part");
    {
        std::ofstream f(part, std::ios::binary | std::ios::trunc);
        const uint64_t n = hdr.size();
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
        if (!f.flush()) return false;
    }
    fs::rename(part, dest, ec);
    if (ec) return false;
    std::printf("Done: %s (%.0f MB)\n", path_utf8(dest).c_str(), data.size() / 1e6);
    return true;
}

int cmd_pull_mtp(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Use: ramyainfer pull-mtp <model file or name>, e.g. ramyainfer pull-mtp models\\Qwen3.5-4B-Q4_K_M.packed\n");
        return 1;
    }
    const std::string base = model_base_name(fs::path(argv[2]).stem().string());
    if (!mtp_head_eligible(base)) {
        std::fprintf(stderr, "%s: draft heads are fetched for Qwen3.5 models of 4B and more (smaller ones do not get faster).\n",
                     base.c_str());
        return 1;
    }
    return fetch_mtp_head(base) ? 0 : 1;
}

// z-lab's DFlash drafter for a Qwen3.5 model (public: 4B, 9B, 27B), into <folder>/<base>-DFlash/ next to the
// model, where `chat`, `web` and `serve` find it on their own.
int cmd_pull_dflash(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Use: ramyainfer pull-dflash <model file or name>, e.g. ramyainfer pull-dflash models\\Qwen3.5-9B-Q4_K_M.packed\n");
        return 1;
    }
    std::error_code ec;
    const fs::path given = u8path(argv[2]);
    const bool is_file = fs::is_regular_file(given, ec); // a bare name such as Qwen3.5-9B has no extension to drop
    const std::string base = model_base_name(is_file ? given.stem().string() : given.filename().string());
    if (!mtp_head_eligible(base) || !safe_hf_part(base, false)) {
        std::fprintf(stderr, "%s: DFlash drafters are published for Qwen3.5 4B, 9B and 27B.\n", base.c_str());
        return 1;
    }
    const fs::path dir = (is_file ? given.parent_path() : fs::path("models")) / (base + "-DFlash");
    fs::create_directories(dir, ec);
    const std::string url = "https://huggingface.co/z-lab/" + base + "-DFlash/resolve/main/";
    std::printf("DFlash drafter for %s (z-lab/%s-DFlash): it guesses up to 16 words at a time, which the model then\n"
                "checks, so code and math come out about twice as fast with exactly the same text.\n", base.c_str(), base.c_str());
    std::string body;
    if (!fs::exists(dir / "config.json", ec)) {
        if (!http_get(url + "config.json", dir / "config.json.tmp", -1, -1, body) || body.find("dflash") == std::string::npos) {
            std::fprintf(stderr, "z-lab/%s-DFlash is not available (only 4B, 9B and 27B are published).\n", base.c_str());
            fs::remove(dir, ec);
            return 1;
        }
        std::ofstream(dir / "config.json", std::ios::binary).write(body.data(), static_cast<std::streamsize>(body.size()));
    }
    if (!download(url + "model.safetensors", dir / "model.safetensors", -1, "the DFlash drafter")) return 1;
    std::printf("Done: %s\n", path_utf8(dir).c_str());
    return 0;
}

int cmd_pull(int argc, char** argv) {
    bool vision = true;
    std::string what;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-vision") vision = false;
        else if (a == "--no-mtp") g_pull_mtp = false;
        else if (a == "--list" || a == "list") what.clear();
        else what = a;
    }
    if (what.empty()) {
        print_catalog();
        std::printf("Any other model on Hugging Face: ramyainfer pull <owner>/<repo>[:QUANT]\n"
                    "  for example: ramyainfer pull unsloth/Qwen3.5-4B-GGUF:Q8_0\n");
        return 0;
    }
    if (what.find('/') != std::string::npos) return pull_from_hf(what, vision);
    const CatalogModel* m = find_catalog_model(what);
    if (!m) {
        std::fprintf(stderr, "Unknown model '%s'.\n\n", what.c_str());
        print_catalog();
        return 1;
    }
    const double ram = total_ram_gb();
    if (ram > 0.0 && m->ram_gb > ram + 0.5)
        std::fprintf(stderr, "Warning: %s wants about %.0f GB of memory and this computer has %.0f GB. "
                             "It may not run. Downloading anyway.\n", m->name, m->ram_gb, ram);
    std::error_code ec;
    fs::create_directories("models", ec);
    std::printf("If a download stops (internet drops, window closed), run the same command again: it continues where it "
                "left off.\n\n");
    const std::string base = std::string("https://huggingface.co/") + m->repo + "/resolve/main/";
    const fs::path final_path = fs::path("models") / m->file;
    if (!download(base + m->file + "?download=true", final_path, m->size_gb * 1e9, m->file)) return 1;
    if (vision && m->mmproj) {
        const std::string dest = "mmproj-" + model_base_name(fs::path(m->file).stem().string()) + "-F16.gguf";
        std::printf("\nDownloading the vision file too, so the model can look at pictures (skip with --no-vision).\n");
        if (!download(base + m->mmproj + "?download=true", fs::path("models") / dest, m->mmproj_gb * 1e9, dest.c_str()))
            std::fprintf(stderr, "(the model works without it; only image input needs it)\n");
    }
    if (g_pull_mtp && mtp_head_eligible(model_base_name(fs::path(m->file).stem().string())))
        fetch_mtp_head(model_base_name(fs::path(m->file).stem().string()));
    std::printf("\nDone: %s\nStart chatting with:   ramyainfer chat\n"
                "or in your web browser: ramyainfer web\n", path_utf8(final_path).c_str());
    return 0;
}

} // namespace winfer
