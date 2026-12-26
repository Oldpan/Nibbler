// main.cpp - nibbler.exe, the server program: the real engine (src/engine, linked when that component is built), or with
// --fake the FakeEngine, which serves every route with deterministic replies at a chosen speed. Images and video: the
// GPU tower (src/vision, when built) before the engine, or the CPU fake tower with --fake; --no-vision leaves it out.
// On Linux the program is `nibbler`; SIGINT (Ctrl+C), SIGTERM (systemd, kill) and SIGHUP (the terminal went away) stop
// it as Ctrl+C and a closed console do on Windows. Windows has no SIGTERM: a program without the server's console (the
// App, the stop script) asks for the clean stop by setting the named event Local\nibbler-stop-<pid>.
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/eventfd.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>

#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/writer.h"
#include "src/model/paths.h"
#include "src/server/fake_engine.h"
#include "src/server/server.h"
#include "src/server/vision.h"
#ifdef FP4_WITH_ENGINE
#include "src/gpu/gpu.h"
#endif
#ifdef FP4_WITH_VISION
#include "src/server/gpu_tower.h"
#endif
#include "src/text/tokenizer.h"

namespace {

#ifdef _WIN32
HANDLE g_quit = nullptr;

BOOL WINAPI on_ctrl(DWORD) {
    SetEvent(g_quit);
    return TRUE;
}

// The clean stop asked for from outside (Windows' stand-in for SIGTERM): the requests end, the engine closes, and
// with --kv-disk-dir the cached conversations are written first. A session-local name, so only programs of this
// logon session can set it; null when it cannot be made (then only Ctrl+C and killing the process stop it).
HANDLE make_stop_event() {
    const std::wstring name = L"Local\\nibbler-stop-" + std::to_wstring(GetCurrentProcessId());
    return CreateEventW(nullptr, TRUE, FALSE, name.c_str());
}

// The folder of nibbler.exe: an installed server finds its models in <exe dir>\..\models.
std::filesystem::path exe_dir() {
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (n == 0 || n >= path.size()) return {};
    path.resize(n);
    return std::filesystem::path(path).parent_path();
}
#else
// The stop signal's way to the main thread: the handler adds to this eventfd's counter and main sleeps in a read of
// it. write() is on the list of calls a signal handler may make, the counter keeps a signal that arrives before the
// read, and nothing has to be blocked: threads and the programs the server starts (ffmpeg) keep the default signal
// mask, which blocking the signals for sigwait() would have handed down to them.
int g_quit = -1;

void on_stop_signal(int) {
    const int saved = errno;   // the interrupted code may be between a call and its look at errno
    const uint64_t one = 1;
    (void)!write(g_quit, &one, sizeof one);
    errno = saved;
}

// Sleeps until SIGINT or SIGTERM (or SIGHUP, unless the program was started with it ignored, as nohup does).
// The first signal starts the clean stop; then the signals get their default action back, so a second one ends a
// stop that hangs. Returns false when the wait could not be set up.
bool wait_for_stop_signal() {
    g_quit = eventfd(0, EFD_CLOEXEC);
    if (g_quit < 0) return false;
    struct sigaction sa {};
    sa.sa_handler = on_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;   // a thread the signal lands on goes on with the call it was in
    struct sigaction hup {};
    const bool with_hup = sigaction(SIGHUP, nullptr, &hup) == 0 && hup.sa_handler != SIG_IGN;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    if (with_hup) sigaction(SIGHUP, &sa, nullptr);
    uint64_t n = 0;
    while (read(g_quit, &n, sizeof n) < 0 && errno == EINTR) {
    }
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    if (with_hup) std::signal(SIGHUP, SIG_DFL);
    return true;
}

// The folder of nibbler: an installed server finds its models in <program dir>/../models.
std::filesystem::path exe_dir() { return fp4::sys::exe_path().parent_path(); }
#endif

// The words of the option texts that differ between the systems.
#ifdef _WIN32
#define FP4_SEP "\\"
#define FP4_HOST_RAM "Windows RAM"
#define FP4_HOST_MEMORY "Windows memory"
#else
#define FP4_SEP "/"
#define FP4_HOST_RAM "system RAM"
#define FP4_HOST_MEMORY "system memory"
#endif

// The vision tower's device bytes for --plan, which does not load it: weights 0.83 GiB and workspace 0.27 GiB at
// 16,384 patch rows (docs/design/vision.md 5, measured 2026-12-11), the embedding cache as set.
[[maybe_unused]] double vision_plan_bytes(int64_t max_patch_rows, int64_t cache_rows) {   // unused without the engine
#ifdef FP4_WITH_VISION
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    return 0.83 * kGiB + 0.27 * kGiB * static_cast<double>(max_patch_rows) / 16384.0 +
           static_cast<double>(cache_rows) * fp4::server::kVisionWidth * 2.0;
#else   // built without src/vision: a start loads no tower (see "built without src/vision" below), so none is counted
    (void)max_patch_rows, (void)cache_rows;
    return 0.0;
#endif
}

// --plan's answer when no plan can be made (no model files): the same JSON shape with ok false.
[[maybe_unused]] std::string plan_error(const std::string& message) {   // unused without the engine
    std::string out(message.size() * 6 + 64, '\0');
    fp4::json::Writer w(out.data(), out.size());
    w.begin_object().key("format").integer(1).key("ok").boolean(false).key("error").string(message).end_object();
    out.resize(w.size());
    return out;
}

// The last component of a folder's path (/v1/status "checkpoint": the name only, the path stays on this machine); a
// trailing separator is not a component.
[[maybe_unused]] std::string folder_name(std::string_view dir) {   // unused without the engine
#ifdef _WIN32
    constexpr std::string_view seps = "/\\";
#else
    constexpr std::string_view seps = "/";
#endif
    while (dir.size() > 1 && seps.find(dir.back()) != std::string_view::npos) dir.remove_suffix(1);
    const size_t cut = dir.find_last_of(seps);
    return std::string(cut == std::string_view::npos ? dir : dir.substr(cut + 1));
}

void usage() {
    std::printf("nibbler %s - the Nibbler server\n", fp4::server::kVersion);
    std::printf(
        "  --fake                 serve with the fake engine (no GPU); without it the real engine (src/engine)\n"
        "  --host ADDR            listen address (127.0.0.1; 0.0.0.0 for the LAN)\n"
        "  --port N               port (8086)\n"
        "  --alias NAME           model id (qwen4-35b-a3b-nibbler)\n"
        "  --models DIR           models folder: DIR" FP4_SEP "qwen4-nvfp4, DIR" FP4_SEP "dflash2, DIR" FP4_SEP "w4" FP4_SEP "dense-nvfp4.safetensors\n"
        "                         (default: the program's .." FP4_SEP "models if it exists, else this machine's own folders)\n"
        "  --model-dir DIR        checkpoint folder (overrides the one in --models; the fake engine reads the tokenizer)\n"
        "  --drafter-dir DIR      DFlash 2 drafter folder (overrides the one in --models)\n"
        "  --w4-file FILE         dense_w4 side file (overrides the one in --models)\n"
        "  --no-w4                dense_w4 off on purpose: the side file is not read (it may be absent), the dense\n"
        "                         matrices run in 8-bit from the checkpoint (with the file writing was 13-20 %% faster,\n"
        "                         2026-12-09), and the 8-bit prompt path and its faster forms are off. Wins over\n"
        "                         --w4-file (default: the side file is used when present)\n"
        "  --api-key KEY          require this key on every route but /health\n"
        "  --ctx N                context (524288)\n"
        "  --slots N              requests at once (8)\n"
        "  --kv-gib G             memory for the conversation cache in GiB (0: auto, 4..16 from the free GPU share)\n"
        "  --plan                 print what a start with these options would take on this PC as one line of JSON\n"
        "                         (GPU and pinned " FP4_HOST_MEMORY ", the cache it would choose, and if it would not fit,\n"
        "                         why and which GPU share would) and end: no GPU work, the model is not loaded\n"
        "  --prompt-chunk N       largest prompt chunk: 8192 (default) or 16384 (long prompts read in half as many\n"
        "                         chunks, maybe 1-2 %% faster, ~1.2 GB more GPU memory taken from the conversation cache)\n"
        "  --kv8                  the conversation cache as 8-bit codes: long prompts read faster and 1.86x the\n"
        "                         context fits; writing speed about the same (default: on; --no-kv8 keeps it 16-bit)\n"
        "  --prompt-fp4           opt in to both lossy FP4 paths below for long prompt chunks (default off)\n"
        "  --prompt-fp4-dense     W17 NVFP4 dense projections (each option also accepts --no-...)\n"
        "  --prompt-fp4-moe       one NVFP4 term for routed experts (k4x1)\n"
        "  --prompt-gdn-ba-fp8    FP8 GDN gate projections\n"
        "  --prompt-fp4-bf16      BF16 GDN QKVZ with FP4 dense, FP8 gates and WY enabled\n"
        "  --prompt-k8-min N      prompts of N tokens and more are read on the 8-bit path (default 4096; 0: every\n"
        "                         prompt). 0 read the writing tests' ~1K-token prompts 13-21 %% faster with writing\n"
        "                         speed about the same (2026-12-16). That path's faster forms (16-bit inner streams\n"
        "                         and hyper-connection kernels, the chunked GDN scan, two 4-bit terms per expert\n"
        "                         input, with --kv8 16-bit attention weights) are always on\n"
        "  --batch-ecap N         lossy multi-slot decode budget (8..256, 0 off). Protect anchors and forced rows.\n"
        "  --batch-ecap-outer N   protect this many first and last layers (0..20, default 4).\n"
        "  --copy-wide N          after a confirmed copy from the prompt, a round of one request may verify up to\n"
        "                         N rows (0 off, 64, 128; default 128): with 128 rewrites and edits 8-61 %% faster,\n"
        "                         new code, tests and thinking unchanged (2026-12-17); greedy output the same,\n"
        "                         sampled output distributed the same; +0.6 GB GPU memory\n"
        "  --snap-stride N        long prompts also keep a snapshot every N tokens (whole prompt chunks) and where\n"
        "                         they leave the cached prefix: a new conversation about the same long document\n"
        "                         resumes near its end (104K-token document, new question: 15.5 s -> 0.9 s, a third\n"
        "                         question 0.03 s); default 8192, 0 off; reads give the same tokens on and off (a\n"
        "                         resumed read rounds like any cache hit); no extra GPU memory, the automatic\n"
        "                         snapshot pool takes half as many entries again\n"
        "  --prompt-slice-ms N    while other requests write, a prompt read goes on for up to N ms between two of\n"
        "                         their rounds (0, the default: one part of a prompt chunk, ~0.06 s, per round). For\n"
        "                         many agents with long prompts: 600 brings their first tokens sooner, the writers\n"
        "                         write less meanwhile (docs/linux.md \"Many agents, long contexts\"); the same\n"
        "                         tokens\n"
        "  --agent-slice-ms N     the same, but only while no writing request is watched: a stream without tools\n"
        "                         (a chat) or service_tier \"priority\" is; agents (tools offered), answers sent\n"
        "                         whole and service_tier \"flex\" are not. 0 off, the default; 600 for machines\n"
        "                         that serve coding agents: they get their first token sooner, a chat beside a\n"
        "                         long read never stutters (an agent's stream pauses up to N ms); the same tokens\n"
        "  --kv-disk-dir DIR      keep the cached conversations across a restart: a clean stop (Ctrl+C, SIGTERM, the\n"
        "                         stop event) writes them to DIR, a later start reads one back when a request\n"
        "                         continues it, instead of reading the whole prompt again; the same tokens. It\n"
        "                         stores what users wrote: off by default; DIR is made readable by you alone (a\n"
        "                         folder in your own profile). Reads through the host tier (2 GiB without\n"
        "                         --host-cache-gib); a file of another model, side file or setting is deleted\n"
        "  --kv-disk-gib G        the most DIR holds, newest conversations first (default 8)\n"
        "  --host-cache-gib N     keep conversations the GPU cache evicts in N GiB of " FP4_HOST_RAM " (pinned, taken at\n"
        "                         start; 0 off, the default): a later turn copies them back instead of reading the\n"
        "                         whole prompt again (47K tokens: 72 ms to the first token instead of 6.3 s, 120K:\n"
        "                         89 ms instead of 17.8 s); the same tokens. 1 GiB holds ~92K tokens with --kv8\n"
        "                         (~49K without) plus 74 MB per snapshot, up to 4 per conversation\n"
        "  --qsa-key16            writing picks the attended groups from a 16-bit copy of the index keys (the same\n"
        "                         groups, the same tokens): +4 %% at 128K tokens, +16 %% at 512K, +30 %% at 1M; the copy\n"
        "                         takes 660 bytes per token inside --kv-gib (5 %% fewer tokens fit; default on;\n"
        "                         --no-qsa-key16 off)\n"
        "  --tables-gpu           experimental, for machines with 64 GB: the model's lookup tables (embedding, n-gram\n"
        "                         table, drafter codebooks, 20.3 GiB) go into the GPU's memory share instead of pinned " FP4_HOST_RAM "\n"
        "                         (Windows lets the GPU map only part of its RAM, about half on a 64 GB machine). The\n"
        "                         share then needs about 20 GiB more (with 64 GB: a 48 GB share); the same tokens\n"
        "                         (default off)\n"
        "  --snapshots N|auto     resume points of the conversation cache: a saved conversation state (74.4 MiB of\n"
        "                         pinned " FP4_HOST_RAM " each, up to 4 per conversation) from which a later turn goes on\n"
        "                         in ~60 ms instead of reading the whole conversation again (47K tokens: 6.3 s). auto\n"
        "                         (default): 32, or 64 when the GPU share and the RAM have room, fewer when short; 0:\n"
        "                         none, every turn reads its whole prompt again. Wins over NIBBLER_SNAPSHOTS\n"
        "  --kv-on-demand         the conversation cache takes GPU memory as conversations need it (8 MiB at a time,\n"
        "                         given back while idle) instead of its whole size at start: 16 GiB less at start\n"
        "                         with the automatic 16 GiB cache, the same tokens. A program that fills the GPU\n"
        "                         later can leave the cache short (idle conversations make room, as when it is\n"
        "                         full). Default off, --no-kv-on-demand\n"
        "  --ngram-ssd            keep the 19 GiB n-gram table on the SSD instead of pinned " FP4_HOST_RAM " or, with\n"
        "                         --tables-gpu, the GPU share: a page cache holds the rows in use (the same tokens;\n"
        "                         default off)\n"
        "  --ngram-cache-mib N    with --ngram-ssd: the page cache in MiB (default 1024)\n"
        "  --gdn16                keep the linear attention layers' state in 16 bits (bf16): 31.5 MB less per slot\n"
        "                         and per snapshot, the text changes slightly (default off; on with --ultra,\n"
        "                         --no-gdn16 keeps it off there)\n"
        "  --copy-corpus N        keep N MiB (1..4096; 0 off, the default; --no-copy-corpus) of what earlier requests\n"
        "                         read new and wrote, and let later requests draft from it: a retried request or a\n"
        "                         file written again in another conversation copies the earlier reply (the same\n"
        "                         tokens; 64 MiB hold ~4M tokens). Requests then run faster when their text matches\n"
        "                         another client's, a timing side channel between users: requests with a\n"
        "                         cache_salt neither add to it nor read from it\n"
        "  --ultra                Ultra mode: speed levers that change the written text a little (lossy; default\n"
        "                         off, --no-ultra): greedy requests keep a drafted token that is among the model's\n"
        "                         3 most likely with at least a tenth of the best one's probability (writing new\n"
        "                         code +6 %% at one request, +11-13 %% at four and eight, 2026-12-22); never at end,\n"
        "                         think or tool-call tokens. Sampled requests (temperature > 0) keep a drafted\n"
        "                         token the exact test refused when it is among their 3 most likely with at least\n"
        "                         a tenth of the best one's probability. Also turns on --gdn16.\n"
        "                         The start log's \"ultra mode\" line says what runs\n"
        "  --ultra-accept K,A     with --ultra: the lossy acceptance's top K (1..16) and probability ratio A (0..1];\n"
        "                         0 turns it off (default 3,0.1)\n"
        "  --ultra-accept-sampled K,A\n"
        "                         with --ultra: the same for sampled requests (default 3,0.1; 0 off)\n"
        "  --answer-room N        tokens of a thinking request's cap kept for the answer (-1 Basalt's rule, 0 off)\n"
        "  --thinking-loop N      this many equal tokens in a row end the thinking (256; 0 off)\n"
        "  --unknown-calls-as-text  a call to a tool the request does not offer goes out as the text the model wrote\n"
        "                         (<tool_call>...</tool_call>); without it, as a tool call like the others, so an agent\n"
        "                         can answer that the tool does not exist\n"
        "  --allowed-host NAME    without a key: a Host name to answer besides IPs and localhost (\"*\" any)\n"
        "  --trusted-origin URL   without a key: a web page origin allowed to POST (\"*\" any)\n"
        "  --no-vision            no images and video: no tower in memory, the KV pool as without vision\n"
        "  --image-max-pixels N   larger pictures are resized down to this many pixels (4194304 = 2048 x 2048,\n"
        "                         4096 rows, also the most; also sizes the tower's workspace)\n"
        "  --image-cache-mib N    the embedding cache of tower rows (512; 4 KiB per row)\n"
        "  --no-image-fetch       no downloads: http(s) image and video URLs are refused, and pictures a client's\n"
        "                         fetch tool read as text stay as sent (default: fetched, 20 MiB and 20 s at most)\n"
        "  --image-fetch-private  URLs may lead to any address. Without it the server fetches from public addresses\n"
        "                         only: a URL, or a redirect, to this machine, the local network (10/8, 172.16/12,\n"
        "                         192.168/16, fc00::/7), 100.64/10, link-local and cloud metadata (169.254/16,\n"
        "                         fe80::/10) or other special addresses is refused, also by way of a name\n"
        "  --fake-think-control  fake: the engine ends the thinking itself (engine_api.h ThinkControl)\n"
        "  --fake-speed T       fake: tokens written per second per request (150)\n"
        "  --fake-read T          fake: prompt tokens read per second (6500)\n"
        "  --fake-round N         fake: tokens per round (4)\n"
        "  --fake-reply N         fake: tokens of the default answer (200)\n");
}

}  // namespace

int main(int argc, char** argv) {
    // The start's parts in seconds, for the line before "nibbler: engine" (issues #6/#7 asked where a start's time goes)
    const auto t_main = std::chrono::steady_clock::now();
    auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
#ifndef _WIN32
    // A client that hangs up while it is written to, or an ffmpeg that ends before it has read its input, must give
    // the writer an error (EPIPE), not end the server. Set before any thread starts.
    std::signal(SIGPIPE, SIG_IGN);
#endif
    fp4::server::ServerConfig cfg;
    fp4::server::FakeOptions fo;
    fp4::model::ModelFlags mf;
    bool fake = false;
    bool plan = false;   // --plan
    double kv_gib = 0;   // --kv-gib: 0 = auto
    int prompt_chunk = 0;   // --prompt-chunk: 0 = the engine's default
    int kv8 = -1;           // --kv8, --no-kv8
    bool no_w4 = false;     // --no-w4
    // The on/off options below: 1 the flag, 0 its --no- form, -1 the server's default (engine.cpp core_options)
    int batch_ecap = 0, batch_ecap_outer = 4;
    int copy_wide = -1;         // --copy-wide: -1 = the server's default (128; 0 with --tables-gpu)
    double host_cache_gib = 0;  // --host-cache-gib: 0 = off, the default
    int qsa_key16 = -1;         // --qsa-key16, --no-qsa-key16
    bool tables_gpu = false;    // --tables-gpu
    int snapshots = -1;         // --snapshots: -1 = auto (or NIBBLER_SNAPSHOTS)
    // Lossy prompt paths, off by default. -1 inherits the environment. Only single-sequence K8 chunks qualify.
    int prompt_fp4 = -1;
    int prompt_fp4_dense = -1;
    int prompt_fp4_moe = -1;
    int prompt_gdn_ba_fp8 = -1;
    int prompt_fp4_bf16 = -1;
    int prompt_k8_min = -1;     // --prompt-k8-min: -1 = the engine's default (4,096 or NIBBLER_PROMPT_K8_MIN)
    int snap_stride = -1;       // --snap-stride: -1 = the server's default (8,192, or NIBBLER_SNAP_STRIDE)
    double prompt_slice_ms = 0;    // --prompt-slice-ms: 0 = one chunk part per round, the default
    double agent_slice_ms = -1;    // --agent-slice-ms: -1 = the server's default (off; lever 22)
    bool ngram_ssd = false;
    int ngram_cache_mib = 1024;
    bool kv_on_demand = false;  // --kv-on-demand, --no-kv-on-demand
    int gdn16 = -1;             // --gdn16: 1 (bf16); -1 = NIBBLER_GDN16, else off
    // The switches of the kernel forms of 2026-12-21 and the expert scale codes, removed 2026-12-23 (those forms always
    // run): an older Nibbler app still passes them, so they are taken and ignored, each with a line in the start log
    std::vector<std::string> gone_switches;
    // Ultra mode (src/engine/README.md "Ultra mode"): the master switch; the tunings act only with it (-1: defaults)
    bool ultra = false;
    int ultra_k = -1;
    double ultra_alpha = -1;
    int ultra_sk = -1;
    double ultra_salpha = -1;
    int copy_corpus_mib = 0;     // --copy-corpus N, --no-copy-corpus (lever 12; the same tokens, default off)
    std::string kv_disk_dir;     // --kv-disk-dir (lever 70; off by default)
    double kv_disk_gib = 8;      // --kv-disk-gib
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--fake") fake = true;
        else if (a == "--plan") plan = true;
        else if (a == "--host" && has) cfg.address = next();
        else if (a == "--port" && has) cfg.port = static_cast<uint16_t>(std::atoi(next().c_str()));
        else if (a == "--alias" && has) cfg.model_id = next();
        else if (a == "--models" && has) mf.models = next();
        else if (a == "--model-dir" && has) mf.model_dir = next();
        else if (a == "--drafter-dir" && has) mf.drafter_dir = next();
        else if (a == "--w4-file" && has) mf.w4_file = next();
        else if (a == "--no-w4") no_w4 = true;
        else if (a == "--api-key" && has) cfg.api_key = next();
        else if (a == "--ctx" && has) fo.n_ctx = std::atoi(next().c_str());
        else if (a == "--slots" && has) fo.slots = std::atoi(next().c_str());
        else if (a == "--kv-gib" && has) kv_gib = std::atof(next().c_str());
        else if (a == "--prompt-chunk" && has) prompt_chunk = std::atoi(next().c_str());
        else if (a == "--kv8") kv8 = 1;
        else if (a == "--no-kv8") kv8 = 0;
        else if ((a == "--batch-ecap" || a == "--batch-ecap-outer") && has) {
            const bool outer = a == "--batch-ecap-outer";
            const std::string v = next();
            int& dest = outer ? batch_ecap_outer : batch_ecap;
            const auto result = std::from_chars(v.data(), v.data() + v.size(), dest);
            if (result.ec != std::errc{} || result.ptr != v.data() + v.size() ||
                (outer ? dest < 0 || dest > 20 : dest != 0 && (dest < 8 || dest > 256))) {
                std::fprintf(stderr, "nibbler: %s expects %s\n", a.c_str(), outer ? "0..20" : "0 or 8..256");
                return 1;
            }
        }
        else if (a == "--copy-wide" && has) copy_wide = std::max(0, std::atoi(next().c_str()));
        else if (a == "--host-cache-gib" && has) host_cache_gib = std::max(0.0, std::atof(next().c_str()));
        else if (a == "--kv-disk-dir" && has) kv_disk_dir = next();
        else if (a == "--kv-disk-gib" && has) kv_disk_gib = std::clamp(std::atof(next().c_str()), 0.0, 65536.0);
        else if (a == "--qsa-key16") qsa_key16 = 1;
        else if (a == "--no-qsa-key16") qsa_key16 = 0;
        else if (a == "--tables-gpu") tables_gpu = true;
        else if (a == "--snapshots" && has) {
            const std::string v = next();
            snapshots = v == "auto" ? -1 : std::max(0, std::atoi(v.c_str()));
        }
        else if (a == "--prompt-fp4") prompt_fp4 = 1;
        else if (a == "--no-prompt-fp4") prompt_fp4 = 0;
        else if (a == "--prompt-fp4-dense") prompt_fp4_dense = 1;
        else if (a == "--no-prompt-fp4-dense") prompt_fp4_dense = 0;
        else if (a == "--prompt-fp4-moe") prompt_fp4_moe = 1;
        else if (a == "--no-prompt-fp4-moe") prompt_fp4_moe = 0;
        else if (a == "--prompt-gdn-ba-fp8") prompt_gdn_ba_fp8 = 1;
        else if (a == "--no-prompt-gdn-ba-fp8") prompt_gdn_ba_fp8 = 0;
        else if (a == "--prompt-fp4-bf16") prompt_fp4_bf16 = 1;
        else if (a == "--no-prompt-fp4-bf16") prompt_fp4_bf16 = 0;
        else if (a == "--prompt-k8-min" && has) prompt_k8_min = std::max(0, std::atoi(next().c_str()));
        else if (a == "--snap-stride" && has) snap_stride = std::max(0, std::atoi(next().c_str()));
        else if (a == "--prompt-slice-ms" && has) prompt_slice_ms = std::clamp(std::atof(next().c_str()), 0.0, 60000.0);
        else if (a == "--agent-slice-ms" && has) agent_slice_ms = std::clamp(std::atof(next().c_str()), 0.0, 60000.0);
        else if (a == "--ngram-ssd") ngram_ssd = true;
        else if (a == "--kv-on-demand") kv_on_demand = true;
        else if (a == "--no-kv-on-demand") kv_on_demand = false;
        else if (a == "--gdn16") gdn16 = 1;
        else if (a == "--no-gdn16") gdn16 = 0;
        else if (a == "--ngram-cache-mib" && has) ngram_cache_mib = std::atoi(next().c_str());
        else if (a == "--k8-tma" || a == "--no-k8-tma" || a == "--sc5" || a == "--no-sc5" || a == "--qfuse" ||
                 a == "--no-qfuse" || a == "--pick-parts" || a == "--no-pick-parts")
            gone_switches.push_back(a);
        else if (a == "--copy-corpus" && has) {
            const std::string v = next();
            const bool digits = !v.empty() && v.size() <= 4 && v.find_first_not_of("0123456789") == std::string::npos;
            copy_corpus_mib = digits ? std::atoi(v.c_str()) : -1;
            if (copy_corpus_mib < 0 || copy_corpus_mib > 4096) {
                std::fprintf(stderr, "nibbler: --copy-corpus takes MiB 0..4096 (0 off), not %s\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--no-copy-corpus") copy_corpus_mib = 0;
        else if (a == "--ultra") ultra = true;
        else if (a == "--no-ultra") ultra = false;
        else if (a == "--ultra-accept" && has) {
            const std::string v = next();
            const size_t c = v.find(',');
            ultra_k = std::atoi(v.c_str());
            ultra_alpha = c == std::string::npos ? -1 : std::atof(v.c_str() + c + 1);
            if (ultra_k < 0 || ultra_k > 16 || (ultra_k > 0 && c != std::string::npos && !(ultra_alpha > 0 && ultra_alpha <= 1))) {
                std::fprintf(stderr, "nibbler: --ultra-accept takes K,A with K 0..16 and A in (0, 1], not %s\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--ultra-accept-sampled" && has) {
            const std::string v = next();
            const size_t c = v.find(',');
            ultra_sk = std::atoi(v.c_str());
            ultra_salpha = c == std::string::npos ? -1 : std::atof(v.c_str() + c + 1);
            if (ultra_sk < 0 || ultra_sk > 16 ||
                (ultra_sk > 0 && c != std::string::npos && !(ultra_salpha > 0 && ultra_salpha <= 1))) {
                std::fprintf(stderr, "nibbler: --ultra-accept-sampled takes K,A with K 0..16 and A in (0, 1], not %s\n",
                             v.c_str());
                return 2;
            }
        }
        else if (a == "--answer-room" && has) cfg.answer_room = std::atoi(next().c_str());
        else if (a == "--thinking-loop" && has) cfg.thinking_loop_tokens = std::atoi(next().c_str());
        else if (a == "--unknown-calls-as-text") cfg.unknown_calls_as_text = true;
        else if (a == "--allowed-host" && has) cfg.allowed_hosts.push_back(next());
        else if (a == "--trusted-origin" && has) cfg.trusted_origins.push_back(next());
        else if (a == "--no-vision") cfg.vision.enabled = false;
        else if (a == "--image-max-pixels" && has) cfg.vision.image_max_pixels = std::atoll(next().c_str());
        else if (a == "--image-cache-mib" && has) cfg.vision.cache_mib = std::atoll(next().c_str());
        else if (a == "--no-image-fetch") cfg.vision.image_fetch = false;
        else if (a == "--image-fetch-private") cfg.vision.fetch.allow_private = true;
        else if (a == "--fake-think-control") fo.think_control = true;
        else if (a == "--fake-speed" && has) fo.decode_tok_s = std::atof(next().c_str());
        else if (a == "--fake-read" && has) fo.prompt_tok_s = std::atof(next().c_str());
        else if (a == "--fake-round" && has) fo.tokens_per_round = std::atoi(next().c_str());
        else if (a == "--fake-reply" && has) fo.reply_tokens = std::atoi(next().c_str());
        else {
            usage();
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }
#ifndef FP4_WITH_ENGINE
    if (!fake) {
        std::fprintf(stderr, "nibbler: built without src/engine; start with --fake\n");
        return 2;
    }
    // The engine's options are read above and have no user in this build (GCC warns about each otherwise).
    (void)kv_gib, (void)prompt_chunk, (void)kv8, (void)copy_wide, (void)host_cache_gib, (void)qsa_key16;
    (void)prompt_fp4, (void)prompt_fp4_dense, (void)prompt_fp4_moe, (void)prompt_gdn_ba_fp8, (void)prompt_fp4_bf16;
    (void)prompt_k8_min, (void)snap_stride;
    (void)tables_gpu, (void)snapshots, (void)prompt_slice_ms, (void)agent_slice_ms;
    (void)ultra, (void)ultra_k, (void)ultra_alpha, (void)ultra_sk, (void)ultra_salpha;
    (void)ngram_ssd, (void)gdn16, (void)copy_corpus_mib, (void)kv_disk_gib, (void)kv_on_demand;
#endif
    for (const std::string& g : gone_switches)
        std::fprintf(stderr, "nibbler: ignored %s: %s\n", g.c_str(),
                     g.starts_with("--no-") ? "the fallback kernels are gone" : "that form always runs");
    if (!ultra && ultra_k >= 0)
        std::fprintf(stderr, "nibbler: --ultra-accept acts only with --ultra (ignored)\n");
    if (!ultra && ultra_sk >= 0)
        std::fprintf(stderr, "nibbler: --ultra-accept-sampled acts only with --ultra (ignored)\n");
    if (no_w4) mf.w4_file.clear();   // --no-w4 wins: the start log names no side file

    // 4,194,304 pixels = 16,384 patch rows, the largest call the tower's workspace is sized and measured for.
    if (cfg.vision.image_max_pixels < cfg.vision.image_min_pixels || cfg.vision.image_max_pixels > 4'194'304 ||
        cfg.vision.cache_mib < 16 || cfg.vision.cache_mib > 65536) {
        std::fprintf(stderr, "nibbler: --image-max-pixels must be %lld..4194304 and --image-cache-mib 16..65536\n",
                     static_cast<long long>(cfg.vision.image_min_pixels));
        return 2;
    }
    // checked here, so --plan refuses it as a start would (NgramSsd::open checks it again)
    if (ngram_cache_mib < 64 || ngram_cache_mib > 65536) {
        std::fprintf(stderr, "nibbler: --ngram-cache-mib must be 64..65536, not %d\n", ngram_cache_mib);
        return 2;
    }
    // The tower first: it must outlive the engine (a running request holds rows of its cache), and on the GPU it is
    // allocated before Engine::open so the automatic KV pool is sized from what is left (design 5 step 7).
    // Workspace: the largest picture (pixels / 256 patch rows) or a video frame group (768 rows = 3072 patches).
    const int64_t max_patch_rows = std::max<int64_t>(cfg.vision.image_max_pixels / 256, 4096);
    const int64_t cache_rows = cfg.vision.cache_mib * (1 << 20) / (fp4::server::kVisionWidth * 2);
#ifdef FP4_WITH_ENGINE
    auto engine_settings = [&](const fp4::model::ModelPaths& paths) {
        fp4::Settings es;
        es.model_dir = paths.model_dir;
        es.drafter_dir = paths.drafter_dir;
        es.w4_file = paths.w4_file;
        es.w4 = !no_w4;
        es.max_context = fo.n_ctx;
        es.slots = fo.slots;
        es.kv_gib = kv_gib;
        es.prompt_chunk = prompt_chunk;
        es.kv8 = kv8;
        es.prompt_fp4 = prompt_fp4;
        es.prompt_fp4_dense = prompt_fp4_dense;
        es.prompt_fp4_moe = prompt_fp4_moe;
        es.prompt_gdn_ba_fp8 = prompt_gdn_ba_fp8;
        es.prompt_fp4_bf16 = prompt_fp4_bf16;
        es.prompt_k8_min = prompt_k8_min;
        es.copy_wide = copy_wide;
        es.batch_ecap = batch_ecap;
        es.batch_ecap_outer = batch_ecap_outer;
        es.snap_stride = snap_stride;
        es.prompt_slice_ms = prompt_slice_ms;
        es.agent_slice_ms = agent_slice_ms;
        es.host_cache_gib = host_cache_gib;
        es.qsa_key16 = qsa_key16;
        es.tables_gpu = tables_gpu;
        es.snapshots = snapshots;
        es.ngram_ssd = ngram_ssd;
        es.kv_on_demand = kv_on_demand;
        es.ngram_cache_mib = ngram_cache_mib;
        es.gdn16 = gdn16;
        es.ultra = ultra;
        es.ultra_accept_k = ultra_k;
        es.ultra_accept_alpha = ultra_alpha;
        es.ultra_accept_sampled_k = ultra_sk;
        es.ultra_accept_sampled_alpha = ultra_salpha;
        es.copy_corpus_mib = copy_corpus_mib;
        es.kv_disk_dir = kv_disk_dir;
        es.kv_disk_gib = kv_disk_gib;
        es.version = fp4::server::kVersion;
        return es;
    };
#endif
    if (plan) {   // stdout holds the JSON alone
#ifdef FP4_WITH_ENGINE
        const fp4::model::ModelPaths pp = fp4::model::find_models(mf, exe_dir());
        std::string json;
        if (std::string missing = fp4::model::missing_model_file(pp, true, true); !missing.empty()) {
            while (!missing.empty() && (missing.back() == '\n' || missing.back() == '\r')) missing.pop_back();
            json = plan_error(missing);
        } else {
            json = fp4::Engine::plan(engine_settings(pp),
                                     cfg.vision.enabled ? vision_plan_bytes(max_patch_rows, cache_rows) : 0.0, cfg.port);
        }
        std::printf("%s\n", json.c_str());
        return json.find("\"ok\":true") != std::string::npos ? 0 : 1;
#else
        std::fprintf(stderr, "nibbler: built without src/engine: --plan needs it\n");
        return 2;
#endif
    }

    // Where the model files are, and all there before anything big starts (the fake engine needs the tokenizer only).
    const fp4::model::ModelPaths mp = fp4::model::find_models(mf, exe_dir());
    std::printf("nibbler: model files: %s\n", fp4::model::describe_models(mp).c_str());
    std::fflush(stdout);
    if (const std::string missing = fp4::model::missing_model_file(mp, !fake, true); !missing.empty()) {
        std::fprintf(stderr, "nibbler: %s", missing.c_str());
        return 1;
    }
    const std::string& model_dir = mp.model_dir;

    const double t_files = since(t_main);
    fp4::text::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) {
        std::fprintf(stderr, "nibbler: tokenizer (%s): %s\n", model_dir.c_str(), err.c_str());
        return 1;
    }
#ifdef FP4_WITH_ENGINE
    // The GPU before the tower and the engine (the process's first CUDA call; Engine::open calls it again): a driver
    // too old or no N1X is the machine's fault, not the tower's, and --no-vision would not get past it either.
    if (!fake) {
        if (auto d = fp4::gpu::start(); !d) {
            std::fprintf(stderr, "nibbler: %s\n", d.error().message.c_str());
            return 1;
        }
    }
#endif
    const double t_gpu = since(t_main);
    // The tower first: it must outlive the engine (a running request holds rows of its cache), and on the GPU it is
    // allocated before Engine::open so the automatic KV pool is sized from what is left (design 5 step 7).
    std::unique_ptr<fp4::server::TowerBackend> tower;
    if (cfg.vision.enabled) {
        if (fake) {
            tower = fp4::server::make_fake_tower(cache_rows, max_patch_rows);
        } else {
#ifdef FP4_WITH_VISION
            auto t = fp4::server::open_gpu_tower({model_dir, max_patch_rows, cache_rows});
            if (!t) {
                std::fprintf(stderr, "nibbler: the vision tower did not start: %s (start with --no-vision to serve text only)\n",
                             t.error().message.c_str());
                return 1;
            }
            tower = std::move(*t);
#else
            std::printf("nibbler: built without src/vision: images and video are off\n");
#endif
        }
        if (tower) std::printf("nibbler: vision: %s; pictures up to %lld pixels; http(s) URLs %s\n", tower->describe().c_str(),
                               static_cast<long long>(cfg.vision.image_max_pixels),
                               !cfg.vision.image_fetch              ? "refused (--no-image-fetch)"
                               : cfg.vision.fetch.allow_private     ? "fetched from any address (--image-fetch-private)"
                                                                    : "fetched from public addresses");
    } else {
        std::printf("nibbler: vision off (--no-vision)\n");
    }
    const double t_tower = since(t_main);
    std::unique_ptr<fp4::Engine> engine;
    if (fake) {
        cfg.model_path = model_dir + " (fake engine)";
        engine = std::make_unique<fp4::server::FakeEngine>(tok, fo);
    } else {
#ifdef FP4_WITH_ENGINE
        auto e = fp4::Engine::open(engine_settings(mp));
        if (!e) {
            std::fprintf(stderr, "nibbler: the engine did not start: %s\n", e.error().message.c_str());
            return 1;
        }
        engine = std::move(*e);
        cfg.model_path = model_dir;
        cfg.checkpoint = folder_name(model_dir);
        cfg.held_memory = [] { return fp4::gpu::held(); };
#endif
    }
    const double t_engine = since(t_main);
    fp4::server::ApiServer server(cfg, *engine, tok, tower.get());
    if (!server.start()) {
        std::fprintf(stderr, "nibbler: %s\n", server.error());
        return 1;
    }
    std::printf("nibbler: start %.2f s: model files %.2f, tokenizer and GPU %.2f, vision tower %.2f, engine %.2f, "
                "listening %.2f\n",
                since(t_main), t_files, t_gpu - t_files, t_tower - t_gpu, t_engine - t_tower, since(t_main) - t_engine);
    if (fake)
        std::printf("nibbler: fake engine, %s on http://%s:%u, %d slots, context %d, %.0f tok/s, read %.0f tok/s\n",
                    cfg.model_id.c_str(), cfg.address.c_str(), server.port(), fo.slots, fo.n_ctx, fo.decode_tok_s,
                    fo.prompt_tok_s);
    else
        std::printf("nibbler: engine, %s on http://%s:%u, context %d\n", cfg.model_id.c_str(), cfg.address.c_str(),
                    server.port(), engine->status().n_ctx);
    std::fflush(stdout);
#ifdef _WIN32
    g_quit = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    SetConsoleCtrlHandler(on_ctrl, TRUE);
    if (HANDLE stop = make_stop_event()) {
        const HANDLE both[2] = {g_quit, stop};
        WaitForMultipleObjects(2, both, FALSE, INFINITE);
    } else {
        WaitForSingleObject(g_quit, INFINITE);
    }
#else
    if (!wait_for_stop_signal()) {
        std::fprintf(stderr, "nibbler: the wait for a stop signal could not be set up (%s)\n", std::strerror(errno));
        server.stop(2000);
        return 1;
    }
#endif
    std::printf("nibbler: stopping\n");
    server.stop(2000);
    return 0;
}
